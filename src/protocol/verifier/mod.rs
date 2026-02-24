use std::marker::PhantomData;

use crate::{
    arith::{cyclotomic_ring::CyclotomicRing, linalg::Matrix},
    protocol::{
        Proof,
        pcs::whir::Whir,
        sumcheck::multilinear::MultilinearPolynomial,
        transcript::Blake3Transcript,
        utils::{build_eq_poly, compute_f_mle_partial_eval, compute_fpr_mle_partial_eval, tensor},
    },
    rand::get_rng,
    rlwe::RLWE,
};
use ark_ff::{FftField, Field};
use ark_serialize::CanonicalSerialize;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

pub struct Verifier<const D: usize, F: Field> {
    _pd: PhantomData<F>,
}

impl<const D: usize, F> Verifier<D, F>
where
    F: FftField,
{
    pub fn preprocess(
        m: &Matrix<F::BasePrimeField>,
    ) -> (
        Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        Blake3Transcript<F>,
    ) {
        // interpret each row as a ring elements and rearrange columns
        let m_rq = m.lift_to_rq::<D>();

        let mut transcript = Blake3Transcript::<F>::new();

        for elem in m.data.iter() {
            transcript.absorb(&F::from_base_prime_field(*elem))
        }

        (m_rq, transcript)
    }

    pub fn verify(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        transcript: &mut Blake3Transcript<F>,
        c: &Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
        proof: &Proof<D, F>,
    ) -> Result<Vec<F>, ()> {
        let mut c_bytes_to_absorb = vec![];
        for ct in c.iter() {
            // consider body only (compressed ciphertext)
            let el = ct.get_ring_element(1).unwrap();
            el.serialize(&mut c_bytes_to_absorb).unwrap();
        }
        transcript.absorb_bytes_par(&c_bytes_to_absorb);

        // scaling factor for the mask elements
        // let beta = transcript.squeeze(1);
        // beta.push(beta[0] * beta[0]); // beta^2 - assumes RLWE rank is 1

        // scaling factor for the mask/body elements
        // let delta = transcript.squeeze(1)[0];

        let mut c_prime_bytes_to_absorb = vec![];
        for a_prime_i in proof.a_prime.iter() {
            a_prime_i
                .serialize_uncompressed(&mut c_prime_bytes_to_absorb)
                .unwrap();
        }

        for b_prime_i in proof.b_prime.iter() {
            b_prime_i
                .serialize_uncompressed(&mut c_prime_bytes_to_absorb)
                .unwrap();
        }
        transcript.absorb_bytes_par(&c_prime_bytes_to_absorb);

        let rho = transcript.squeeze((D * m_rq.height()).ilog2() as usize);

        let sc1_num_vars = (D * m_rq.width()).ilog2() as usize; // first sumcheck has log n + log D free variables
        let sc2_num_vars = D.ilog2() as usize; // second sumcheck has log D free variables

        let (sc1_original_claim, sc1_final_claim, sigma) = proof
            .sc1_proof
            .verify(sc1_num_vars, 2, transcript)
            .map_err(|_| ())?;

        // compute a_prime(rho) and b_prime(rho_outer)
        let (rho_outer, rho_inner) = rho.split_at(m_rq.height().ilog2() as usize);
        let tensor_rho = tensor(&rho);
        let tensor_rho_outer = tensor(&rho_outer);

        // let c_prime_batched_eval = c_prime_batched
        //     .iter()
        //     .zip(&tensor_rho)
        //     .map(|(c, r)| *r * c)
        //     .sum::<F>();

        println!(
            "a_prime len: {}, tensor_rho len: {}",
            proof.a_prime.len(),
            tensor_rho.len()
        );

        let a_prime_eval = proof
            .a_prime
            .iter()
            .zip(&tensor_rho)
            .map(|(a, r)| r.mul_by_base_prime_field(a))
            .sum::<F>();

        println!("a_prime_eval: {:?}", a_prime_eval);

        println!(
            "b_prime len: {}, tensor_rho_outer len: {}",
            proof.b_prime.len(),
            tensor_rho_outer.len()
        );

        let b_prime_eval = proof
            .b_prime
            .iter()
            .zip(&tensor_rho_outer)
            .map(|(b, r)| r.mul_by_base_prime_field(b))
            .sum::<F>();

        let (sc2_original_claim, sc2_final_claim, tau) = proof
            .sc2_proof
            .verify(sc2_num_vars, 3, transcript)
            .map_err(|_| ())?;

        let (_, sigma_inner) = sigma.split_at(m_rq.width().ilog2() as usize);

        let tensor_sigma = tensor(&sigma);
        let tensor_tau = tensor(&tau);

        let f_mle_eval = compute_f_mle_partial_eval::<D, F>(sigma_inner)
            .evals()
            .iter()
            .zip(&tensor_tau)
            .map(|(eval, t)| *eval * *t)
            .sum::<F>();

        let fpr_mle_eval = compute_fpr_mle_partial_eval::<D, F>(rho_inner)
            .evals()
            .iter()
            .zip(&tensor_tau)
            .map(|(eval, t)| *eval * *t)
            .sum::<F>();

        let N_mle_test = fpr_mle_eval * proof.m_crt_mle_proof.unwrap() * f_mle_eval;

        if N_mle_test != sc2_final_claim {
            println!(
                "N_mle_test: {:?}, sc2_final_claim: {:?}",
                N_mle_test, sc2_final_claim
            );
            return Err(());
        }

        // assumes RLWE rank is 1
        // let c_batched = c
        //     .par_iter()
        //     .map(|ct| {
        //         ct.get_ring_element(0)
        //             .unwrap()
        //             .coeffs
        //             .iter()
        //             .map(|c0| beta[0].mul_by_base_prime_field(c0))
        //             .collect::<Vec<F>>()
        //     })
        //     .flatten()
        //     .collect::<Vec<F>>();

        let a = c
            .iter()
            .flat_map(|ct| {
                ct.get_ring_element(0)
                    .unwrap()
                    .coeffs
                    .iter()
                    .map(|c| F::from_base_prime_field(*c))
            })
            .collect::<Vec<F>>();

        let b = c
            .iter()
            .flat_map(|ct| {
                ct.get_ring_element(1)
                    .unwrap()
                    .coeffs
                    .iter()
                    .map(|c| F::from_base_prime_field(*c))
            })
            .collect::<Vec<F>>();

        // let c_batched = a
        //     .iter()
        //     .zip(b.iter())
        //     .map(|(a_i, b_i)| *b_i * delta * a_i)
        //     .collect::<Vec<F>>();

        let c_batched_eval = a.iter().zip(&tensor_sigma).map(|(c, r)| *r * c).sum::<F>();

        let main_sumcheck_test = sc2_original_claim * c_batched_eval;

        let c_prime_batched_eval = a_prime_eval; //b_prime_eval + delta * a_prime_eval;

        if c_prime_batched_eval != sc1_original_claim {
            println!(
                "c_prime_batched_eval: {:?}, sc1_original_claim: {:?}",
                c_prime_batched_eval, sc1_original_claim
            );
            return Err(());
        }

        if main_sumcheck_test != sc1_final_claim {
            println!(
                "main_sumcheck_test: {:?}, sc1_final_claim: {:?}",
                main_sumcheck_test, sc1_final_claim
            );
            return Err(());
        }

        Ok(vec![
            sc1_original_claim,
            sc1_final_claim,
            sc2_original_claim,
            sc2_final_claim,
        ])
    }
}
