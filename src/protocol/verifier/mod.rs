use std::marker::PhantomData;

use crate::{
    arith::cyclotomic_ring::CyclotomicRing,
    protocol::{
        Digest, Proof,
        pcs::whir::Whir,
        transcript::Blake3Transcript,
        utils::{
            compute_f_mle_partial_eval, compute_fpr_mle_partial_eval, kronecker,
            precompute_f_powers_of_omega, precompute_fpr_powers_of_omega, tensor,
        },
    },
    rand::get_rng,
    rlwe::RLWE,
};
use ark_ff::{FftField, Field};
use ark_serialize::CanonicalSerialize;

pub struct Verifier<const D: usize, F: Field> {
    _pd: PhantomData<F>,
}

impl<const D: usize, F> Verifier<D, F>
where
    F: FftField,
{
    /// The verifier never sees the database: all it holds is the [`Digest`]
    /// obtained from the offline phase.
    pub fn preprocess(digest: &Digest) -> (Vec<Vec<F>>, Vec<Vec<F>>, Blake3Transcript<F>) {
        let f_powers = precompute_f_powers_of_omega::<D, F>();
        let fpr_powers = precompute_fpr_powers_of_omega::<D, F>();

        let transcript = digest.init_transcript::<D, F>();

        (f_powers, fpr_powers, transcript)
    }

    /// Verifies `proof` with respect to the stored `digest` and the query `c`.
    /// `transcript` must be the one output by [`Self::preprocess`] for the same digest.
    pub fn verify(
        digest: &Digest,
        f_powers_of_omega: &[Vec<F>],
        fpr_powers_of_omega: &[Vec<F>],
        transcript: &mut Blake3Transcript<F>,
        c: Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
        proof: &Proof<D, F>,
    ) -> Result<Vec<F>, usize> {
        // let start_overall = Instant::now();
        let mut c_bytes_to_absorb = vec![];
        for ct in c.iter() {
            // consider body only (compressed ciphertext)
            let el = ct.get_ring_element(1).unwrap();
            el.serialize(&mut c_bytes_to_absorb).unwrap();
        }
        // let after_serialization = start.elapsed();
        // println!(
        //     "Time taken to serialize ciphertexts: {:?}",
        //     after_serialization.as_micros()
        // );

        // let start = Instant::now();
        transcript.absorb_bytes(&c_bytes_to_absorb);
        // let after_absorb = start.elapsed();
        // println!(
        //     "Time taken to absorb ciphertexts: {:?}",
        //     after_absorb.as_micros()
        // );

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
        // let start = Instant::now();
        transcript.absorb_bytes(&c_prime_bytes_to_absorb);
        // let after_apr_absorb = start.elapsed();
        // println!(
        //     "Time taken to absorb a_prime and b_prime: {:?}",
        //     after_apr_absorb.as_micros()
        // );

        // let start = Instant::now();
        let rho = transcript.squeeze((D * digest.height).ilog2() as usize);
        // let after_rho = start.elapsed();
        // println!("Time taken to sample rho: {:?}", after_rho.as_micros());

        // scaling factor for the mask/body elements
        let delta = transcript.squeeze(1)[0];

        let sc1_num_vars = (D * digest.width).ilog2() as usize; // first sumcheck has log n + log D free variables
        let sc2_num_vars = D.ilog2() as usize; // second sumcheck has log D free variables

        // let start = Instant::now();
        let (sc1_original_claim, sc1_final_claim, sigma) = proof
            .sc1_proof
            .verify(sc1_num_vars, 2, transcript)
            .map_err(|_| 0usize)?;
        // let after_sc1 = start.elapsed();
        // println!("Time taken to verify SC1: {:?}", after_sc1.as_micros());

        // let start = Instant::now();
        // compute a_prime(rho) and b_prime(rho_outer)
        let (rho_outer, rho_inner) = rho.split_at(digest.height.ilog2() as usize);
        let tensor_rho_outer = tensor(&rho_outer);
        let tensor_rho_inner = tensor(&rho_inner);
        let tensor_rho = kronecker(&tensor_rho_outer, &tensor_rho_inner);
        // let after_tensor_rho = start.elapsed();
        // println!(
        //     "Time taken to compute tensor of rho: {:?}",
        //     after_tensor_rho.as_micros()
        // );

        // let start = Instant::now();
        let a_prime_eval = proof
            .a_prime
            .iter()
            .zip(&tensor_rho)
            .map(|(a, r)| r.mul_by_base_prime_field(a))
            .sum::<F>();
        // let after_apr_eval = start.elapsed();
        // println!(
        //     "Time taken to compute a_prime_eval: {:?}",
        //     after_apr_eval.as_micros()
        // );

        // let start = Instant::now();
        let b_prime_eval = proof
            .b_prime
            .iter()
            .zip(&tensor_rho_outer)
            .map(|(b, r)| r.mul_by_base_prime_field(b))
            .sum::<F>();
        // let after_bpr_eval = start.elapsed();
        // println!(
        //     "Time taken to compute b_prime_eval: {:?}",
        //     after_bpr_eval.as_micros()
        // );

        // let start = Instant::now();

        let (sc2_original_claim, sc2_final_claim, tau) = proof
            .sc2_proof
            .verify(sc2_num_vars, 3, transcript)
            .map_err(|_| 0usize)?;
        // let after_sc2 = start.elapsed();
        // println!("Time taken to verify SC2: {:?}", after_sc2.as_micros());

        // let start = Instant::now();
        let (sigma_outer, sigma_inner) = sigma.split_at(digest.width.ilog2() as usize);

        let tensor_sigma = tensor(&sigma);
        let tensor_tau = tensor(&tau);

        // let after_tensor_sigma_tau = start.elapsed();
        // println!(
        //     "Time taken to compute tensor of sigma and tau: {:?}",
        //     after_tensor_sigma_tau.as_micros()
        // );

        let f_mle_eval = compute_f_mle_partial_eval::<D, F>(sigma_inner, f_powers_of_omega)
            .evals()
            .iter()
            .zip(&tensor_tau)
            .map(|(eval, t)| *eval * *t)
            .sum::<F>();
        let fpr_mle_eval = compute_fpr_mle_partial_eval::<D, F>(rho_inner, fpr_powers_of_omega)
            .evals()
            .iter()
            .zip(&tensor_tau)
            .map(|(eval, t)| *eval * *t)
            .sum::<F>();

        // let start = Instant::now();

        // since F' is partially evaluated at \vec 0 for the body sumcheck,
        // the partial evaluation is just the first row of F',
        // which is just 1/d mod q repeated d times.
        let d_inv = F::from(D as u64).inverse().unwrap();
        let fpr_body_mle_eval = tensor_tau.iter().map(|t| *t * d_inv).sum::<F>();

        // let after_fpr_body_mle = start.elapsed();
        // println!(
        //     "Time taken to compute fpr_body_mle_eval: {:?}",
        //     after_fpr_body_mle.as_micros()
        // );

        // Compute a(sigma) and b(sigma) from the input ciphertext in parallel
        let (masks, bodies): (Vec<_>, Vec<_>) = c.into_iter().map(|ct| ct.get_components()).unzip();

        let a_sigma: F = masks
            .into_iter()
            .enumerate()
            .map(|(i, mask)| {
                let offset = i * D;
                mask.into_iter()
                    .flat_map(|m| m.coeffs)
                    .zip(tensor_sigma[offset..offset + D].iter())
                    .map(|(c, s)| s.mul_by_base_prime_field(&c))
                    .sum::<F>()
            })
            .sum::<F>();
        let b_sigma: F = bodies
            .into_iter()
            .enumerate()
            .map(|(i, body)| {
                let offset = i * D;
                body.coeffs
                    .iter()
                    .zip(tensor_sigma[offset..offset + D].iter())
                    .map(|(c, s)| s.mul_by_base_prime_field(c))
                    .sum::<F>()
            })
            .sum::<F>();

        // verify WHIR proof

        let mut rng = get_rng();

        let num_vars =
            digest.height.ilog2() as usize + digest.width.ilog2() as usize + D.ilog2() as usize;

        let mut eval_point = Vec::<F>::with_capacity(num_vars);
        eval_point.extend_from_slice(rho_outer);
        eval_point.extend_from_slice(sigma_outer);
        eval_point.extend_from_slice(&tau);

        // The evaluation proof must open the commitment of the digest, which the
        // verifier obtained in the offline phase. Nothing sent along with the proof
        // is trusted to identify the database.
        let m_crt_mle_proof = proof.m_crt_mle_proof.as_ref().ok_or(4usize)?;

        let whir = Whir::<F>::new(num_vars, &mut rng);
        whir.verify(&digest.m_crt_mle_commitment, m_crt_mle_proof, &eval_point)
            .map_err(|_| 4usize)?;

        let m_eval = m_crt_mle_proof.claim;

        // let start = Instant::now();
        let theta_mask_test = fpr_mle_eval * m_eval * f_mle_eval;
        let theta_body_test = fpr_body_mle_eval * m_eval * f_mle_eval;
        let theta_test = b_sigma * theta_body_test + delta * a_sigma * theta_mask_test;
        // let after_fucking_arithmetic = start.elapsed();
        // println!(
        //     "Time taken to compute theta_test: {:?}",
        //     after_fucking_arithmetic.as_micros()
        // );

        if theta_test != sc2_final_claim {
            return Err(1);
        }

        // Check SC1 original claim matches the batched output evaluation
        let c_prime_batched_eval = b_prime_eval + delta * a_prime_eval;

        if c_prime_batched_eval != sc1_original_claim {
            return Err(2);
        }

        if sc2_original_claim != sc1_final_claim {
            return Err(3);
        }

        // let overall_time = start_overall.elapsed();
        // println!(
        //     "Total time taken for verification: {:?}",
        //     overall_time.as_millis()
        // );

        Ok(vec![
            sc1_original_claim,
            sc1_final_claim,
            sc2_original_claim,
            sc2_final_claim,
        ])
    }
}
