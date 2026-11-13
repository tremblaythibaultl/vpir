use std::{marker::PhantomData, time::Instant};

use crate::{
    arith::{cyclotomic_ring::CyclotomicRing, linalg::Matrix},
    protocol::{
        BatchedProof, Proof,
        batch::{absorb_statement, gamma_powers},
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
    pub fn preprocess(
        m: &Matrix<F::BasePrimeField>,
    ) -> (
        Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        Vec<Vec<F>>,
        Vec<Vec<F>>,
        Blake3Transcript<F>,
    ) {
        // interpret each row as a ring elements and rearrange columns
        let m_rq = m.lift_to_rq::<D>();

        let f_powers = precompute_f_powers_of_omega::<D, F>();
        let fpr_powers = precompute_fpr_powers_of_omega::<D, F>();

        let mut transcript = Blake3Transcript::<F>::new();

        for elem in m.data.iter() {
            transcript.absorb(&F::from_base_prime_field(*elem))
        }
        (m_rq, f_powers, fpr_powers, transcript)
    }

    pub fn verify(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        f_powers_of_omega: &[Vec<F>],
        fpr_powers_of_omega: &[Vec<F>],
        transcript: &mut Blake3Transcript<F>,
        c: Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
        proof: &Proof<D, F>,
    ) -> Result<Vec<F>, usize> {
        transcript.absorb_bytes(&proof.m_crt_mle_commitment);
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
        let rho = transcript.squeeze((D * m_rq.height()).ilog2() as usize);
        // let after_rho = start.elapsed();
        // println!("Time taken to sample rho: {:?}", after_rho.as_micros());

        // scaling factor for the mask/body elements
        let delta = transcript.squeeze(1)[0];

        let sc1_num_vars = (D * m_rq.width()).ilog2() as usize; // first sumcheck has log n + log D free variables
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
        let (rho_outer, rho_inner) = rho.split_at(m_rq.height().ilog2() as usize);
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
        let (sigma_outer, sigma_inner) = sigma.split_at(m_rq.width().ilog2() as usize);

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
            m_rq.height().ilog2() as usize + m_rq.width().ilog2() as usize + D.ilog2() as usize;

        let mut eval_point = Vec::<F>::with_capacity(num_vars);
        eval_point.extend_from_slice(rho_outer);
        eval_point.extend_from_slice(sigma_outer);
        eval_point.extend_from_slice(&tau);

        let whir = Whir::<F>::new(num_vars, &mut rng);
        whir.verify(
            proof.m_crt_mle_proof.as_ref().expect("PCS not implemented"),
            &eval_point,
        )
        .expect("WHIR proof does not verify");

        let m_eval = proof.m_crt_mle_proof.as_ref().unwrap().claim;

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

    /// Verifies a `BatchedProof` for the k queries `c` (in the order they were sent). Recomputes the
    /// transcript over all k inputs and all k claimed outputs, squeezes the same gamma as the prover,
    /// and checks the single-query relation on c* = sum_j gamma^j c_j and c'* = sum_j gamma^j c'_j.
    /// Both sides are evaluated per query and combined with the powers of gamma (the MLE evaluations
    /// are linear), so the verifier never materialises c* or c'*.
    /// Error codes: 0 sum-check round failure, 1 final sum-check / PCS consistency, 2 claimed outputs
    /// inconsistent with the sum-check claim, 3 sum-check chaining, 4 PCS proof rejected,
    /// 5 malformed statement (counts or lengths).
    pub fn verify_batched(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        f_powers_of_omega: &[Vec<F>],
        fpr_powers_of_omega: &[Vec<F>],
        transcript: &mut Blake3Transcript<F>,
        c: &[Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>],
        proof: &BatchedProof<D, F>,
    ) -> Result<Vec<F>, usize> {
        let k = c.len();
        if k == 0 || proof.outputs.len() != k {
            return Err(5);
        }
        if c.iter().any(|cj| cj.len() != m_rq.width())
            || proof.outputs.iter().any(|(a, b)| a.len() != m_rq.height() * D || b.len() != m_rq.height())
        {
            return Err(5);
        }

        transcript.absorb_bytes(&proof.m_crt_mle_commitment);
        absorb_statement::<D, F>(transcript, c, &proof.outputs);
        let gamma = transcript.squeeze(1)[0];
        let g = gamma_powers(gamma, k);

        let rho = transcript.squeeze((D * m_rq.height()).ilog2() as usize);
        let delta = transcript.squeeze(1)[0];

        let sc1_num_vars = (D * m_rq.width()).ilog2() as usize;
        let sc2_num_vars = D.ilog2() as usize;

        let (sc1_original_claim, sc1_final_claim, sigma) = proof
            .sc1_proof
            .verify(sc1_num_vars, 2, transcript)
            .map_err(|_| 0usize)?;

        let (rho_outer, rho_inner) = rho.split_at(m_rq.height().ilog2() as usize);
        let tensor_rho_outer = tensor(&rho_outer);
        let tensor_rho_inner = tensor(&rho_inner);
        let tensor_rho = kronecker(&tensor_rho_outer, &tensor_rho_inner);

        // sum_j gamma^j a'_j(rho) and sum_j gamma^j b'_j(rho_outer)
        let mut a_prime_eval = F::ZERO;
        let mut b_prime_eval = F::ZERO;
        for ((a_prime, b_prime), gj) in proof.outputs.iter().zip(g.iter()) {
            let a_j = a_prime
                .iter()
                .zip(&tensor_rho)
                .map(|(a, r)| r.mul_by_base_prime_field(a))
                .sum::<F>();
            let b_j = b_prime
                .iter()
                .zip(&tensor_rho_outer)
                .map(|(b, r)| r.mul_by_base_prime_field(b))
                .sum::<F>();
            a_prime_eval += *gj * a_j;
            b_prime_eval += *gj * b_j;
        }

        let (sc2_original_claim, sc2_final_claim, tau) = proof
            .sc2_proof
            .verify(sc2_num_vars, 3, transcript)
            .map_err(|_| 0usize)?;

        let (sigma_outer, sigma_inner) = sigma.split_at(m_rq.width().ilog2() as usize);

        let tensor_sigma = tensor(&sigma);
        let tensor_tau = tensor(&tau);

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

        let d_inv = F::from(D as u64).inverse().unwrap();
        let fpr_body_mle_eval = tensor_tau.iter().map(|t| *t * d_inv).sum::<F>();

        // a*(sigma) = sum_j gamma^j a_j(sigma), b*(sigma) likewise (rank-1 RLWE, as in `verify`).
        let mut a_sigma = F::ZERO;
        let mut b_sigma = F::ZERO;
        for (cj, gj) in c.iter().zip(g.iter()) {
            let mut a_j = F::ZERO;
            let mut b_j = F::ZERO;
            for (i, ct) in cj.iter().enumerate() {
                let ts = &tensor_sigma[i * D..(i + 1) * D];
                let mask = ct.get_ring_element(0).unwrap();
                let body = ct.get_ring_element(1).unwrap();
                a_j += mask.coeffs.iter().zip(ts).map(|(x, s)| s.mul_by_base_prime_field(x)).sum::<F>();
                b_j += body.coeffs.iter().zip(ts).map(|(x, s)| s.mul_by_base_prime_field(x)).sum::<F>();
            }
            a_sigma += *gj * a_j;
            b_sigma += *gj * b_j;
        }

        let mut rng = get_rng();

        let num_vars =
            m_rq.height().ilog2() as usize + m_rq.width().ilog2() as usize + D.ilog2() as usize;

        let mut eval_point = Vec::<F>::with_capacity(num_vars);
        eval_point.extend_from_slice(rho_outer);
        eval_point.extend_from_slice(sigma_outer);
        eval_point.extend_from_slice(&tau);

        let whir = Whir::<F>::new(num_vars, &mut rng);
        let pcs_proof = proof.m_crt_mle_proof.as_ref().ok_or(4usize)?;
        // Unlike `verify` (which panics), a rejected PCS proof is an ordinary verification failure here.
        whir.verify(pcs_proof, &eval_point).map_err(|_| 4usize)?;

        let m_eval = pcs_proof.claim;

        let theta_mask_test = fpr_mle_eval * m_eval * f_mle_eval;
        let theta_body_test = fpr_body_mle_eval * m_eval * f_mle_eval;
        let theta_test = b_sigma * theta_body_test + delta * a_sigma * theta_mask_test;

        if theta_test != sc2_final_claim {
            return Err(1);
        }

        let c_prime_batched_eval = b_prime_eval + delta * a_prime_eval;
        if c_prime_batched_eval != sc1_original_claim {
            return Err(2);
        }

        if sc2_original_claim != sc1_final_claim {
            return Err(3);
        }

        Ok(vec![
            sc1_original_claim,
            sc1_final_claim,
            sc2_original_claim,
            sc2_final_claim,
        ])
    }
}
