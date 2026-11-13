use std::marker::PhantomData;

use ark_ff::{FftField, Field};
use ark_serialize::CanonicalSerialize;
use rayon::prelude::*;

use crate::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        linalg::Matrix,
        ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
    },
    protocol::{
        BatchedProof, Proof,
        batch::{Output, absorb_statement, extract_output, gamma_powers},
        pcs::whir::Whir,
        sumcheck::{multilinear::MultilinearPolynomial, prove},
        transcript::Blake3Transcript,
        utils::{
            compute_f_mle_partial_eval, compute_fpr_mle_partial_eval, precompute_f_powers_of_omega,
            precompute_fpr_powers_of_omega, sum_over_boolean_hypercube, tensor,
        },
    },
    rand::get_rng,
    rlwe::{K, RLWE},
};

pub struct Prover<const D: usize, F: FftField> {
    _pd: PhantomData<F>,
}

impl<const D: usize, F> Prover<D, F>
where
    F: FftField,
{
    pub fn preprocess(
        m: &Matrix<F::BasePrimeField>,
    ) -> (
        Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        Matrix<F::BasePrimeField>,
        Vec<Vec<F>>,
        Vec<Vec<F>>,
        Blake3Transcript<F>,
    ) {
        // interpret each row as a ring elements and rearrange columns
        let m_rq = m.lift_to_rq::<D>();

        // get the NTT representation of every Rq elt in m_rq
        let m_rq_crt = Matrix::<F::BasePrimeField>::from_vec(
            m_rq.data.iter().map(|r| r.ntt_fwd()).flatten().collect(),
            m_rq.width() * D,
        );

        let f_powers = precompute_f_powers_of_omega::<D, F>();
        let fpr_powers = precompute_fpr_powers_of_omega::<D, F>();

        let mut transcript = Blake3Transcript::<F>::new();

        for elem in m.data.iter() {
            transcript.absorb(&F::from_base_prime_field(*elem))
        }

        (m_rq, m_rq_crt, f_powers, fpr_powers, transcript)
    }

    pub fn prove(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        m_rq_crt: &Matrix<F::BasePrimeField>,
        f_powers_of_omega: &[Vec<F>],
        fpr_powers_of_omega: &[Vec<F>],
        transcript: &mut Blake3Transcript<F>,
        c: Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
        include_pcs: bool,
    ) -> Proof<D, F> {
        let mut rng = get_rng();

        let num_vars = m_rq_crt.height().ilog2() as usize + m_rq_crt.width().ilog2() as usize;
        let m_crt_mle = MultilinearPolynomial::new(m_rq_crt.data.clone(), num_vars);
        let whir = Whir::<F>::new(num_vars, &mut rng);

        let mut m_crt_mle_commitment = vec![];
        let witness_and_prover_state = if include_pcs {
            let (witness, prover_state) = whir.commit(&m_crt_mle);
            m_crt_mle_commitment.extend_from_slice(prover_state.narg_string());
            Some((witness, prover_state))
        } else {
            None
        };

        transcript.absorb_bytes(&m_crt_mle_commitment);

        let mut c_bytes_to_absorb = vec![];
        for ct in c.iter() {
            // consider body only (compressed ciphertext)
            let el = ct.get_ring_element(1).unwrap();
            el.serialize(&mut c_bytes_to_absorb).unwrap();
        }
        transcript.absorb_bytes_par(&c_bytes_to_absorb);

        let c_prime = m_rq.mat_rlwe_vec_mul(&c);

        let (masks_prime, bodies_prime): (Vec<_>, Vec<_>) =
            c_prime.into_iter().map(|ct| ct.get_components()).unzip();

        let a_prime: Vec<F::BasePrimeField> = masks_prime
            .into_iter()
            .flat_map(|mask| mask.into_iter().flat_map(|m| m.coeffs))
            .collect();

        // sample extracted LWE body elements
        let b_prime: Vec<F::BasePrimeField> = bodies_prime
            .into_iter()
            .map(|body| body.coeffs[0])
            .collect();

        let mut c_prime_bytes_to_absorb = vec![];
        for a_prime_i in a_prime.iter() {
            a_prime_i
                .serialize_uncompressed(&mut c_prime_bytes_to_absorb)
                .unwrap();
        }
        for b_prime_i in b_prime.iter() {
            b_prime_i
                .serialize_uncompressed(&mut c_prime_bytes_to_absorb)
                .unwrap();
        }

        transcript.absorb_bytes_par(&c_prime_bytes_to_absorb);

        let rho = transcript.squeeze((D * m_rq.height()).ilog2() as usize);
        let (rho_outer, rho_inner) = rho.split_at(m_rq.height().ilog2() as usize);

        // scaling factor for the mask/body elements
        let delta = transcript.squeeze(1)[0];

        let sc1_num_vars = (D * m_rq.width()).ilog2() as usize; // first sumcheck has log n + log D free variables

        let (masks, bodies): (Vec<_>, Vec<_>) = c.into_iter().map(|ct| ct.get_components()).unzip();

        let a: Vec<F::BasePrimeField> = masks
            .into_iter()
            .flat_map(|mask| mask.into_iter().flat_map(|m| m.coeffs))
            .collect();

        let b: Vec<F::BasePrimeField> = bodies.into_iter().flat_map(|body| body.coeffs).collect();

        // assumes RLWE rank is 1
        let (a_mle, b_mle) = rayon::join(
            || {
                let evals = a
                    .par_iter()
                    .map(|c| F::from_base_prime_field(*c))
                    .collect::<Vec<F>>();
                MultilinearPolynomial::new(evals, sc1_num_vars)
            },
            || {
                let evals = b
                    .par_iter()
                    .map(|c| F::from_base_prime_field(*c))
                    .collect::<Vec<F>>();
                MultilinearPolynomial::new(evals, sc1_num_vars)
            },
        );

        let (N_mle_mask_partially_evaluated, N_mle_body_partially_evaluated, row_lin_comb) =
            compute_n_mle_partial_eval::<D, F>(m_rq_crt, rho_outer, rho_inner);

        let sc1_mask_mles = vec![a_mle, N_mle_mask_partially_evaluated];
        let sc1_body_mles = vec![b_mle, N_mle_body_partially_evaluated];

        let (sc1_mask_claim, sc1_body_claim) = rayon::join(
            || sum_over_boolean_hypercube(&sc1_mask_mles),
            || sum_over_boolean_hypercube(&sc1_body_mles),
        );
        let sc1_claim = sc1_body_claim + delta * sc1_mask_claim;

        let mut mle_groups = vec![sc1_body_mles, sc1_mask_mles];
        let (sc1_proof, sigma) = prove(
            sc1_claim,
            &mut mle_groups,
            &[F::one(), delta],
            sc1_num_vars,
            transcript,
        );

        // Retrieve a(sigma) and b(sigma) from the sumcheck prover for second sumcheck batching coefficients.
        // a(sigma) and b(sigma) are part of the sumcheck prover final state.
        let b_sigma = mle_groups[0][0].evals()[0];
        let a_sigma = mle_groups[1][0].evals()[0];

        let (sigma_outer, sigma_inner) = sigma.split_at(m_rq.width().ilog2() as usize);

        let m_crt_mle_partially_evaluated =
            compute_m_crt_mle_partial_eval::<D, F>(m_rq_crt, &row_lin_comb, sigma_outer);

        let f_mle_partially_evaluated =
            compute_f_mle_partial_eval::<D, F>(sigma_inner, f_powers_of_omega);
        let fpr_mle_partially_evaluated =
            compute_fpr_mle_partial_eval::<D, F>(rho_inner, fpr_powers_of_omega);

        // since F' is partially evaluated at \vec 0 for the body sumcheck,
        // the partial evaluation is just the first row of F',
        // which is just 1/d mod q repeated d times.
        let d_inv = F::from(D as u64).inverse().unwrap();
        let fpr_body_mle_partially_evaluated =
            MultilinearPolynomial::new(vec![d_inv; D], D.ilog2() as usize);

        let sc2_body_mles = vec![
            fpr_body_mle_partially_evaluated,
            m_crt_mle_partially_evaluated.clone(),
            f_mle_partially_evaluated.clone(),
        ];

        let sc2_mask_mles = vec![
            fpr_mle_partially_evaluated,
            m_crt_mle_partially_evaluated,
            f_mle_partially_evaluated,
        ];

        let (sc2_mask_claim, sc2_body_claim) = rayon::join(
            || sum_over_boolean_hypercube(&sc2_mask_mles),
            || sum_over_boolean_hypercube(&sc2_body_mles),
        );
        let sc2_claim = b_sigma * sc2_body_claim + delta * a_sigma * sc2_mask_claim;
        let (sc2_proof, tau) = prove(
            sc2_claim,
            &mut vec![sc2_body_mles, sc2_mask_mles],
            &[b_sigma, delta * a_sigma],
            D.ilog2() as usize,
            transcript,
        );

        let mut eval_point = Vec::<F>::with_capacity(num_vars);
        eval_point.extend_from_slice(rho_outer);
        eval_point.extend_from_slice(sigma_outer);
        eval_point.extend_from_slice(&tau);

        let m_crt_mle_proof = if include_pcs {
            let (commitment, prover_state) = witness_and_prover_state.unwrap();
            Some(whir.prove(commitment, prover_state, &eval_point))
        } else {
            None
        };

        Proof {
            a_prime,
            b_prime,
            sc1_proof,
            sc2_proof,
            m_crt_mle_commitment,
            m_crt_mle_proof,
        }
    }

    /// Batched proof for k queries c_1..c_k against the same matrix: computes the k products
    /// c'_j = M c_j, then proves all k claims with one sum-check pair and one PCS evaluation proof
    /// (see `prove_batched_with_outputs`). With one query this is the same relation as `prove`,
    /// but `prove` is left untouched and remains the k = 1 path.
    pub fn prove_batched(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        m_rq_crt: &Matrix<F::BasePrimeField>,
        f_powers_of_omega: &[Vec<F>],
        fpr_powers_of_omega: &[Vec<F>],
        transcript: &mut Blake3Transcript<F>,
        c: &[Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>],
        include_pcs: bool,
    ) -> BatchedProof<D, F> {
        let outputs = c
            .iter()
            .map(|cj| extract_output::<D, F>(m_rq.mat_rlwe_vec_mul(cj)))
            .collect::<Vec<_>>();
        Self::prove_batched_with_outputs(
            m_rq,
            m_rq_crt,
            f_powers_of_omega,
            fpr_powers_of_omega,
            transcript,
            c,
            outputs,
            include_pcs,
        )
    }

    /// Proves the k claims "outputs[j] is the (sample-extracted) answer to c[j]" by absorbing the whole
    /// statement, squeezing gamma, and running the single-query sum-checks on the combined input
    /// c* = sum_j gamma^j c_j, whose claimed image is sum_j gamma^j c'_j. The sum-checks only touch the
    /// input side, so an honest run never needs the combined output; the verifier recombines it.
    /// Public so that tests can run a cheating prover (honest sum-checks, a false claimed output).
    pub fn prove_batched_with_outputs(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        m_rq_crt: &Matrix<F::BasePrimeField>,
        f_powers_of_omega: &[Vec<F>],
        fpr_powers_of_omega: &[Vec<F>],
        transcript: &mut Blake3Transcript<F>,
        c: &[Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>],
        outputs: Vec<Output<F::BasePrimeField>>,
        include_pcs: bool,
    ) -> BatchedProof<D, F> {
        let k = c.len();
        assert!(k >= 1 && outputs.len() == k);
        let width = m_rq.width();
        assert!(c.iter().all(|cj| cj.len() == width));

        let mut rng = get_rng();

        let num_vars = m_rq_crt.height().ilog2() as usize + m_rq_crt.width().ilog2() as usize;
        let m_crt_mle = MultilinearPolynomial::new(m_rq_crt.data.clone(), num_vars);
        let whir = Whir::<F>::new(num_vars, &mut rng);

        let mut m_crt_mle_commitment = vec![];
        let witness_and_prover_state = if include_pcs {
            let (witness, prover_state) = whir.commit(&m_crt_mle);
            m_crt_mle_commitment.extend_from_slice(prover_state.narg_string());
            Some((witness, prover_state))
        } else {
            None
        };

        transcript.absorb_bytes(&m_crt_mle_commitment);

        // Statement: all k inputs and all k claimed outputs, then the batching challenge.
        absorb_statement::<D, F>(transcript, c, &outputs);
        let gamma = transcript.squeeze(1)[0];
        let gamma_pows = gamma_powers(gamma, k);
        let g: &[F] = &gamma_pows;

        let rho = transcript.squeeze((D * m_rq.height()).ilog2() as usize);
        let (rho_outer, rho_inner) = rho.split_at(m_rq.height().ilog2() as usize);

        // scaling factor for the mask/body elements
        let delta = transcript.squeeze(1)[0];

        let sc1_num_vars = (D * width).ilog2() as usize;

        // Combined input c* = sum_j gamma^j c_j, over the extension field (assumes RLWE rank 1, as
        // `prove` does). Coefficient i of block blk of the mask (resp. body) of c*.
        let combine = |ring_idx: usize| -> Vec<F> {
            (0..width)
                .into_par_iter()
                .flat_map_iter(|blk| {
                    (0..D).map(move |i| {
                        let mut acc = F::ZERO;
                        for (cj, gj) in c.iter().zip(g.iter()) {
                            acc += gj.mul_by_base_prime_field(
                                &cj[blk].get_ring_element(ring_idx).unwrap().coeffs[i],
                            );
                        }
                        acc
                    })
                })
                .collect::<Vec<F>>()
        };
        let (a_star, b_star) = rayon::join(|| combine(0), || combine(K));
        let a_mle = MultilinearPolynomial::new(a_star, sc1_num_vars);
        let b_mle = MultilinearPolynomial::new(b_star, sc1_num_vars);

        let (N_mle_mask_partially_evaluated, N_mle_body_partially_evaluated, row_lin_comb) =
            compute_n_mle_partial_eval::<D, F>(m_rq_crt, rho_outer, rho_inner);

        let sc1_mask_mles = vec![a_mle, N_mle_mask_partially_evaluated];
        let sc1_body_mles = vec![b_mle, N_mle_body_partially_evaluated];

        let (sc1_mask_claim, sc1_body_claim) = rayon::join(
            || sum_over_boolean_hypercube(&sc1_mask_mles),
            || sum_over_boolean_hypercube(&sc1_body_mles),
        );
        let sc1_claim = sc1_body_claim + delta * sc1_mask_claim;

        let mut mle_groups = vec![sc1_body_mles, sc1_mask_mles];
        let (sc1_proof, sigma) = prove(
            sc1_claim,
            &mut mle_groups,
            &[F::one(), delta],
            sc1_num_vars,
            transcript,
        );

        let b_sigma = mle_groups[0][0].evals()[0];
        let a_sigma = mle_groups[1][0].evals()[0];

        let (sigma_outer, sigma_inner) = sigma.split_at(width.ilog2() as usize);

        let m_crt_mle_partially_evaluated =
            compute_m_crt_mle_partial_eval::<D, F>(m_rq_crt, &row_lin_comb, sigma_outer);

        let f_mle_partially_evaluated =
            compute_f_mle_partial_eval::<D, F>(sigma_inner, f_powers_of_omega);
        let fpr_mle_partially_evaluated =
            compute_fpr_mle_partial_eval::<D, F>(rho_inner, fpr_powers_of_omega);

        let d_inv = F::from(D as u64).inverse().unwrap();
        let fpr_body_mle_partially_evaluated =
            MultilinearPolynomial::new(vec![d_inv; D], D.ilog2() as usize);

        let sc2_body_mles = vec![
            fpr_body_mle_partially_evaluated,
            m_crt_mle_partially_evaluated.clone(),
            f_mle_partially_evaluated.clone(),
        ];

        let sc2_mask_mles = vec![
            fpr_mle_partially_evaluated,
            m_crt_mle_partially_evaluated,
            f_mle_partially_evaluated,
        ];

        let (sc2_mask_claim, sc2_body_claim) = rayon::join(
            || sum_over_boolean_hypercube(&sc2_mask_mles),
            || sum_over_boolean_hypercube(&sc2_body_mles),
        );
        let sc2_claim = b_sigma * sc2_body_claim + delta * a_sigma * sc2_mask_claim;
        let (sc2_proof, tau) = prove(
            sc2_claim,
            &mut vec![sc2_body_mles, sc2_mask_mles],
            &[b_sigma, delta * a_sigma],
            D.ilog2() as usize,
            transcript,
        );

        let mut eval_point = Vec::<F>::with_capacity(num_vars);
        eval_point.extend_from_slice(rho_outer);
        eval_point.extend_from_slice(sigma_outer);
        eval_point.extend_from_slice(&tau);

        let m_crt_mle_proof = if include_pcs {
            let (commitment, prover_state) = witness_and_prover_state.unwrap();
            Some(whir.prove(commitment, prover_state, &eval_point))
        } else {
            None
        };

        BatchedProof {
            outputs,
            sc1_proof,
            sc2_proof,
            m_crt_mle_commitment,
            m_crt_mle_proof,
        }
    }
}

fn compute_n_mle_partial_eval<const D: usize, F: Field>(
    m_rq_crt: &Matrix<F::BasePrimeField>,
    rho_outer: &[F],
    rho_inner: &[F],
) -> (MultilinearPolynomial<F>, MultilinearPolynomial<F>, Vec<F>) {
    // the first step is to compress all the block rows of N into a single block row.
    // This can be done efficiently in the CRT representation - each ring element is randomly linearly combined using the outer part of rho_1.
    // iterate through each block row, multiply each Rq element by the corresponding rho_outer element, and sum them up.

    let tensor_rho_outer = tensor(rho_outer);
    let tensor_rho_inner = tensor(rho_inner);
    let tensor_rho_inner_crt = TfheBasedNtt::fwd_over_field::<F>(&tensor_rho_inner);

    let width = m_rq_crt.width();
    let row_lin_comb = m_rq_crt
        .data
        .par_chunks(width)
        .zip(tensor_rho_outer.par_iter())
        .map(|(row, r_outer)| {
            row.iter()
                .map(|slot| r_outer.mul_by_base_prime_field(slot))
                .collect::<Vec<F>>()
        })
        .reduce(
            || vec![F::ZERO; width],
            |mut acc, row| {
                for (a, r) in acc.iter_mut().zip(row.iter()) {
                    *a += *r;
                }
                acc
            },
        );

    // Compute partial_evals_mask and partial_evals_body in parallel
    let (partial_evals_mask, partial_evals_body) = rayon::join(
        || {
            // pointwise multiply the conjugate of each block by the corresponding ring element associated to rho_inner
            // this is done by reversing the order of the slots (conjugating the ring element represented by the block) and then multiplying pointwise by rho_inner
            row_lin_comb
                .par_chunks(D)
                .flat_map_iter(|elt_crt| {
                    let a = elt_crt
                        .iter()
                        .rev()
                        .zip(tensor_rho_inner_crt.iter())
                        .map(|(slot, r_inner)| r_inner.mul(slot))
                        .collect::<Vec<F>>();
                    TfheBasedNtt::inv_over_field::<F>(&a)
                })
                .collect::<Vec<F>>()
        },
        || {
            // evaluating the N mle at (rho_outer, \vec 0) for the body sum-check
            // This optimization is correct because tensor(\vec 0) = [1, 0, ..., 0],
            // which implies that ntt(tensor(\vec 0)) = [1, 1, ..., 1]
            row_lin_comb
                .par_chunks(D)
                .flat_map_iter(|elt_crt| {
                    let a = elt_crt.iter().rev().copied().collect::<Vec<F>>();
                    TfheBasedNtt::inv_over_field::<F>(&a)
                })
                .collect::<Vec<F>>()
        },
    );

    (
        MultilinearPolynomial::new(partial_evals_mask, width.ilog2() as usize),
        MultilinearPolynomial::new(partial_evals_body, width.ilog2() as usize),
        row_lin_comb,
    )
}

fn compute_m_crt_mle_partial_eval<const D: usize, F: Field>(
    _m_rq_crt: &Matrix<F::BasePrimeField>,
    row_lin_comb: &[F],
    sigma_outer: &[F],
) -> MultilinearPolynomial<F> {
    let tensor_sigma_outer = tensor(sigma_outer);
    let col_lin_comb = row_lin_comb
        .par_chunks(D)
        .zip(tensor_sigma_outer.par_iter())
        .map(|(col, s_outer)| col.iter().map(|slot| s_outer.mul(slot)).collect::<Vec<F>>())
        .reduce(
            || vec![F::ZERO; D],
            |mut acc, col| {
                for (a, c) in acc.iter_mut().zip(col.iter()) {
                    *a += *c;
                }
                acc
            },
        );

    MultilinearPolynomial::new(col_lin_comb, D.ilog2() as usize)
}
