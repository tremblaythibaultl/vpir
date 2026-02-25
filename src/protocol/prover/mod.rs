use std::{marker::PhantomData, ops::Mul};

use ark_ff::{FftField, Field, PrimeField};
use ark_serialize::CanonicalSerialize;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use crate::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{Field7, Field7_2},
        linalg::Matrix,
        ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
        polynomial_ring::PolynomialRing,
    },
    protocol::{
        Proof,
        pcs::whir::Whir,
        sumcheck::{multilinear::MultilinearPolynomial, prove},
        transcript::Blake3Transcript,
        utils::{
            build_eq_poly, compute_f_mle_partial_eval, compute_fpr_mle_partial_eval,
            sum_over_boolean_hypercube, tensor,
        },
    },
    rand::get_rng,
    rlwe::RLWE,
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
        Blake3Transcript<F>,
    ) {
        // interpret each row as a ring elements and rearrange columns
        let m_rq = m.lift_to_rq::<D>();

        // get the NTT representation of every Rq elt in m_rq
        let m_rq_crt = Matrix::<F::BasePrimeField>::from_vec(
            m_rq.data.iter().map(|r| r.ntt_fwd()).flatten().collect(),
            m_rq.width() * D,
        );

        let mut transcript = Blake3Transcript::<F>::new();

        for elem in m.data.iter() {
            transcript.absorb(&F::from_base_prime_field(*elem))
        }

        (m_rq, m_rq_crt, transcript)
    }

    pub fn prove(
        m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
        m_rq_crt: &Matrix<F::BasePrimeField>,
        transcript: &mut Blake3Transcript<F>,
        c: &Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
        include_pcs: bool,
    ) -> Proof<D, F> {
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
        let delta = transcript.squeeze(1)[0];

        let c_prime = m_rq.mat_rlwe_vec_mul(&c);

        // assumes RLWE rank is 1
        // TODO: can remove clone here by taking (moving) mask vector
        let a_prime = c_prime
            .par_iter()
            .map(|ct| ct.get_ring_element(0).unwrap().coeffs.clone())
            .flatten()
            .collect::<Vec<F::BasePrimeField>>();

        // only retrieve first coefficient of the body of the result (sample extraction)
        let b_prime = c_prime
            .par_iter()
            .map(|ct| ct.get_ring_element(1).unwrap().coeffs[0])
            .collect::<Vec<F::BasePrimeField>>();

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

        let sc1_num_vars = (D * m_rq.width()).ilog2() as usize; // first sumcheck has log n + log D free variables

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

        let a_mle_evals = c
            .iter()
            .flat_map(|ct| {
                ct.get_ring_element(0)
                    .unwrap()
                    .coeffs
                    .iter()
                    .map(|c| F::from_base_prime_field(*c))
            })
            .collect::<Vec<F>>();
        let a_mle = MultilinearPolynomial::new(a_mle_evals, sc1_num_vars);

        let b_mle_evals = c
            .iter()
            .flat_map(|ct| {
                ct.get_ring_element(1)
                    .unwrap()
                    .coeffs
                    .iter()
                    .map(|c| F::from_base_prime_field(*c))
            })
            .collect::<Vec<F>>();
        let b_mle = MultilinearPolynomial::new(b_mle_evals, sc1_num_vars);

        let (N_mle_mask_partially_evaluated, N_mle_body_partially_evaluated, row_lin_comb) =
            compute_n_mle_partial_eval::<D, F>(m_rq_crt, rho_outer, rho_inner);

        // TODO: figure out commitment logic

        let sc1_mask_mles = vec![a_mle, N_mle_mask_partially_evaluated];
        let sc1_body_mles = vec![b_mle, N_mle_body_partially_evaluated];

        let sc1_mask_claim = sum_over_boolean_hypercube(&sc1_mask_mles);
        let sc1_body_claim = sum_over_boolean_hypercube(&sc1_body_mles);
        let sc1_claim = sc1_body_claim + delta * sc1_mask_claim;

        let (sc1_proof, sigma) = prove(
            sc1_claim,
            &mut vec![sc1_body_mles, sc1_mask_mles],
            &[F::one(), delta],
            sc1_num_vars,
            transcript,
        );

        let (sigma_outer, sigma_inner) = sigma.split_at(m_rq.width().ilog2() as usize);

        // Compute a(sigma) and b(sigma) for SC2 batching coefficients.
        // This ensures sc2_claim = b_eval * N_body(sigma) + delta * a_eval * N_mask(sigma)
        //                        = sc1_final_claim, making the link between SC1 and SC2 trivial.
        let tensor_sigma = tensor(&sigma);
        let a_eval: F = c
            .iter()
            .flat_map(|ct| {
                ct.get_ring_element(0)
                    .unwrap()
                    .coeffs
                    .iter()
                    .map(|c| F::from_base_prime_field(*c))
            })
            .zip(tensor_sigma.iter())
            .map(|(a, s)| a * s)
            .sum();
        let b_eval: F = c
            .iter()
            .flat_map(|ct| {
                ct.get_ring_element(1)
                    .unwrap()
                    .coeffs
                    .iter()
                    .map(|c| F::from_base_prime_field(*c))
            })
            .zip(tensor_sigma.iter())
            .map(|(b, s)| b * s)
            .sum();

        let m_crt_mle_partially_evaluated =
            compute_m_crt_mle_partial_eval::<D, F>(m_rq_crt, &row_lin_comb, sigma_outer);

        let f_mle_partially_evaluated = compute_f_mle_partial_eval::<D, F>(sigma_inner);
        let fpr_mle_partially_evaluated = compute_fpr_mle_partial_eval::<D, F>(rho_inner);

        let sc2_mask_mles = vec![
            fpr_mle_partially_evaluated,
            m_crt_mle_partially_evaluated.clone(),
            f_mle_partially_evaluated.clone(),
        ];
        // TODO: change this
        let fpr_body_mle_partially_evaluated =
            compute_fpr_mle_partial_eval::<D, F>(vec![F::zero(); rho_inner.len()].as_slice());

        let sc2_body_mles = vec![
            fpr_body_mle_partially_evaluated,
            m_crt_mle_partially_evaluated.clone(),
            f_mle_partially_evaluated.clone(),
        ];

        let sc2_mask_claim = sum_over_boolean_hypercube(&sc2_mask_mles);
        let sc2_body_claim = sum_over_boolean_hypercube(&sc2_body_mles);
        let sc2_claim = b_eval * sc2_body_claim + delta * a_eval * sc2_mask_claim;
        let (sc2_proof, tau) = prove(
            sc2_claim,
            &mut vec![sc2_body_mles, sc2_mask_mles],
            &[b_eval, delta * a_eval],
            D.ilog2() as usize,
            transcript,
        );

        let m_crt_mle_proof = if include_pcs {
            // TODO: plug in whir here
            let tensor_tau = tensor(&tau);
            Some(
                m_crt_mle_partially_evaluated
                    .evals()
                    .iter()
                    .zip(&tensor_tau)
                    .map(|(eval, t)| *eval * *t)
                    .sum::<F>(),
            )
        } else {
            None
        };

        Proof {
            a_prime,
            b_prime,
            sc1_proof,
            sc2_proof,
            m_crt_mle_proof,
        }
    }
}

fn compute_n_mle_partial_eval<const D: usize, F: Field>(
    m_rq_crt: &Matrix<F::BasePrimeField>,
    rho_outer: &[F],
    rho_inner: &[F],
    // delta: F,
) -> (MultilinearPolynomial<F>, MultilinearPolynomial<F>, Vec<F>) {
    // the first step is to compress all the block rows of N into a single block row.
    // This can be done efficiently in the CRT representation - each ring element is randomly linearly combined using the outer part of rho_1.
    // iterate through each block row, multiply each Rq element by the corresponding rho_outer element, and sum them up.

    let tensor_rho_outer = tensor(rho_outer);
    let tensor_rho_inner = tensor(rho_inner);
    let tensor_rho_inner_crt = TfheBasedNtt::fwd_over_field::<F>(&tensor_rho_inner);
    let tensor_zero = tensor(&vec![F::zero(); rho_inner.len()]);
    let tensor_zero_crt = TfheBasedNtt::fwd_over_field::<F>(&tensor_zero);

    let row_lin_comb = m_rq_crt
        .data
        .chunks(m_rq_crt.width())
        .zip(tensor_rho_outer.iter())
        .map(|(row, r_outer)| {
            let scaled_row = row
                .iter()
                .map(|slot| r_outer.mul_by_base_prime_field(slot))
                .collect::<Vec<F>>();
            scaled_row
        })
        .fold(Vec::<F>::with_capacity(m_rq_crt.width()), |mut acc, row| {
            if acc.is_empty() {
                acc.extend_from_slice(&row);
            } else {
                for (i, elem) in row.iter().enumerate() {
                    acc[i] += *elem;
                }
            }
            acc
        });
    // now pointwise multiply the conjugate of each block by the corresponding ring element associated to rho_inner
    // this is done by reversing the order of the slots (conjugating the ring element represented by the block) and then multiplying pointwise by rho_inner
    let partial_evals_mask = row_lin_comb
        .clone()
        .chunks(D)
        .flat_map(|elt_crt| {
            let a = elt_crt
                .iter()
                .rev()
                .zip(tensor_rho_inner_crt.iter())
                .map(|(slot, r_inner)| r_inner.mul(slot))
                .collect::<Vec<F>>();
            TfheBasedNtt::inv_over_field::<F>(&a)
        })
        .collect::<Vec<F>>();

    // TODO: tensor 0 is [1, 0, 0, ..., 0]
    // and its crt is [1, 1, 1, ..., 1]
    // hence the following may be optimized.

    let partial_evals_body = row_lin_comb
        .clone()
        .chunks(D)
        .flat_map(|elt_crt| {
            let a = elt_crt
                .iter()
                .rev()
                .zip(tensor_zero_crt.iter())
                .map(|(slot, z)| z.mul(slot))
                .collect::<Vec<F>>();
            TfheBasedNtt::inv_over_field::<F>(&a)
        })
        .collect::<Vec<F>>();

    (
        MultilinearPolynomial::new(partial_evals_mask, m_rq_crt.width().ilog2() as usize),
        MultilinearPolynomial::new(partial_evals_body, m_rq_crt.width().ilog2() as usize),
        row_lin_comb,
    )
}

fn compute_m_crt_mle_partial_eval<const D: usize, F: Field>(
    m_rq_crt: &Matrix<F::BasePrimeField>,
    row_lin_comb: &[F],
    sigma_outer: &[F],
) -> MultilinearPolynomial<F> {
    let tensor_sigma_outer = tensor(sigma_outer);
    let col_lin_comb = row_lin_comb
        .chunks(D)
        .zip(tensor_sigma_outer.iter())
        .map(|(col, s_outer)| {
            let scaled_col = col.iter().map(|slot| s_outer.mul(slot)).collect::<Vec<F>>();
            scaled_col
        })
        .fold(Vec::<F>::with_capacity(m_rq_crt.width()), |mut acc, col| {
            if acc.is_empty() {
                acc.extend_from_slice(&col);
            } else {
                for (i, elem) in col.iter().enumerate() {
                    acc[i] += *elem;
                }
            }
            acc
        });

    MultilinearPolynomial::new(col_lin_comb, D.ilog2() as usize)
}
