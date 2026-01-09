use std::{marker::PhantomData, ops::Mul};

use ark_ff::{FftField, Field};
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
        let mut x_bytes_to_absorb = vec![];
        for ct in c.iter() {
            // consider body only (compressed ciphertext)
            let el = ct.get_ring_element(1).unwrap();
            el.serialize(&mut x_bytes_to_absorb).unwrap();
        }
        transcript.absorb_bytes_par(&x_bytes_to_absorb);

        let sc1_num_vars = (D * m_rq.width()).ilog2() as usize; // first sumcheck has log n + log D free variables

        // println!("C: {:?}", c);
        let c_prime = m_rq.mat_rlwe_vec_mul(&c);
        // println!("C prime: {:?}", c_prime);

        let mut c_prime_bytes_to_absorb = vec![];
        for ct in c_prime.iter() {
            // only consider body for now
            let el = ct.get_ring_element(1).unwrap();
            el.serialize(&mut c_prime_bytes_to_absorb).unwrap();
        }
        transcript.absorb_bytes_par(&c_prime_bytes_to_absorb);

        let rho = transcript.squeeze((D * m_rq.height()).ilog2() as usize);
        let (rho_outer, rho_inner) = rho.split_at(m_rq.height().ilog2() as usize);

        // println!("rho_1: {:?}", rho_1);

        let c_mle = compute_c_mle::<D, F>(c, sc1_num_vars);
        // println!("C MLE: {:?}", c_mle);

        let (N_mle_partially_evaluated, row_lin_comb) =
            compute_n_mle_partial_eval::<D, F>(m_rq_crt, rho_outer, rho_inner);

        // TODO: figure out commitment logic

        let mut sc1_mles = vec![c_mle, N_mle_partially_evaluated];

        let sc1_claim = sum_over_boolean_hypercube(&sc1_mles);

        // println!("SC1 claim: {:?}", sc1_claim);

        let (sc1_proof, sigma) = prove(sc1_claim, &mut sc1_mles, sc1_num_vars, transcript);

        let (sigma_outer, sigma_inner) = sigma.split_at(m_rq.width().ilog2() as usize);

        let m_crt_mle_partially_evaluated =
            compute_m_crt_mle_partial_eval::<D, F>(m_rq_crt, &row_lin_comb, sigma_outer);

        let f_mle_partially_evaluated = compute_f_mle_partial_eval::<D, F>(sigma_inner);
        let fpr_mle_partially_evaluated = compute_fpr_mle_partial_eval::<D, F>(rho_inner);

        // At this point I have all the MLEs required for the sumcheck.

        let mut sc2_mles = vec![
            fpr_mle_partially_evaluated,
            m_crt_mle_partially_evaluated.clone(),
            f_mle_partially_evaluated,
        ];

        let sc2_claim = sum_over_boolean_hypercube(&sc2_mles);
        let (sc2_proof, tau) = prove(sc2_claim, &mut sc2_mles, D.ilog2() as usize, transcript);

        // TODO: plug in whir here
        let tensor_tau = tensor(&tau);
        let m_crt_mle_proof = m_crt_mle_partially_evaluated
            .evals()
            .iter()
            .zip(&tensor_tau)
            .map(|(eval, t)| *eval * *t)
            .sum::<F>();

        Proof {
            c_prime,
            sc1_proof,
            sc2_proof,
            m_crt_mle_proof,
        }
    }
}

fn compute_c_mle<const D: usize, F: Field>(
    c: &Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
    num_vars: usize,
) -> MultilinearPolynomial<F> {
    // consider only body for now
    let c_crt_mle_evals = c
        .iter()
        .flat_map(|ct| {
            ct.get_ring_element(1)
                .unwrap()
                // .ntt_fwd()
                .coeffs
                .iter()
                .map(|slot| F::from_base_prime_field(*slot))
                .collect::<Vec<F>>()
        })
        .collect::<Vec<F>>();

    MultilinearPolynomial::new(c_crt_mle_evals, num_vars)
}

fn compute_n_mle_partial_eval<const D: usize, F: Field>(
    m_rq_crt: &Matrix<F::BasePrimeField>,
    rho_outer: &[F],
    rho_inner: &[F],
) -> (MultilinearPolynomial<F>, Vec<F>) {
    // the first step is to compress all the block rows of N into a single block row.
    // This can be done efficiently in the CRT representation - each ring element is randomly linearly combined using the outer part of rho_1.
    // iterate through each block row, multiply each Rq element by the corresponding rho_outer element, and sum them up.

    let tensor_rho_outer = tensor(rho_outer);
    let tensor_rho_inner = tensor(rho_inner);
    // println!("Rho outer: {:?}\n", tensor_rho_outer);
    // println!("Rho inner: {:?}\n", tensor_rho_inner);
    let tensor_rho_inner_crt = TfheBasedNtt::fwd_over_field::<F>(&tensor_rho_inner);

    let row_lin_comb = m_rq_crt
        .data
        .chunks(m_rq_crt.width())
        .zip(tensor_rho_outer.iter())
        .map(|(row, r_outer)| {
            let scaled_row = row
                .iter()
                .map(|slot| r_outer.mul_by_base_prime_field(slot))
                .collect::<Vec<F>>();
            // println!("Scaled row: {:?}\n", scaled_row);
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
    let partial_evals = row_lin_comb
        .clone()
        .chunks(D)
        .flat_map(|elt_crt| {
            // println!("Elt crt before conjugation: {:?}\n", elt_crt);
            let a = elt_crt
                .iter()
                .rev()
                .zip(tensor_rho_inner_crt.iter())
                .map(|(slot, r_inner)| r_inner.mul(slot))
                .collect::<Vec<F>>();
            TfheBasedNtt::inv_over_field::<F>(&a)
        })
        .collect::<Vec<F>>();

    // println!("N_MLE evals: {:?}\n", partial_evals);

    (
        MultilinearPolynomial::new(partial_evals, m_rq_crt.width().ilog2() as usize),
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

fn compute_z1_mles<const D: usize, F: Field>(
    m_rq: &Matrix<CyclotomicRing<D, F::BasePrimeField>>,
    m_mle: &MultilinearPolynomial<F>,
    x: &Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
    num_vars: usize,
    beta: &Vec<F>,
    powers_of_alpha: &Vec<F>,
    vec_tau: &Vec<F>,
) -> Vec<MultilinearPolynomial<F>> {
    // this might not be very efficient memory-wise, but we need it to keep genericity in the sumcheck prover.
    // TODO: send minimal information to the sumcheck prover and a function describing how to pad the MLEs
    let padded_alpha_mle_evals = (0..m_rq.width() * m_rq.height())
        .flat_map(|_| powers_of_alpha.clone())
        .collect::<Vec<_>>();

    let alpha_mle = MultilinearPolynomial::new(padded_alpha_mle_evals, num_vars);

    let x_batched = x
        .par_iter()
        .map(|ct| {
            ct.get_ring_element(0)
                .unwrap()
                .coeffs
                .iter()
                .zip(ct.get_ring_element(1).unwrap().coeffs.iter())
                .map(|(c0, c1)| {
                    beta[0].mul_by_base_prime_field(c0) + beta[1].mul_by_base_prime_field(c1)
                })
                .collect::<Vec<F>>()
        })
        .flatten()
        .collect::<Vec<F>>();

    let x_alpha_mle_evals = x_batched
        .chunks(D)
        .map(|chunk| {
            chunk
                .iter()
                .zip(powers_of_alpha.iter())
                .map(|(c, a)| c.mul(a))
                .sum::<F>()
        })
        .collect::<Vec<F>>();

    // pad x_alpha_mle_evals
    let padded_x_alpha_mle_evals = (0..m_rq.height() as usize)
        .flat_map(|_| {
            x_alpha_mle_evals
                .iter()
                .map(|e| vec![*e; D])
                .flatten()
                .collect::<Vec<F>>()
        })
        .collect::<Vec<F>>();

    let x_alpha_mle: MultilinearPolynomial<F> =
        MultilinearPolynomial::new(padded_x_alpha_mle_evals, num_vars);

    // compute eq polynomial
    let m = m_rq.height().ilog2() as usize;
    let mut eq_tau_mle_evals = Vec::<F>::with_capacity(1 << m);
    build_eq_poly(&vec_tau, &mut eq_tau_mle_evals);

    let padded_eq_tau_mle_evals = eq_tau_mle_evals
        .iter()
        .map(|e| vec![*e; m_rq.width() as usize * D])
        .flatten()
        .collect::<Vec<F>>();

    let eq_tau_mle = MultilinearPolynomial::new(padded_eq_tau_mle_evals, num_vars);

    vec![
        eq_tau_mle,
        m_mle.clone(),
        x_alpha_mle.clone(),
        alpha_mle.clone(),
    ]
}

fn compute_r_bpf_mle_evals<const D: usize, F: Field>(
    vec_quotients: &Vec<Vec<PolynomialRing<D, F::BasePrimeField>>>,
) -> (Vec<F::BasePrimeField>, Vec<F::BasePrimeField>) {
    let r0_mle_base_prime_f_evals = vec_quotients
        .iter()
        .flat_map(|quotients| &quotients[0].coeffs[0..D]) // only consider the lower order coefficients
        .copied()
        .collect::<Vec<F::BasePrimeField>>();

    let r1_mle_base_prime_f_evals = vec_quotients
        .iter()
        .flat_map(|quotients| &quotients[1].coeffs[0..D]) // only consider the lower order coefficients
        .copied()
        .collect::<Vec<F::BasePrimeField>>();

    (r0_mle_base_prime_f_evals, r1_mle_base_prime_f_evals)
}

fn compute_z3_mles<const D: usize, F: Field>(
    powers_of_alpha: &Vec<F>,
    r0_mle_base_prime_f_evals: &Vec<F::BasePrimeField>,
    r1_mle_base_prime_f_evals: &Vec<F::BasePrimeField>,
    beta: &Vec<F>,
    z3_num_vars: usize,
    vec_tau: &Vec<F>,
) -> Vec<MultilinearPolynomial<F>> {
    let batched_r_mle_evals = r0_mle_base_prime_f_evals
        .iter()
        .zip(r1_mle_base_prime_f_evals.iter())
        .map(|(e0, e1)| beta[0].mul_by_base_prime_field(&e0) + beta[1].mul_by_base_prime_field(&e1))
        .collect::<Vec<F>>();

    let batched_r_mle_evals_len = batched_r_mle_evals.len();
    let batched_r_mle = MultilinearPolynomial::new(batched_r_mle_evals, z3_num_vars);

    let padded_alpha_mle_evals = (0..batched_r_mle_evals_len / D)
        .flat_map(|_| powers_of_alpha.clone())
        .collect::<Vec<_>>();
    let alpha_mle = MultilinearPolynomial::new(padded_alpha_mle_evals, z3_num_vars);

    // compute eq polynomial
    let m = (batched_r_mle_evals_len / D).ilog2() as usize;
    let mut eq_tau_mle_evals = Vec::<F>::with_capacity(1 << m);
    build_eq_poly(&vec_tau, &mut eq_tau_mle_evals);

    let padded_eq_tau_mle_evals = eq_tau_mle_evals
        .iter()
        .map(|e| vec![*e; D])
        .flatten()
        .collect::<Vec<F>>();

    let eq_tau_mle = MultilinearPolynomial::new(padded_eq_tau_mle_evals, z3_num_vars);

    vec![eq_tau_mle, batched_r_mle, alpha_mle]
}

// let n_mle = compute_n_mle();

//     let mut beta = transcript.squeeze(1);
//     beta.push(beta[0] * beta[0]);

//     let x_polyring = x
//         .iter()
//         .map(|elem| elem.lift_to_polynomial_ring())
//         .collect::<Vec<_>>();

//     let y_polyring = m_polyring.mat_rlwe_vec_mul(&x_polyring);

//     let (vec_quotients, _vec_remainders): (
//         Vec<Vec<PolynomialRing<D, F::BasePrimeField>>>,
//         Vec<Vec<CyclotomicRing<D, F::BasePrimeField>>>,
//     ) = y_polyring
//         .iter()
//         .map(|ct| ct.long_division_by_cyclotomic())
//         .collect();

//     let mut rng = get_rng();
//     let z3_num_vars = z1_num_vars - m_rq.width().ilog2() as usize;

//     let (r0_mle_base_prime_f_evals, r1_mle_base_prime_f_evals) =
//         compute_r_bpf_mle_evals::<D, F>(&vec_quotients);

//     let r0_mle_over_base_prime_f =
//         MultilinearPolynomial::new(r0_mle_base_prime_f_evals.clone(), z3_num_vars);
//     let whir_r0_mle = Whir::<F>::new(r0_mle_over_base_prime_f.num_variables(), &mut rng);

//     let r1_mle_over_base_prime_f =
//         MultilinearPolynomial::new(r1_mle_base_prime_f_evals.clone(), z3_num_vars);
//     let whir_r1_mle = Whir::<F>::new(r1_mle_over_base_prime_f.num_variables(), &mut rng);

//     let mut r0_commitment = vec![];
//     let whir_r0_mle_commitment_and_prover_state = if include_pcs {
//         let (commitment, prover_state) = whir_r0_mle.commit(&r0_mle_over_base_prime_f);
//         r0_commitment.extend_from_slice(prover_state.narg_string());
//         Some((commitment, prover_state))
//     } else {
//         None
//     };

//     let mut r1_commitment = vec![];
//     let whir_r1_mle_commitment_and_prover_state = if include_pcs {
//         let (commitment, prover_state) = whir_r1_mle.commit(&r1_mle_over_base_prime_f);
//         r1_commitment.extend_from_slice(prover_state.narg_string());
//         Some((commitment, prover_state))
//     } else {
//         None
//     };

//     let whir_m_mle = Whir::<F>::new(m_mle_over_base_f.num_variables(), &mut rng);

//     let mut m_commitment = vec![];
//     let whir_m_mle_commitment_and_prover_state = if include_pcs {
//         let (commitment, prover_state) = whir_m_mle.commit(&m_mle_over_base_f);
//         m_commitment.extend_from_slice(prover_state.narg_string());
//         Some((commitment, prover_state))
//     } else {
//         None
//     };

//     // mat vec mul -- this value should coincide with vec_remainders
//     // maybe it would be better to compute it from `y_polyring`
//     let y = m_rq.mat_rlwe_vec_mul(&x);

//     // assumes RLWE rank is 1
//     let y_batched = y
//         .par_iter()
//         .map(|ct| {
//             ct.get_ring_element(0)
//                 .unwrap()
//                 .coeffs
//                 .iter()
//                 .zip(ct.get_ring_element(1).unwrap().coeffs.iter())
//                 .map(|(c0, c1)| {
//                     beta[0].mul_by_base_prime_field(&c0) + beta[1].mul_by_base_prime_field(&c1)
//                 })
//                 .collect::<Vec<F>>()
//         })
//         .flatten()
//         .collect::<Vec<F>>();

//     let mut y_bytes_to_absorb = vec![];
//     for y_batched_i in y_batched.iter() {
//         y_batched_i
//             .serialize_uncompressed(&mut y_bytes_to_absorb)
//             .unwrap();
//     }

//     transcript.absorb_bytes_par(&y_bytes_to_absorb);
//     transcript.absorb_bytes(&r0_commitment);
//     transcript.absorb_bytes(&r1_commitment);

//     let mut challenges = transcript.squeeze(m_rq.height().ilog2() as usize + 1);

//     let alpha = challenges.pop().unwrap();
//     let vec_tau = challenges;

//     // let start = Instant::now();
//     let powers_of_alpha: Vec<F> = (0..D)
//         .scan(F::one(), |state, _| {
//             let result = *state;
//             *state *= alpha;
//             Some(result)
//         })
//         .collect();

//     let mut z1_mles = compute_z1_mles(
//         &m_rq,
//         &m_mle,
//         x,
//         z1_num_vars,
//         &beta,
//         &powers_of_alpha,
//         &vec_tau,
//     );

//     let z1_claim = sum_over_boolean_hypercube(&z1_mles);

//     let (z1_sumcheck_proof, z1_challenges) =
//         prove(z1_claim, &mut z1_mles, z1_num_vars, transcript);

//     // z_3
//     let mut z3_mles = compute_z3_mles::<D, F>(
//         &powers_of_alpha,
//         &r0_mle_base_prime_f_evals,
//         &r1_mle_base_prime_f_evals,
//         &beta,
//         z3_num_vars,
//         &vec_tau,
//     );

//     let z3_claim = sum_over_boolean_hypercube(&z3_mles);

//     let (z3_sumcheck_proof, z3_challenges) =
//         prove(z3_claim, &mut z3_mles, z3_num_vars, transcript);

//     // Whir proofs for r_mle and m_mle.
//     let (m_mle_proof, r0_mle_proof, r1_mle_proof) = if include_pcs {
//         let (r0_mle_commitment, r0_mle_prover_state) =
//             whir_r0_mle_commitment_and_prover_state.unwrap();

//         let r0_mle_proof =
//             whir_r0_mle.prove(r0_mle_commitment, r0_mle_prover_state, &z3_challenges);

//         let (r1_mle_commitment, r1_mle_prover_state) =
//             whir_r1_mle_commitment_and_prover_state.unwrap();

//         let r1_mle_proof =
//             whir_r1_mle.prove(r1_mle_commitment, r1_mle_prover_state, &z3_challenges);

//         let (m_mle_commitment, m_mle_prover_state) =
//             whir_m_mle_commitment_and_prover_state.unwrap();
//         let m_mle_proof =
//             whir_m_mle.prove(m_mle_commitment, m_mle_prover_state, &z1_challenges);

//         (Some(m_mle_proof), Some(r0_mle_proof), Some(r1_mle_proof))
//     } else {
//         (None, None, None)
//     };

//     Proof {
//         y,
//         z1_sumcheck_proof,
//         z3_sumcheck_proof,
//         r0_commitment,
//         r1_commitment,
//         r0_mle_proof,
//         r1_mle_proof,
//         m_mle_proof,
//     }
// }
