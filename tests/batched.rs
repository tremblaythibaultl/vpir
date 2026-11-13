//! Batched k-query proof: completeness, exact decryption of every answer, and rejection of tampered
//! answers (after the fact, and by a cheating prover whose transcript is consistent with the false claim).
use std::ops::Neg;

use ark_ff::PrimeField;
use matvecmul::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{Field64, Field64_2},
        linalg::Matrix,
    },
    protocol::{BatchedProof, batch::extract_output, prover::Prover, verifier::Verifier},
    rlwe::{LWE, RLWE, encrypt, lwe_decrypt},
};

const D: usize = 1 << 10;
const P: usize = 1 << 8;
const H: usize = 4;
const T: usize = 2;
type F = Field64;
type F2 = Field64_2;
type Ct = RLWE<CyclotomicRing<D, F>>;

struct Setup {
    m: Matrix<F>,
    sk: Vec<CyclotomicRing<D, F>>,
    cs: Vec<Vec<Ct>>,
    expected: Vec<Vec<F>>,
}

fn setup(k: usize, onehot: bool) -> Setup {
    let width = T * D;
    let data = (1..=H * width).map(|x| F::from((x as u64 * 2654435761) % P as u64)).collect::<Vec<_>>();
    let m = Matrix::from_vec(data, width);
    let sk = vec![CyclotomicRing::<D, F>::get_random_ter()];
    let vs: Vec<Vec<u64>> = (0..k)
        .map(|j| {
            if onehot {
                (0..width).map(|i| if i == (width / 3 + j * (width / k)) % width { 1 } else { 0 }).collect()
            } else {
                (0..width).map(|i| ((i + 31 * j) as u64 * 40503) % P as u64).collect()
            }
        })
        .collect();
    let expected = vs
        .iter()
        .map(|v| {
            m.mat_vec_mul(&v.iter().map(|&x| F::from(x)).collect())
                .iter()
                .map(|y| F::from(y.into_bigint().0[0] % P as u64))
                .collect()
        })
        .collect();
    let cs = vs.iter().map(|v| v.chunks(D).map(|s| encrypt::<D, P, F>(&sk, s)).collect()).collect();
    Setup { m, sk, cs, expected }
}

fn decrypt(sk: &CyclotomicRing<D, F>, a_prime: &[F], b_prime: &[F]) -> Vec<F> {
    a_prime
        .chunks(D)
        .zip(b_prime)
        .map(|(a, b)| {
            let mut r = vec![a[0]];
            a.iter().skip(1).rev().for_each(|x| r.push(x.neg()));
            lwe_decrypt::<D, P, F>(&sk.coeffs, &LWE { mask: r, body: *b })
        })
        .collect()
}

fn prove(s: &Setup) -> BatchedProof<D, F2> {
    let (m_rq, m_rq_crt, fp, fprp, mut tr) = Prover::<D, F2>::preprocess(&s.m);
    Prover::<D, F2>::prove_batched(&m_rq, &m_rq_crt, &fp, &fprp, &mut tr, &s.cs, true)
}

fn verify(s: &Setup, cs: &[Vec<Ct>], proof: &BatchedProof<D, F2>) -> Result<Vec<F2>, usize> {
    let (m_rq, fp, fprp, mut tr) = Verifier::<D, F2>::preprocess(&s.m);
    Verifier::<D, F2>::verify_batched(&m_rq, &fp, &fprp, &mut tr, cs, proof)
}

#[test]
fn batched_completeness_and_decryption() {
    for (k, onehot) in [(1, true), (3, true), (3, false)] {
        let s = setup(k, onehot);
        let proof = prove(&s);
        assert!(verify(&s, &s.cs, &proof).is_ok(), "k={} onehot={}", k, onehot);
        for j in 0..k {
            let (a, b) = &proof.outputs[j];
            assert_eq!(decrypt(&s.sk[0], a, b), s.expected[j], "k={} j={}", k, j);
        }
    }
}

#[test]
fn batched_k1_answer_matches_single_query_prover() {
    let s = setup(1, true);
    let (m_rq, m_rq_crt, fp, fprp, mut tr) = Prover::<D, F2>::preprocess(&s.m);
    let single = Prover::<D, F2>::prove(&m_rq, &m_rq_crt, &fp, &fprp, &mut tr, s.cs[0].clone(), true);
    let batched = prove(&s);
    assert_eq!(batched.outputs[0].0, single.a_prime);
    assert_eq!(batched.outputs[0].1, single.b_prime);
}

#[test]
fn batched_rejects_tampered_answer() {
    let k = 3;
    let s = setup(k, true);
    let proof = prove(&s);
    for j in 0..k {
        for part in 0..2 {
            let mut bad = proof.clone();
            if part == 0 { bad.outputs[j].0[5] += F::from(1u64) } else { bad.outputs[j].1[1] += F::from(1u64) }
            assert!(verify(&s, &s.cs, &bad).is_err(), "j={} part={}", j, part);
        }
    }
    // Answers swapped between two queries.
    let mut bad = proof.clone();
    bad.outputs.swap(0, 2);
    assert!(verify(&s, &s.cs, &bad).is_err());
    // Queries presented in another order than they were proved.
    let mut cs = s.cs.clone();
    cs.swap(0, 1);
    assert!(verify(&s, &cs, &proof).is_err());
}

#[test]
fn batched_rejects_cheating_prover() {
    // The false answer is absorbed before gamma, so every challenge is consistent with it and the
    // sum-checks and the PCS proof are honest: only the batched output check can catch it.
    let k = 3;
    let s = setup(k, true);
    let (m_rq, m_rq_crt, fp, fprp, tr) = Prover::<D, F2>::preprocess(&s.m);
    for j in 0..k {
        for part in 0..2 {
            let mut outputs: Vec<_> = s.cs.iter().map(|c| extract_output::<D, F2>(m_rq.mat_rlwe_vec_mul(c))).collect();
            if part == 0 { outputs[j].0[D + 3] += F::from(1u64) } else { outputs[j].1[H - 1] += F::from(1u64) }
            let mut tr = tr.clone();
            let bad = Prover::<D, F2>::prove_batched_with_outputs(&m_rq, &m_rq_crt, &fp, &fprp, &mut tr, &s.cs, outputs, true);
            assert_eq!(verify(&s, &s.cs, &bad).err(), Some(2), "j={} part={}", j, part);
        }
    }
}
