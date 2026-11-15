//! Timing of one round of the private dense retrieval protocol at the paper's parameter sets.
//!
//! Build with exactly one of `--features d10 | d11 | d12` (ring dimension 2^10 / 2^11 / 2^12 and the
//! matching noise, see `rlwe::SIGMA`), then run
//!
//!     paper_bench <t> <h> <reps> <log2_p> <entry_bound> [--onehot] [--k <n>] [--tamper-check]
//!
//! for a plaintext matrix of `h` rows and `t * D` columns with entries uniform in [0, entry_bound),
//! an encrypted vector with the same entry bound, plaintext modulus 2^log2_p, and `reps` repetitions.
//! Round 1 (SciFact): t = 1, h = 8192, log2_p = 13 (b=2) or 15 (b=3), entry_bound = 2^(b-1).
//! Round 2 (SciFact): t = m/D = 2 at D = 2^12, h = 512 (one chunk), log2_p = 24, entry_bound = 2^24; the
//! vector is one-hot (`--onehot`). Correctness of every decrypted result is asserted against the plaintext
//! product mod p, so a run also validates the noise level of the parameter set.
//! One JSON object per run is printed on stdout; progress goes to stderr. `upload_bytes` and
//! `response_bytes` are the online communication of the round: ciphertext bodies up, sample-extracted
//! bodies down; `proof_bytes` is the serialized proof.
//!
//! `--k <n>` (default 1) times k queries answered under one batched proof (paper appendix, "Batched
//! Top-k Retrieval"): k encrypted vectors (one-hot at distinct indices with `--onehot`), k products,
//! one proof of sum_j gamma^j c'_j = M sum_j gamma^j c_j, one verification and k decryptions. k = 1 runs
//! the original single-query code path (`Prover::prove` / `Verifier::verify`) unchanged.
//! `--tamper-check` (k > 1) additionally runs a cheating prover once per query after the timed reps.
use std::ops::Neg;
use std::time::Instant;

use ark_ff::PrimeField;
use matvecmul::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{Field64, Field64_2},
        linalg::Matrix,
    },
    protocol::{BatchedProof, batch::extract_output, prover::Prover, verifier::Verifier},
    rlwe::{K, LWE, RLWE, SIGMA, encrypt, lwe_decrypt},
};
use whir::crypto::fields::FieldWithSize;

pub const D: usize = if cfg!(feature = "d11") {
    1 << 11
} else if cfg!(feature = "d12") {
    1 << 12
} else {
    1 << 10
};
type F = Field64;
type F2 = Field64_2;

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: paper_bench <t> <h> <reps> <log2_p> <entry_bound> [--onehot] [--k <n>] [--tamper-check]");
        std::process::exit(2);
    }
    let t: usize = args[1].parse().unwrap();
    let h: usize = args[2].parse().unwrap();
    let reps: usize = args[3].parse().unwrap();
    let log2_p: u32 = args[4].parse().unwrap();
    let entry_bound: u64 = args[5].parse().unwrap();
    let onehot = args.iter().any(|a| a == "--onehot");
    let tamper_check = args.iter().any(|a| a == "--tamper-check");
    let k: usize = match args.iter().position(|a| a == "--k") {
        Some(i) => args.get(i + 1).expect("--k needs a value").parse().expect("--k needs an integer"),
        None => 1,
    };
    assert!(k >= 1, "k must be at least 1");
    let p: u64 = 1u64 << log2_p;
    let width = D * t;

    // The plaintext modulus is a const generic of encrypt/decrypt; dispatch on the values the paper uses.
    macro_rules! run {
        ($P:expr) => {
            if k == 1 {
                run_with::<{ $P }>(t, h, reps, entry_bound, onehot, width)
            } else {
                run_batched::<{ $P }>(t, h, reps, entry_bound, onehot, width, k, tamper_check)
            }
        };
    }
    match log2_p {
        13 => run!(1 << 13),
        15 => run!(1 << 15),
        17 => run!(1 << 17),
        19 => run!(1 << 19),
        21 => run!(1 << 21),
        23 => run!(1 << 23),
        24 => run!(1 << 24),
        25 => run!(1 << 25),
        _ => panic!("unsupported log2_p {} (p = {})", log2_p, p),
    }
}

fn run_with<const P: usize>(t: usize, h: usize, reps: usize, entry_bound: u64, onehot: bool, width: usize) {
    eprintln!(
        "paper_bench: D={} K={} sigma=2^{:.1} t={} h={} P=2^{} entry_bound={} onehot={} threads={}",
        D, K, SIGMA.log2(), t, h, (P as f64).log2(), entry_bound, onehot, rayon::current_num_threads()
    );
    assert!(entry_bound as usize <= P, "entries must lie in the plaintext space");

    // Matrix and vector data: a fixed pseudo-random pattern with entries in [0, entry_bound).
    let data = (1..=h * width)
        .map(|x| F::from(((x as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 20) % entry_bound))
        .collect::<Vec<_>>();
    let m = Matrix::from_vec(data, width);
    let v: Vec<u64> = if onehot {
        (0..width).map(|i| if i == width / 3 { 1 } else { 0 }).collect()
    } else {
        (1..=width).map(|x| ((x as u64).wrapping_mul(0xD1B54A32D192ED03) >> 20) % entry_bound).collect()
    };
    let expected = m
        .mat_vec_mul(&v.iter().map(|&x| F::from(x)).collect::<Vec<F>>())
        .iter()
        .map(|y| F::from(y.into_bigint().0[0] % P as u64))
        .collect::<Vec<F>>();

    // One-time server preprocessing (lift, CRT, commitment setup): amortised over queries, reported once.
    let t0 = Instant::now();
    let (m_rq, m_rq_crt, f_powers, fpr_powers, transcript) = Prover::<D, F2>::preprocess(&m);
    let preprocess_s = t0.elapsed().as_secs_f64();
    let (vm_rq, vf_powers, vfpr_powers, vtranscript) = Verifier::<D, F2>::preprocess(&m);

    let mut t_keygen_enc = vec![];
    let mut t_matvec = vec![];
    let mut t_prove = vec![];
    let mut t_verify = vec![];
    let mut t_decrypt = vec![];
    let mut proof_bytes = 0usize;
    for rep in 0..reps {
        // Client: key generation and encryption.
        let t0 = Instant::now();
        let sk = vec![CyclotomicRing::<D, F>::get_random_ter()];
        let c = v.chunks(D).map(|sub| encrypt::<D, P, F>(&sk, sub)).collect::<Vec<_>>();
        t_keygen_enc.push(t0.elapsed().as_secs_f64());

        // Server: the homomorphic product alone (what an honest-but-curious server would do).
        let t0 = Instant::now();
        let c_prime = m_rq.mat_rlwe_vec_mul(&c);
        t_matvec.push(t0.elapsed().as_secs_f64());
        std::hint::black_box(&c_prime);

        // Server: product plus proof.
        let mut tr = transcript.clone();
        let t0 = Instant::now();
        let proof = Prover::<D, F2>::prove(&m_rq, &m_rq_crt, &f_powers, &fpr_powers, &mut tr, c.clone(), true);
        t_prove.push(t0.elapsed().as_secs_f64());

        // Client: verify, then decrypt.
        let mut vtr = vtranscript.clone();
        let t0 = Instant::now();
        let ok = Verifier::<D, F2>::verify(&vm_rq, &vf_powers, &vfpr_powers, &mut vtr, c.clone(), &proof);
        t_verify.push(t0.elapsed().as_secs_f64());
        assert!(ok.is_ok(), "verification failed at rep {}", rep);

        let t0 = Instant::now();
        let res = proof
            .a_prime
            .chunks(D)
            .zip(proof.b_prime.iter())
            .map(|(a, b)| {
                let mut reordered_a = Vec::<F>::with_capacity(D);
                reordered_a.push(a[0]);
                a.iter().skip(1).rev().for_each(|a_i| reordered_a.push(a_i.neg()));
                lwe_decrypt::<D, P, F>(&sk[0].coeffs, &LWE { mask: reordered_a, body: *b })
            })
            .collect::<Vec<F>>();
        t_decrypt.push(t0.elapsed().as_secs_f64());
        assert_eq!(res, expected, "decryption mismatch at rep {}: noise level too high for this parameter set", rep);

        let field_elt_size = F2::field_size_in_bits() / 8;
        proof_bytes = proof.sc1_proof.size_in_bytes()
            + proof.sc2_proof.size_in_bytes()
            + proof.m_crt_mle_proof.as_ref().map_or(0, |w| w.proof.len())
            + field_elt_size
            + 64;
        eprintln!(
            "  rep {}: enc {:.3}s  matvec {:.3}s  prove {:.3}s  verify {:.3}s  decrypt {:.3}s",
            rep, t_keygen_enc[rep], t_matvec[rep], t_prove[rep], t_verify[rep], t_decrypt[rep]
        );
    }
    // Online communication of the round (proof counted separately in proof_bytes): the body components
    // of the t query ciphertexts up, the h sample-extracted bodies down.
    let upload_bytes = t * D * 8;
    let response_bytes = h * 8;
    println!(
        "{{\"k\":1,\"D\":{},\"K\":{},\"log2_sigma\":{:.1},\"t\":{},\"h\":{},\"log2_p\":{},\"entry_bound\":{},\"onehot\":{},\"threads\":{},\"reps\":{},\
\"preprocess_s\":{:.4},\"keygen_encrypt_s\":{:.5},\"matvec_s\":{:.5},\"prove_s\":{:.4},\"verify_s\":{:.5},\"decrypt_s\":{:.5},\
\"proof_bytes\":{},\"upload_bytes\":{},\"response_bytes\":{}}}",
        D, K, SIGMA.log2(), t, h, (P as f64).log2() as u32, entry_bound, onehot, rayon::current_num_threads(), reps,
        preprocess_s, median(&mut t_keygen_enc), median(&mut t_matvec), median(&mut t_prove),
        median(&mut t_verify), median(&mut t_decrypt), proof_bytes, upload_bytes, response_bytes
    );
}

/// Decrypts one sent answer (full output masks, sample-extracted bodies), as in `run_with`.
fn decrypt_answer<const P: usize>(sk: &CyclotomicRing<D, F>, a_prime: &[F], b_prime: &[F]) -> Vec<F> {
    a_prime
        .chunks(D)
        .zip(b_prime.iter())
        .map(|(a, b)| {
            let mut reordered_a = Vec::<F>::with_capacity(D);
            reordered_a.push(a[0]);
            a.iter().skip(1).rev().for_each(|a_i| reordered_a.push(a_i.neg()));
            lwe_decrypt::<D, P, F>(&sk.coeffs, &LWE { mask: reordered_a, body: *b })
        })
        .collect::<Vec<F>>()
}

/// k queries under one batched proof. Timed regions (medians over reps):
///   keygen_encrypt_s: key generation + k encryptions (client)
///   matvec_s:         the k homomorphic products alone (reference only)
///   prove_s:          everything the server does online: k products, transcript (statement absorption,
///                     gamma), combination, sum-checks, PCS commit + evaluation proof (`prove_batched`)
///   verify_s:         one batched verification (client)
///   decrypt_s:        k decryptions (client)
fn run_batched<const P: usize>(
    t: usize,
    h: usize,
    reps: usize,
    entry_bound: u64,
    onehot: bool,
    width: usize,
    k: usize,
    tamper_check: bool,
) {
    eprintln!(
        "paper_bench (batched): k={} D={} K={} sigma=2^{:.1} t={} h={} P=2^{} entry_bound={} onehot={} threads={}",
        k, D, K, SIGMA.log2(), t, h, (P as f64).log2(), entry_bound, onehot, rayon::current_num_threads()
    );
    assert!(entry_bound as usize <= P, "entries must lie in the plaintext space");
    assert!(k <= width, "need k distinct indices");

    // Same matrix as `run_with`.
    let data = (1..=h * width)
        .map(|x| F::from(((x as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 20) % entry_bound))
        .collect::<Vec<_>>();
    let m = Matrix::from_vec(data, width);
    // Query j: one-hot at (width/3 + j*(width/k)) mod width (j = 0 is the k = 1 index), all distinct;
    // or a pseudo-random vector with a per-query offset.
    let stride = width / k;
    let idx: Vec<usize> = (0..k).map(|j| (width / 3 + j * stride) % width).collect();
    {
        let mut s = idx.clone();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), k, "one-hot indices must be distinct");
    }
    let vs: Vec<Vec<u64>> = (0..k)
        .map(|j| {
            if onehot {
                (0..width).map(|i| if i == idx[j] { 1 } else { 0 }).collect()
            } else {
                (1..=width)
                    .map(|x| (((x + j * width) as u64).wrapping_mul(0xD1B54A32D192ED03) >> 20) % entry_bound)
                    .collect()
            }
        })
        .collect();
    let expected: Vec<Vec<F>> = vs
        .iter()
        .map(|v| {
            m.mat_vec_mul(&v.iter().map(|&x| F::from(x)).collect::<Vec<F>>())
                .iter()
                .map(|y| F::from(y.into_bigint().0[0] % P as u64))
                .collect::<Vec<F>>()
        })
        .collect();
    if onehot {
        eprintln!("  one-hot indices: {:?}", idx);
    }

    let t0 = Instant::now();
    let (m_rq, m_rq_crt, f_powers, fpr_powers, transcript) = Prover::<D, F2>::preprocess(&m);
    let preprocess_s = t0.elapsed().as_secs_f64();
    let (vm_rq, vf_powers, vfpr_powers, vtranscript) = Verifier::<D, F2>::preprocess(&m);

    let mut t_keygen_enc = vec![];
    let mut t_matvec = vec![];
    let mut t_prove = vec![];
    let mut t_verify = vec![];
    let mut t_decrypt = vec![];
    let mut proof_bytes = 0usize;
    let mut last: Option<(CyclotomicRing<D, F>, Vec<Vec<RLWE<CyclotomicRing<D, F>>>>, BatchedProof<D, F2>)> = None;
    for rep in 0..reps {
        // Client: key generation and k encryptions.
        let t0 = Instant::now();
        let sk = vec![CyclotomicRing::<D, F>::get_random_ter()];
        let cs: Vec<Vec<_>> = vs
            .iter()
            .map(|v| v.chunks(D).map(|sub| encrypt::<D, P, F>(&sk, sub)).collect::<Vec<_>>())
            .collect();
        t_keygen_enc.push(t0.elapsed().as_secs_f64());

        // Server: the k homomorphic products alone.
        let t0 = Instant::now();
        let c_primes: Vec<_> = cs.iter().map(|c| m_rq.mat_rlwe_vec_mul(c)).collect();
        t_matvec.push(t0.elapsed().as_secs_f64());
        std::hint::black_box(&c_primes);
        drop(c_primes);

        // Server: k products plus one batched proof.
        let mut tr = transcript.clone();
        let t0 = Instant::now();
        let proof = Prover::<D, F2>::prove_batched(&m_rq, &m_rq_crt, &f_powers, &fpr_powers, &mut tr, &cs, true);
        t_prove.push(t0.elapsed().as_secs_f64());

        // Client: one verification, then k decryptions.
        let mut vtr = vtranscript.clone();
        let t0 = Instant::now();
        let ok = Verifier::<D, F2>::verify_batched(&vm_rq, &vf_powers, &vfpr_powers, &mut vtr, &cs, &proof);
        t_verify.push(t0.elapsed().as_secs_f64());
        assert!(ok.is_ok(), "batched verification failed at rep {}: {:?}", rep, ok.err());

        let t0 = Instant::now();
        let res: Vec<Vec<F>> = proof
            .outputs
            .iter()
            .map(|(a_prime, b_prime)| decrypt_answer::<P>(&sk[0], a_prime, b_prime))
            .collect();
        t_decrypt.push(t0.elapsed().as_secs_f64());
        for j in 0..k {
            assert_eq!(res[j], expected[j], "decryption mismatch for query {} at rep {}", j, rep);
        }

        let field_elt_size = F2::field_size_in_bits() / 8;
        proof_bytes = proof.sc1_proof.size_in_bytes()
            + proof.sc2_proof.size_in_bytes()
            + proof.m_crt_mle_proof.as_ref().map_or(0, |w| w.proof.len())
            + field_elt_size
            + 64;
        eprintln!(
            "  rep {}: enc {:.3}s  matvec {:.3}s  prove {:.3}s  verify {:.3}s  decrypt {:.3}s",
            rep, t_keygen_enc[rep], t_matvec[rep], t_prove[rep], t_verify[rep], t_decrypt[rep]
        );
        last = Some((sk.into_iter().next().unwrap(), cs, proof));
    }

    // Negative checks (untimed), on the last rep's queries and proof.
    let (_sk, cs, proof) = last.expect("reps must be at least 1");
    let verify = |p: &BatchedProof<D, F2>| {
        let mut vtr = vtranscript.clone();
        Verifier::<D, F2>::verify_batched(&vm_rq, &vf_powers, &vfpr_powers, &mut vtr, &cs, p)
    };
    // (a) A proof whose j-th answer was altered after the fact (one mask and, separately, one body
    //     coefficient) must be rejected, for every j.
    for j in 0..k {
        for part in 0..2 {
            let mut bad = proof.clone();
            let pos = if part == 0 { (j * 7919) % bad.outputs[j].0.len() } else { j % bad.outputs[j].1.len() };
            let x = if part == 0 { &mut bad.outputs[j].0[pos] } else { &mut bad.outputs[j].1[pos] };
            *x += F::from(1u64);
            let r = verify(&bad);
            assert!(r.is_err(), "tampered answer {} ({}) was accepted", j, if part == 0 { "mask" } else { "body" });
            eprintln!("  negative check (a): answer {} {} coefficient +1 -> rejected (code {})", j,
                if part == 0 { "mask" } else { "body" }, r.unwrap_err());
        }
    }
    // (b) A cheating prover that claims a wrong j-th answer, absorbs it into the transcript (so gamma and
    //     all later challenges are consistent with the false claim) and runs honest sum-checks and an
    //     honest PCS proof must be rejected at the batched output check, for every j.
    if tamper_check {
        for j in 0..k {
            let mut outputs: Vec<_> = cs.iter().map(|c| extract_output::<D, F2>(m_rq.mat_rlwe_vec_mul(c))).collect();
            outputs[j].1[0] += F::from(1u64);
            let mut tr = transcript.clone();
            let bad = Prover::<D, F2>::prove_batched_with_outputs(
                &m_rq, &m_rq_crt, &f_powers, &fpr_powers, &mut tr, &cs, outputs, true,
            );
            let r = verify(&bad);
            assert!(r.is_err(), "cheating prover on answer {} was accepted", j);
            eprintln!("  negative check (b): cheating prover, false answer {} -> rejected (code {})", j, r.unwrap_err());
        }
    }

    // Online communication, as in `run_with`, for k queries and k answers.
    let upload_bytes = k * t * D * 8;
    let response_bytes = k * h * 8;
    println!(
        "{{\"k\":{},\"D\":{},\"K\":{},\"log2_sigma\":{:.1},\"t\":{},\"h\":{},\"log2_p\":{},\"entry_bound\":{},\"onehot\":{},\"threads\":{},\"reps\":{},\
\"preprocess_s\":{:.4},\"keygen_encrypt_s\":{:.5},\"matvec_s\":{:.5},\"prove_s\":{:.4},\"verify_s\":{:.5},\"decrypt_s\":{:.5},\
\"proof_bytes\":{},\"upload_bytes\":{},\"response_bytes\":{}}}",
        k, D, K, SIGMA.log2(), t, h, (P as f64).log2() as u32, entry_bound, onehot, rayon::current_num_threads(), reps,
        preprocess_s, median(&mut t_keygen_enc), median(&mut t_matvec), median(&mut t_prove),
        median(&mut t_verify), median(&mut t_decrypt), proof_bytes, upload_bytes, response_bytes
    );
}
