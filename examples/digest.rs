// Timings of the digest well-formedness proof for a single database size.
//
// Usage: cargo run --release --example digest -- <log_d> <log_m> <log_n> <log_p> [reps]
// where the database has 2^log_m rows of 2^(log_n + log_d) entries in [0, 2^log_p).
use std::time::Instant;

use ark_ff::Field;
use matvecmul::{
    arith::{
        field::{Field64, Field64_2},
        linalg::Matrix,
    },
    protocol::{
        logup::{self, Numerators},
        pcs::whir::Whir,
        prover::Prover,
        sumcheck::multilinear::MultilinearPolynomial,
        transcript::Blake3Transcript,
        verifier::Verifier,
    },
    rand::get_rng,
};
use rayon::prelude::*;

type F = Field64;
type F2 = Field64_2;

fn run<const D: usize>(log_m: usize, log_n: usize, log_p: usize, reps: usize) {
    let height = 1usize << log_m;
    let width = D << log_n;
    let p = 1usize << log_p;
    let num_vars = (height * width).ilog2() as usize;

    println!(
        "config d={} log_m={} log_n={} log_p={} entries=2^{} threads={}",
        D,
        log_m,
        log_n,
        log_p,
        num_vars,
        rayon::current_num_threads()
    );

    // pseudorandom entries in [0, p)
    let data = (0..(height * width) as u64)
        .into_par_iter()
        .map(|x| {
            let mixed = (x ^ (x >> 31)).wrapping_mul(0x9E3779B97F4A7C15);
            F::from((mixed >> 20) % p as u64)
        })
        .collect::<Vec<_>>();
    let m = Matrix::from_vec(data, width);

    let start = Instant::now();
    let (_, _, _, _, digest, commitment, _) = Prover::<D, F2>::preprocess(&m, true);
    let commitment = commitment.unwrap();
    println!("preprocess_s={:.3}", start.elapsed().as_secs_f64());

    for rep in 0..reps {
        // Breakdown of the two dominant components of the proof, measured in isolation.
        let start = Instant::now();
        let whir = Whir::<F2>::new(num_vars, &mut get_rng());
        let a_commitment = whir.commit(&MultilinearPolynomial::new(m.data.clone(), num_vars));
        let commit_s = start.elapsed().as_secs_f64();
        drop(a_commitment);

        let start = Instant::now();
        let beta = F2::from(0xDEADBEEFu64).square() + F2::from(p as u64);
        let denominators = m
            .data
            .par_iter()
            .map(|a| beta - F2::from_base_prime_field(*a))
            .collect::<Vec<_>>();
        let (range_proof, _) = logup::prove(
            Numerators::Ones,
            denominators,
            &mut Blake3Transcript::<F2>::new(),
        );
        let range_db_s = start.elapsed().as_secs_f64();
        drop(range_proof);

        let start = Instant::now();
        let proof = Prover::<D, F2>::prove_digest(&m, &digest, &commitment, p);
        let prove_s = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let res = Verifier::<D, F2>::verify_digest(&digest, p, &proof);
        let verify_s = start.elapsed().as_secs_f64();
        assert_eq!(res, Ok(()));

        println!(
            "rep={} commit_db_s={:.3} range_db_s={:.3} prove_digest_s={:.3} verify_digest_s={:.4} proof_bytes={}",
            rep,
            commit_s,
            range_db_s,
            prove_s,
            verify_s,
            proof.size_in_bytes()
        );
    }
}

fn main() {
    let args = std::env::args()
        .skip(1)
        .map(|arg| arg.parse::<usize>().expect("arguments must be integers"))
        .collect::<Vec<_>>();
    assert!(
        args.len() == 4 || args.len() == 5,
        "usage: digest <log_d> <log_m> <log_n> <log_p> [reps]"
    );
    let reps = args.get(4).copied().unwrap_or(1);
    match args[0] {
        10 => run::<{ 1 << 10 }>(args[1], args[2], args[3], reps),
        11 => run::<{ 1 << 11 }>(args[1], args[2], args[3], reps),
        12 => run::<{ 1 << 12 }>(args[1], args[2], args[3], reps),
        log_d => panic!("unsupported log_d={}", log_d),
    }
}
