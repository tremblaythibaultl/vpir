// End-to-end run of the vPIR protocol in the preprocessing setting, with the parameters of
// the comparison with prior work: d = 2048, p = 2^24, sigma = 6.4.
//
// Usage: cargo run --release --example comparison -- <log_m> <log_n> [reps]
//
// The database has 2^log_m rows of 2^(log_n + 11) entries of 24 bits, and a record is a
// column. `13 7` is the 6 GiB database of the comparison table; it needs 384 GiB of
// memory. `6 7` is a 48 MiB database with the same record count, for a quick check.
//
// The phases are those of the preprocessing setting:
// - offline, once per database: the server commits to the database, proves that the
//   digest is well formed, and computes the hint a' = M a for public masks a, with a proof;
// - once per client: the client verifies the digest and the hint, and stores them;
// - online: the client sends the bodies of its query, encrypted under the public masks
//   with a fresh key; the server answers with b' = M b and a proof; the client verifies
//   the proof and decrypts (a', b').
//
// The hint proof and the answer proof are both produced by `Prover::prove`, on the
// ciphertext vectors (a, 0) and (0, b) respectively.
//
// The server uses the global rayon pool (set RAYON_NUM_THREADS). The client is restricted
// to a single thread.
use std::time::Instant;

use ark_ff::PrimeField;
use ark_std::rand::Rng;
use matvecmul::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{Field64, Field64_2},
        linalg::Matrix,
        ring::Ring,
    },
    protocol::{Proof, prover::Prover, verifier::Verifier},
    rand::get_rng,
    rlwe::{RLWE, SIGMA_COMPARISON, decrypt_answer, encrypt_with_mask},
};
use rayon::prelude::*;
use whir::crypto::fields::FieldWithSize;

const D: usize = 1 << 11;
const P: usize = 1 << 24;
const SIGMA: f64 = SIGMA_COMPARISON;
type F = Field64;
type F2 = Field64_2;

/// Timings of one run of the protocol, in seconds.
#[derive(Default)]
struct Timings {
    commit: f64,
    digest_proof: f64,
    hint_proof: f64,
    verify_digest: f64,
    verify_hint: f64,
    query: f64,
    answer: f64,
    verify_answer: f64,
    decrypt: f64,
}

/// Communication and storage of one run of the protocol, in bytes.
struct Sizes {
    client_storage: usize,
    offline_download: usize,
    online_upload: usize,
    online_download: usize,
}

/// Size of a proof without the answer it attests to, which is counted separately.
fn proof_size(proof: &Proof<D, F2>) -> usize {
    proof.sc1_proof.size_in_bytes()
        + proof.sc2_proof.size_in_bytes()
        + proof
            .m_crt_mle_proof
            .as_ref()
            .map_or(0, |whir_proof| whir_proof.proof.len())
        + F2::field_size_in_bits() / 8 // one element for the claim
}

fn run(m: &Matrix<F>, client: &rayon::ThreadPool) -> (Timings, Sizes) {
    let mut t = Timings::default();
    let height = m.height();
    let width = m.width();
    let n = width / D;
    let base_elt_size = (F::MODULUS_BIT_SIZE as usize).div_ceil(8);

    // ---- offline phase, server, once per database ----

    // NTT representation of the database and commitment to it
    let start = Instant::now();
    let (m_rq, m_rq_crt, f_powers, fpr_powers, digest, commitment, transcript) =
        Prover::<D, F2>::preprocess(m, true);
    t.commit = start.elapsed().as_secs_f64();
    let commitment = commitment.unwrap();

    // digest well-formedness proof
    let start = Instant::now();
    let digest_proof = Prover::<D, F2>::prove_digest(m, &m_rq_crt, &digest, &commitment, P);
    t.digest_proof = start.elapsed().as_secs_f64();

    // public masks: in a deployment they are expanded from a public seed
    let masks = (0..n)
        .map(|_| CyclotomicRing::<D, F>::get_random())
        .collect::<Vec<_>>();
    let masks_only = masks
        .iter()
        .map(|a| RLWE::new(vec![a.clone()], CyclotomicRing::zero()))
        .collect::<Vec<_>>();

    // hint a' = M a and proof of its correctness
    let start = Instant::now();
    let hint_proof = Prover::<D, F2>::prove(
        &m_rq,
        &m_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript.clone(),
        masks_only.clone(),
        Some(&commitment),
    );
    t.hint_proof = start.elapsed().as_secs_f64();

    // ---- once per client, single thread ----

    let start = Instant::now();
    client
        .install(|| Verifier::<D, F2>::verify_digest(&digest, P, &digest_proof))
        .expect("the digest well-formedness proof is rejected");
    t.verify_digest = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let (v_f_powers, v_fpr_powers, v_transcript) = client.install(|| {
        let state = Verifier::<D, F2>::preprocess(&digest);
        Verifier::<D, F2>::verify(
            &digest,
            &state.0,
            &state.1,
            &mut state.2.clone(),
            masks_only,
            &hint_proof,
        )
        .expect("the hint proof is rejected");
        state
    });
    t.verify_hint = start.elapsed().as_secs_f64();

    let hint_proof_size = proof_size(&hint_proof);
    // the client keeps the hint and the digest
    let hint = hint_proof.a_prime;

    // ---- online phase ----

    let index = get_rng().gen_range(0..width);

    // client: fresh key, and bodies of the encryption of the selection vector
    let start = Instant::now();
    let (sk, bodies) = client.install(|| {
        let sk = vec![CyclotomicRing::<D, F>::get_random_bin()];
        let mut selection = vec![0u64; width];
        selection[index] = 1;
        let bodies = selection
            .chunks(D)
            .zip(masks.iter())
            .map(|(msg, mask)| {
                encrypt_with_mask::<D, P, F>(&sk, std::slice::from_ref(mask), msg, SIGMA)
            })
            .collect::<Vec<_>>();
        (sk, bodies)
    });
    t.query = start.elapsed().as_secs_f64();

    let bodies_only = bodies
        .into_iter()
        .map(|b| RLWE::new(vec![CyclotomicRing::zero()], b))
        .collect::<Vec<_>>();

    // server: answer b' = M b and proof of its correctness
    let start = Instant::now();
    let answer_proof = Prover::<D, F2>::prove(
        &m_rq,
        &m_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript.clone(),
        bodies_only.clone(),
        Some(&commitment),
    );
    t.answer = start.elapsed().as_secs_f64();

    // client: verification
    let start = Instant::now();
    client
        .install(|| {
            Verifier::<D, F2>::verify(
                &digest,
                &v_f_powers,
                &v_fpr_powers,
                &mut v_transcript.clone(),
                bodies_only,
                &answer_proof,
            )
        })
        .expect("the answer proof is rejected");
    t.verify_answer = start.elapsed().as_secs_f64();

    // client: decryption of the record
    let start = Instant::now();
    let record = client.install(|| {
        hint.chunks(D)
            .zip(answer_proof.b_prime.iter())
            .map(|(a_prime, b_prime)| decrypt_answer::<D, P, F>(&sk[0], a_prime, *b_prime))
            .collect::<Vec<F>>()
    });
    t.decrypt = start.elapsed().as_secs_f64();

    let expected = (0..height)
        .map(|row| m.data[row * width + index])
        .collect::<Vec<F>>();
    assert!(record == expected, "the decrypted record is incorrect");

    let digest_size = digest.m_crt_mle_commitment.len() + 2 * std::mem::size_of::<u64>();
    let client_storage = hint.len() * base_elt_size + digest_size;
    let sizes = Sizes {
        client_storage,
        offline_download: client_storage + digest_proof.size_in_bytes() + hint_proof_size,
        online_upload: width * base_elt_size,
        online_download: height * base_elt_size + proof_size(&answer_proof),
    };

    (t, sizes)
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut values = values.collect::<Vec<_>>();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

fn main() {
    let args = std::env::args()
        .skip(1)
        .map(|arg| arg.parse::<usize>().ok())
        .collect::<Option<Vec<_>>>()
        .filter(|args| args.len() == 2 || args.len() == 3)
        .unwrap_or_else(|| {
            eprintln!("usage: comparison <log_m> <log_n> [reps]");
            eprintln!("  13 7   6 GiB database of the comparison table (about 400 GB of memory)");
            eprintln!("  6 7    48 MiB database with the same number of records");
            std::process::exit(2);
        });
    let (log_m, log_n) = (args[0], args[1]);
    let reps = args.get(2).copied().unwrap_or(1).max(1);

    let height = 1usize << log_m;
    let width = D << log_n;
    let log_p = P.ilog2() as usize;

    println!(
        "config d={} log_p={} sigma={} log_m={} log_n={} entries=2^{} size_gib={:.3} records={} record_bytes={} server_threads={} client_threads=1",
        D,
        log_p,
        SIGMA,
        log_m,
        log_n,
        (height * width).ilog2(),
        (height * width * log_p) as f64 / 8.0 / (1u64 << 30) as f64,
        width,
        height * log_p / 8,
        rayon::current_num_threads()
    );

    // pseudorandom entries in [0, p)
    let data = (0..(height * width) as u64)
        .into_par_iter()
        .map(|x| {
            let mixed = (x ^ (x >> 31)).wrapping_mul(0x9E3779B97F4A7C15);
            F::from((mixed >> 20) % P as u64)
        })
        .collect::<Vec<_>>();
    let m = Matrix::from_vec(data, width);

    let client = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    let mut runs = Vec::with_capacity(reps);
    for rep in 0..reps {
        let (t, sizes) = run(&m, &client);
        println!(
            "rep={} commit_s={:.3} digest_proof_s={:.3} hint_proof_s={:.3} verify_digest_s={:.4} verify_hint_s={:.4} query_s={:.4} answer_s={:.3} verify_answer_s={:.4} decrypt_s={:.4} offline_download_bytes={} online_download_bytes={} record_correct=true",
            rep,
            t.commit,
            t.digest_proof,
            t.hint_proof,
            t.verify_digest,
            t.verify_hint,
            t.query,
            t.answer,
            t.verify_answer,
            t.decrypt,
            sizes.offline_download,
            sizes.online_download
        );
        runs.push((t, sizes));
    }

    let med = |f: fn(&Timings) -> f64| median(runs.iter().map(|(t, _)| f(t)));
    // Proof sizes depend on the positions the verifier opens, so they vary slightly between queries.
    let med_size = |f: fn(&Sizes) -> usize| median(runs.iter().map(|(_, s)| f(s) as f64));
    let sizes = &runs[0].1;
    let mib = |bytes: f64| bytes / (1u64 << 20) as f64;
    let kib = |bytes: f64| bytes / (1u64 << 10) as f64;

    let commit = med(|t| t.commit);
    let digest_proof = med(|t| t.digest_proof);
    let hint_proof = med(|t| t.hint_proof);
    let verify_digest = med(|t| t.verify_digest);
    let verify_hint = med(|t| t.verify_hint);
    let query = med(|t| t.query);
    let verify_answer = med(|t| t.verify_answer);
    let decrypt = med(|t| t.decrypt);

    println!();
    println!("summary (medians over {} repetition(s))", reps);
    println!(
        "  client storage                        {:.2} MiB",
        mib(sizes.client_storage as f64)
    );
    println!(
        "  client download                       {:.2} MiB",
        mib(med_size(|s| s.offline_download))
    );
    println!("  client upload                         none");
    println!("  per-client offline computation        none");
    println!(
        "  one-time client digest verification   {:.3} s  (digest proof {:.4} + hint proof {:.3})",
        verify_digest + verify_hint,
        verify_digest,
        verify_hint
    );
    println!(
        "  database-level server preprocessing   {:.1} s  (commitment {:.1} + digest proof {:.1} + hint proof {:.1})",
        commit + digest_proof + hint_proof,
        commit,
        digest_proof,
        hint_proof
    );
    println!(
        "  online communication                  {:.2} MiB up / {:.1} KiB down",
        mib(sizes.online_upload as f64),
        kib(med_size(|s| s.online_download))
    );
    println!(
        "  online server time                    {:.1} s",
        med(|t| t.answer)
    );
    println!(
        "  online client time                    {:.3} s  (query {:.4} + verification {:.3} + decryption {:.4})",
        query + verify_answer + decrypt,
        query,
        verify_answer,
        decrypt
    );
}
