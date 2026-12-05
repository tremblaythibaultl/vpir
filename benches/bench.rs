use std::ops::Neg;

use ark_ff::{Field, UniformRand};
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use matvecmul::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{self, Field64, Field64_2},
        linalg::Matrix,
        ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
    },
    protocol::{
        pcs::whir::Whir,
        prover::Prover,
        sumcheck::{self, multilinear::MultilinearPolynomial},
        utils::{get_omega, tensor},
        verifier::Verifier,
    },
    rand::get_rng,
    rlwe::{LWE, RLWE, SIGMA_STANDALONE, encrypt, lwe_decrypt},
};
use rayon::{
    iter::{IntoParallelRefIterator, ParallelIterator},
    slice::ParallelSlice,
};
use whir::crypto::fields::FieldWithSize;

pub const D: usize = 1 << 10;
pub const P: usize = 1 << 4;
pub const N: &[usize] = &[
    (1 << 1),
    (1 << 2),
    (1 << 3),
    (1 << 4),
    (1 << 5),
    (1 << 6),
    (1 << 7),
    (1 << 8),
    (1 << 9),
    (1 << 10),
];
pub const M: &[usize] = &[
    (1 << 1),
    (1 << 2),
    (1 << 3),
    (1 << 4),
    (1 << 5),
    (1 << 6),
    (1 << 7),
    (1 << 8),
    (1 << 9),
    (1 << 10),
];
pub type F = Field64;
pub type F2 = Field64_2;

fn setup_benchmark_data(
    t: usize,
    height: usize,
) -> (
    Matrix<F>,
    Vec<F>,
    Vec<u64>,
    Vec<CyclotomicRing<D, F>>,
    Vec<RLWE<CyclotomicRing<D, F>>>,
) {
    // Generate matrix data
    let integer_width = D * t;
    let integer_height = height;

    let data = (1..=integer_height * integer_width)
        .map(|x| F::from((x % P) as u64))
        .collect::<Vec<_>>();
    let m = Matrix::from_vec(data, integer_width);

    // Generate vector data
    let v = (1..=integer_width)
        .map(|x| (x % P) as u64)
        .collect::<Vec<_>>();

    // Compute plaintext matrix-vector multiplication for verification
    let m_v = m.mat_vec_mul(&v.iter().map(|&x| F::from(x)).collect::<Vec<F>>());

    // Generate a secret key
    let sk = vec![CyclotomicRing::get_random_bin()];

    let x = v
        .chunks(D)
        .map(|subvec| encrypt::<D, P, F>(&sk, &subvec, SIGMA_STANDALONE))
        .collect::<Vec<_>>();

    (m, m_v, v, sk, x)
}

fn bench_whir_prover(c: &mut Criterion) {
    let mut rng = get_rng();

    let mut group = c.benchmark_group("whir_prover");
    for &t in N.iter() {
        for &h in M.iter() {
            // Number of variables for M~ is log2(D * t * height). We assume D*height is a power of two or
            // the workload is padded to the next power of two for the dummy MLE.
            let m_mle_num_vars = (D * t * h).next_power_of_two().ilog2() as usize;
            let m_mle_evals = (0..1 << m_mle_num_vars)
                .map(|i| F::from(i as u64))
                .collect::<Vec<_>>();
            let m_mle = MultilinearPolynomial::new(m_mle_evals, m_mle_num_vars);
            let m_eval_point = (0..m_mle_num_vars)
                .map(|_| F2::rand(&mut rng))
                .collect::<Vec<F2>>();
            let m_whir = Whir::<F2>::new(m_mle_num_vars, &mut rng);

            let r_mle_num_vars = (D * h).next_power_of_two().ilog2() as usize;
            let r_mle_evals = (0..1 << r_mle_num_vars)
                .map(|i| F::from(i as u64))
                .collect::<Vec<_>>();
            let r_mle = MultilinearPolynomial::new(r_mle_evals, r_mle_num_vars);
            let r_eval_point = (0..r_mle_num_vars)
                .map(|_| F2::rand(&mut rng))
                .collect::<Vec<F2>>();
            let r_whir = Whir::<F2>::new(r_mle_num_vars, &mut rng);

            let id = BenchmarkId::new("whir_prover", format!("T{}_H{}", t, h));
            group.bench_with_input(id, &(t, h), move |b, _inp| {
                b.iter(|| {
                    m_whir.commit_and_prove(&m_mle, &m_eval_point);
                    r_whir.commit_and_prove(&r_mle, &r_eval_point);
                });
            });
        }
    }
    group.finish();
}

fn bench_plaintext_matvec(c: &mut Criterion) {
    let mut group = c.benchmark_group("plaintext_matvec");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("plaintext_matvec", format!("T{}_H{}", t, h));
            group.bench_with_input(id, &(t, h), |b, &(t, h)| {
                b.iter_batched(
                    || {
                        // Generate matrix data
                        let integer_width = D * t;
                        let integer_height = h;

                        let m_data = (1..=integer_height * integer_width)
                            .map(|x| x % P)
                            .collect::<Vec<_>>();

                        // Generate vector data
                        let v = (1..=integer_width).map(|x| x % P).collect::<Vec<_>>();
                        (m_data, v, integer_width)
                    },
                    |(m, v, w)| {
                        m.chunks(w)
                            .map(|row| {
                                row.iter()
                                    .zip(v.iter())
                                    .fold(0, |acc, (elem, rhs_elem)| acc + *elem * *rhs_elem)
                            })
                            .collect::<Vec<_>>()
                            .iter()
                            .map(|x| x % P)
                            .collect::<Vec<_>>()
                    },
                    BatchSize::SmallInput,
                )
            });
        }
    }
    group.finish();
}

fn bench_vector_encryption(c: &mut Criterion) {
    let mut group = c.benchmark_group("vector_encryption");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("vector_encryption", format!("T{}_H{}", t, h));
            group.bench_with_input(id, &(t, h), |b, &(t, h)| {
                b.iter_batched(
                    || {
                        let (_, _, v, sk, _) = setup_benchmark_data(t, h);
                        (v, sk)
                    },
                    |(v, sk)| {
                        v.chunks(D)
                            .map(|subvec| encrypt::<D, P, F>(&sk, &subvec, SIGMA_STANDALONE))
                            .collect::<Vec<_>>()
                    },
                    BatchSize::SmallInput,
                )
            });
        }
    }
    group.finish();
}

// Offline phase of the server: NTT of the database and commitment to it (digest computation).
// This is run once per database, independently of the number of queries.
fn bench_offline_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("offline_computation");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("offline_computation", format!("T{}_H{}", t, h));

            let (m, _, _, _, _) = setup_benchmark_data(t, h);

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter(|| Prover::<D, F2>::preprocess(&m, true));
            });
        }
    }
    group.finish();
}

// Digest well-formedness proof: range check of the entries of the database encoded by the
// digest, and evaluation proof for the commitment of the digest.
// Like the rest of the offline phase, this is run once per database.
fn bench_digest_proof(c: &mut Criterion) {
    let mut group = c.benchmark_group("digest_proof");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("digest_proof", format!("T{}_H{}", t, h));

            let (m, _, _, _, _) = setup_benchmark_data(t, h);
            let (_, m_rq_crt, _, _, digest, commitment, _) = Prover::<D, F2>::preprocess(&m, true);
            let commitment = commitment.unwrap();

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter(|| Prover::<D, F2>::prove_digest(&m, &m_rq_crt, &digest, &commitment, P));
            });
        }
    }
    group.finish();
}

// One-time verification of the digest by a client, before it issues any query.
fn bench_digest_verification(c: &mut Criterion) {
    // the client is restricted to a single thread, whatever the number of threads of the server
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    let mut group = c.benchmark_group("digest_verification");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("digest_verification", format!("T{}_H{}", t, h));

            let (m, _, _, _, _) = setup_benchmark_data(t, h);
            let (_, m_rq_crt, _, _, digest, commitment, _) = Prover::<D, F2>::preprocess(&m, true);
            let proof = Prover::<D, F2>::prove_digest(
                &m,
                &m_rq_crt,
                &digest,
                commitment.as_ref().unwrap(),
                P,
            );
            println!(
                "digest proof size for T{}_H{}: {} bytes",
                t,
                h,
                proof.size_in_bytes()
            );
            // the database and the commitments are not needed by the client
            drop((m, m_rq_crt, commitment));

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter(|| {
                    pool.install(|| {
                        Verifier::<D, F2>::verify_digest(&digest, P, &proof).unwrap();
                    })
                });
            });
        }
    }
    group.finish();
}

fn bench_prover_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("prover_computation");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("prover_computation", format!("T{}_H{}", t, h));

            // Preprocess once per parameter combination, then measure prove.
            let (m, _, _, _, c) = setup_benchmark_data(t, h);

            // The database is committed to once, in the offline phase.
            let (m_rq, m_rq_crt, f_powers, fpr_powers, _digest, m_crt_mle_commitment, transcript) =
                Prover::<D, F2>::preprocess(&m, true);

            group.bench_with_input(id, &(t, h), move |b, _| {
                b.iter_batched(
                    || (c.clone(), transcript.clone()),
                    |(c_clone, mut transcript_clone)| {
                        Prover::<D, F2>::prove(
                            &m_rq,
                            &m_rq_crt,
                            &f_powers,
                            &fpr_powers,
                            &mut transcript_clone,
                            c_clone,
                            m_crt_mle_commitment.as_ref(),
                        )
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

fn bench_prover_computation_without_pcs(c: &mut Criterion) {
    let mut group = c.benchmark_group("no_pcs");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("no_pcs", format!("T{}_H{}", t, h));

            // Preprocess once per parameter combination, then measure prove.
            let (m, _, _, _, c) = setup_benchmark_data(t, h);

            let (m_rq, m_rq_crt, f_powers, fpr_powers, _digest, _, transcript) =
                Prover::<D, F2>::preprocess(&m, false);

            group.bench_with_input(id, &(t, h), move |b, _| {
                b.iter_batched(
                    || (c.clone(), transcript.clone()),
                    |(c_clone, mut transcript_clone)| {
                        Prover::<D, F2>::prove(
                            &m_rq,
                            &m_rq_crt,
                            &f_powers,
                            &fpr_powers,
                            &mut transcript_clone,
                            c_clone,
                            None,
                        )
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

fn bench_result_decryption(c: &mut Criterion) {
    let mut group = c.benchmark_group("result_decryption");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("result_decryption", format!("T{}_H{}", t, h));

            let (m, _, _v, sk, c) = setup_benchmark_data(t, h);

            let (m_rq, m_rq_crt, f_powers, fpr_powers, digest, m_crt_mle_commitment, mut transcript) =
                Prover::<D, F2>::preprocess(&m, true);

            let proof = Prover::<D, F2>::prove(
                &m_rq,
                &m_rq_crt,
                &f_powers,
                &fpr_powers,
                &mut transcript,
                c,
                m_crt_mle_commitment.as_ref(),
            );

            let field_elt_size = F2::field_size_in_bits() / 8;
            let sumcheck_1_size = proof.sc1_proof.size_in_bytes();
            let sumcheck_2_size = proof.sc2_proof.size_in_bytes();
            let m_crt_mle_proof_size = proof
                .m_crt_mle_proof
                .as_ref()
                .map_or(0, |whir_proof| whir_proof.proof.len());
            // The commitment is not part of the proof: it is sent once, in the digest.
            let proof_size = sumcheck_1_size + sumcheck_2_size + m_crt_mle_proof_size
                + field_elt_size; // Add one elt for the claim
            let digest_size = digest.m_crt_mle_commitment.len();

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter(|| {
                    proof
                        .a_prime
                        .chunks(D)
                        .zip(proof.b_prime.iter())
                        .map(|(a, b)| {
                            let mut reordered_a = Vec::<F>::with_capacity(D);
                            reordered_a.push(a[0]);
                            a.iter()
                                .skip(1)
                                .rev()
                                .for_each(|a_i| reordered_a.push(a_i.neg()));

                            let lwe = LWE {
                                mask: reordered_a,
                                body: *b,
                            };
                            lwe_decrypt::<D, P, F>(&sk[0].coeffs, &lwe)
                        })
                        .collect::<Vec<F>>()
                })
            });
            println!("Proof size (in bytes): {}", proof_size);
            println!("Digest size (in bytes): {}", digest_size);
        }
    }
    group.finish();
}

fn bench_verifier_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("verifier_computation");
    for &t in N.iter() {
        for &h in M.iter() {
            let id = BenchmarkId::new("verifier_computation", format!("T{}_H{}", t, h));

            let (m, _, _, _sk, c) = setup_benchmark_data(t, h);

            let (
                m_rq,
                m_rq_crt,
                f_powers_p,
                fpr_powers_p,
                digest,
                m_crt_mle_commitment,
                mut prover_transcript,
            ) = Prover::<D, F2>::preprocess(&m, true);

            let proof = Prover::<D, F2>::prove(
                &m_rq,
                &m_rq_crt,
                &f_powers_p,
                &fpr_powers_p,
                &mut prover_transcript,
                c.clone(),
                m_crt_mle_commitment.as_ref(),
            );

            // let field_elt_size = F2::field_size_in_bits() / 8;
            // let sumcheck_1_size = proof.sc1_proof.size_in_bytes();
            // let sumcheck_2_size = proof.sc2_proof.size_in_bytes();

            // let proof_size = sumcheck_1_size + sumcheck_2_size;
            // TODO: add whir proof size once implemented

            // The verifier only holds the digest of the database.
            let (f_powers, fpr_powers, verifier_transcript) =
                Verifier::<D, F2>::preprocess(&digest);

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter_batched(
                    || (c.clone(), verifier_transcript.clone()),
                    |(c_clone, mut verifier_transcript_clone)| {
                        Verifier::<D, F2>::verify(
                            &digest,
                            &f_powers,
                            &fpr_powers,
                            &mut verifier_transcript_clone,
                            c_clone,
                            &proof,
                        )
                        .unwrap()
                    },
                    BatchSize::LargeInput,
                )
            });
            // println!("Proof size (in bytes): {}", proof_size);
        }
    }
    group.finish();
}

fn bench_linear_ntt_vs_regular_tensor_fpr(c: &mut Criterion) {
    let mut group = c.benchmark_group("linear_ntt_vs_regular_tensor_fpr");

    // Test challenge vector - 10 elements for log_d = 10 (d=1024)
    let rho = vec![
        F::from(3u64),
        F::from(4u64),
        F::from(5u64),
        F::from(6u64),
        F::from(7u64),
        F::from(8u64),
        F::from(9u64),
        F::from(11u64),
        F::from(12u64),
        F::from(14u64),
    ];

    let log_d = rho.len();
    let d = 1 << log_d;

    // These are the primitive 2d-th roots of unity that match the ones used by tfhe-ntt
    // For p = 2^64 - 2^32 + 1 (Goldilocks prime)
    let omega = match log_d {
        4 => F::from(64_u64),                    // d=16
        5 => F::from(8_u64),                     // d=32
        6 => F::from(2198989700608_u64),         // d=64
        10 => F::from(8816101479115663336_u64),  // d=1024
        11 => F::from(10974926054405199669_u64), // d=2048
        12 => F::from(1206500561358145487_u64),  // d=4096
        _ => panic!("Unsupported dimension log_d={}", log_d),
    };

    // precompute the twists for linear_tensor_fpr
    let mut powers_of_omega = Vec::<Vec<F>>::with_capacity(log_d);
    for i in 0..log_d {
        let layer_root = omega.pow([d / (1 << (i + 1))]);
        let mut layer_powers = vec![F::from(0u64); 1 << i];
        for j in (0..(1 << i)).rev() {
            layer_powers[j as usize] = layer_root.inverse().unwrap().pow([2 * j + 1]);
        }
        powers_of_omega.push(layer_powers);
    }

    // Benchmark linear_tensor_fpr
    group.bench_function("linear_tensor_fpr", |b| {
        b.iter(|| TfheBasedNtt::linear_tensor_fpr(&rho, &powers_of_omega))
    });

    // Benchmark regular NTT on tensor-structured vector (scaled)
    group.bench_function("regular_ntt_scaled_tensor", |b| {
        b.iter(|| {
            let tensor_rho = tensor(&rho);
            let inv = F::from(d).inverse().unwrap();
            let scaled_tensor_rho = tensor_rho.iter().map(|&x| x * inv).collect::<Vec<F>>();

            let mut result = TfheBasedNtt::fwd_over_field(&scaled_tensor_rho);
            result.reverse();
            result
        })
    });

    group.finish();
}

fn bench_linear_ntt_vs_regular_f_tensor(c: &mut Criterion) {
    let mut group = c.benchmark_group("linear_ntt_vs_regular_f_tensor");

    // Test challenge vector - 10 elements for log_d = 10 (d=1024)
    let rho = vec![
        F::from(3u64),
        F::from(4u64),
        F::from(5u64),
        F::from(6u64),
        F::from(7u64),
        F::from(8u64),
        F::from(9u64),
        F::from(11u64),
        F::from(12u64),
        F::from(14u64),
    ];

    let log_d = rho.len();
    let d = 1 << log_d;

    let omega = get_omega(log_d);

    let mut powers_of_omega = Vec::<Vec<F>>::with_capacity(log_d);
    for i in 0..log_d {
        let layer_root = omega.pow([d / (1 << (i + 1))]);
        let mut layer_powers = vec![F::from(0u64); 1 << i];
        for j in (0..(1 << i)).rev() {
            layer_powers[j as usize] = layer_root.pow([2 * j + 1]);
        }
        powers_of_omega.push(layer_powers);
    }

    let tensor_rho = tensor(&rho);

    // Benchmark linear_f_tensor
    group.bench_function("linear_f_tensor", |b| {
        b.iter(|| TfheBasedNtt::linear_f_tensor(&rho, &powers_of_omega));
    });

    // Benchmark regular NTT on tensor-structured vector
    group.bench_function("regular_ntt_tensor", |b| {
        b.iter(|| TfheBasedNtt::fwd_over_field(&tensor_rho))
    });

    group.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_plaintext_matvec,
        bench_vector_encryption,
        bench_offline_computation,
        bench_digest_proof,
        bench_digest_verification,
        bench_prover_computation,
        bench_prover_computation_without_pcs,
        bench_result_decryption,
        bench_verifier_computation,
        // bench_linear_ntt_vs_regular_tensor_fpr,
        // bench_linear_ntt_vs_regular_f_tensor,
);

criterion_main!(benches);
