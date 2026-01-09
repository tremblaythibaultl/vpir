use ark_ff::UniformRand;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use rayon::{
    iter::{IntoParallelRefIterator, ParallelIterator},
    slice::ParallelSlice,
};
use veri_mat_mul::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{Field64, Field64_2},
        linalg::Matrix,
    },
    protocol::{
        pcs::whir::Whir, prover::Prover, sumcheck::multilinear::MultilinearPolynomial,
        verifier::Verifier,
    },
    rand::get_rng,
    rlwe::{RLWE, decrypt, encrypt},
};
use whir::crypto::fields::FieldWithSize;

pub const D: usize = 1 << 10;
pub const P: usize = 1 << 4;
pub const TS: &[usize] = &[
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
pub const HEIGHTS: &[usize] = &[
    (1 << 1),
    (1 << 2),
    (1 << 3),
    (1 << 4),
    (1 << 5),
    (1 << 6),
    (1 << 7),
    (1 << 8),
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
        .map(|subvec| encrypt::<D, P, F>(&sk, &subvec))
        .collect::<Vec<_>>();

    (m, m_v, v, sk, x)
}

fn bench_whir_prover(c: &mut Criterion) {
    let mut rng = get_rng();

    let mut group = c.benchmark_group("whir_prover");
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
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
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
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
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
            let id = BenchmarkId::new("vector_encryption", format!("T{}_H{}", t, h));
            group.bench_with_input(id, &(t, h), |b, &(t, h)| {
                b.iter_batched(
                    || {
                        let (_, _, v, sk, _) = setup_benchmark_data(t, h);
                        (v, sk)
                    },
                    |(v, sk)| {
                        v.par_chunks(D)
                            .map(|subvec| encrypt::<D, P, F>(&sk, &subvec))
                            .collect::<Vec<_>>()
                    },
                    BatchSize::SmallInput,
                )
            });
        }
    }
    group.finish();
}

fn bench_prover_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("prover_computation");
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
            let id = BenchmarkId::new("prover_computation", format!("T{}_H{}", t, h));

            // Preprocess once per parameter combination, then measure prove.
            let (m, _, _, _, c) = setup_benchmark_data(t, h);

            let (m_rq, m_rq_crt, mut transcript) = Prover::<D, F2>::preprocess(&m);

            group.bench_with_input(id, &(t, h), move |b, _| {
                b.iter(|| Prover::<D, F2>::prove(&m_rq, &m_rq_crt, &mut transcript, &c, true));
            });
        }
    }
    group.finish();
}

fn bench_prover_computation_without_pcs(c: &mut Criterion) {
    let mut group = c.benchmark_group("no_pcs");
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
            let id = BenchmarkId::new("no_pcs", format!("T{}_H{}", t, h));

            // Preprocess once per parameter combination, then measure prove.
            let (m, _, _, _, c) = setup_benchmark_data(t, h);

            let (m_rq, m_rq_crt, mut transcript) = Prover::<D, F2>::preprocess(&m);

            group.bench_with_input(id, &(t, h), move |b, _| {
                b.iter(|| Prover::<D, F2>::prove(&m_rq, &m_rq_crt, &mut transcript, &c, false));
            });
        }
    }
    group.finish();
}

fn bench_result_decryption(c: &mut Criterion) {
    let mut group = c.benchmark_group("result_decryption");
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
            let id = BenchmarkId::new("result_decryption", format!("T{}_H{}", t, h));

            let (m, _, _v, sk, c) = setup_benchmark_data(t, h);

            let (m_rq, m_rq_crt, mut transcript) = Prover::<D, F2>::preprocess(&m);

            let proof = Prover::<D, F2>::prove(&m_rq, &m_rq_crt, &mut transcript, &c, true);

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter(|| {
                    proof
                        .c_prime
                        .par_iter()
                        .map(|c| decrypt::<D, P, F>(&sk, c)[0])
                        .collect::<Vec<_>>()
                })
            });
        }
    }
    group.finish();
}

fn bench_verifier_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("verifier_computation");
    for &t in TS.iter() {
        for &h in HEIGHTS.iter() {
            let id = BenchmarkId::new("verifier_computation", format!("T{}_H{}", t, h));

            let (m, _, _, _sk, c) = setup_benchmark_data(t, h);

            let (m_rq, m_rq_crt, mut prover_transcript) = Prover::<D, F2>::preprocess(&m);

            let proof = Prover::<D, F2>::prove(&m_rq, &m_rq_crt, &mut prover_transcript, &c, true);

            // let field_elt_size = F2::field_size_in_bits() / 8;
            // let sumcheck_1_size = proof.sc1_proof.size_in_bytes();
            // let sumcheck_2_size = proof.sc2_proof.size_in_bytes();

            // let proof_size = sumcheck_1_size + sumcheck_2_size;
            // TODO: add whir proof size once implemented

            let (m_rq, verifier_transcript) = Verifier::<D, F2>::preprocess(&m);

            group.bench_with_input(id, &(t, h), |b, _| {
                b.iter(|| {
                    Verifier::<D, F2>::verify(&m_rq, &mut verifier_transcript.clone(), &c, &proof)
                        .unwrap()
                })
            });
            // println!("Proof size (in bytes): {}", proof_size);
        }
    }
    group.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default().sample_size(10);
    targets =
        // bench_plaintext_matvec,
        // bench_vector_encryption,
        // bench_prover_computation,
        // bench_prover_computation_without_pcs,
        // bench_result_decryption,
        bench_verifier_computation,
);

criterion_main!(benches);
