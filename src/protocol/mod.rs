use ark_ff::Field;

use crate::protocol::{pcs::whir::WhirProof, sumcheck::SumCheckProof};


pub mod batch;
pub mod pcs;
pub mod prover;
pub mod sumcheck;
pub mod transcript;
pub mod utils;
pub mod verifier;

#[derive(Clone)]
pub struct Proof<const D: usize, F: Field> {
    pub a_prime: Vec<F::BasePrimeField>,
    pub b_prime: Vec<F::BasePrimeField>,
    pub sc1_proof: SumCheckProof<F>,
    pub sc2_proof: SumCheckProof<F>,
    pub m_crt_mle_commitment: Vec<u8>,
    pub m_crt_mle_proof: Option<WhirProof<F>>,
}

/// Proof for k matrix-vector claims c'_j = M c_j about the same committed M, batched with a random
/// linear combination: one sum-check pair and one PCS evaluation proof for
/// sum_j gamma^j c'_j = M * sum_j gamma^j c_j (see `Prover::prove_batched`).
#[derive(Clone)]
pub struct BatchedProof<const D: usize, F: Field> {
    /// The k claimed answers, in query order: (a'_j, b'_j) with the same layout as `Proof`
    /// (full output masks, sample-extracted bodies).
    pub outputs: Vec<(Vec<F::BasePrimeField>, Vec<F::BasePrimeField>)>,
    pub sc1_proof: SumCheckProof<F>,
    pub sc2_proof: SumCheckProof<F>,
    pub m_crt_mle_commitment: Vec<u8>,
    pub m_crt_mle_proof: Option<WhirProof<F>>,
}
