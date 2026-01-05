use ark_ff::Field;

use crate::protocol::{pcs::whir::WhirProof, sumcheck::SumCheckProof};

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
