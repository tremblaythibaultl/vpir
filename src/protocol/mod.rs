use ark_ff::Field;

use crate::{
    arith::cyclotomic_ring::CyclotomicRing,
    protocol::{pcs::whir::WhirProof, sumcheck::SumCheckProof},
    rlwe::RLWE,
};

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
    pub m_crt_mle_proof: Option<F>,
    // TODO: plug in whir here
    // pub m_crt_mle_proof: Option<WhirProof<F>>,
}
