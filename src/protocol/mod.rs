use ark_ff::Field;

use crate::protocol::{
    pcs::whir::WhirProof, sumcheck::SumCheckProof, transcript::Blake3Transcript,
};

pub mod digest;
pub mod logup;
pub mod pcs;
pub mod prover;
pub mod sumcheck;
pub mod transcript;
pub mod utils;
pub mod verifier;

/// Public digest of the database.
/// It is computed once by the server in the offline phase and stored by the clients,
/// who verify every answer against it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Digest {
    /// Number of rows of the database matrix over R_q.
    pub height: usize,
    /// Number of columns of the database matrix over R_q.
    pub width: usize,
    /// Commitment to the multilinear extension of the NTT representation of the database.
    /// Empty when the PCS is disabled (IOP-only benchmarks), in which case nothing binds the database.
    pub m_crt_mle_commitment: Vec<u8>,
}

impl Digest {
    /// Initializes the Fiat-Shamir transcript with the public parameters and the database commitment.
    pub fn init_transcript<const D: usize, F: Field>(&self) -> Blake3Transcript<F> {
        let mut transcript = Blake3Transcript::<F>::new();
        for dim in [D, self.height, self.width] {
            transcript.absorb_bytes(&(dim as u64).to_le_bytes());
        }
        transcript.absorb_bytes(&self.m_crt_mle_commitment);
        transcript
    }
}

/// Proof attesting to the integrity of an answer with respect to a [`Digest`] and a query.
/// It does not contain the database commitment, which is part of the digest.
#[derive(Clone)]
pub struct Proof<const D: usize, F: Field> {
    pub a_prime: Vec<F::BasePrimeField>,
    pub b_prime: Vec<F::BasePrimeField>,
    pub sc1_proof: SumCheckProof<F>,
    pub sc2_proof: SumCheckProof<F>,
    pub m_crt_mle_proof: Option<WhirProof<F>>,
}
