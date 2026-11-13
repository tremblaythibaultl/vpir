//! Shared pieces of the batched (k-query) protocol: statement absorption, the batching challenge, and
//! output extraction. Used identically by `Prover::prove_batched` and `Verifier::verify_batched`.
use ark_ff::Field;
use ark_serialize::CanonicalSerialize;

use crate::{arith::cyclotomic_ring::CyclotomicRing, protocol::transcript::Blake3Transcript, rlwe::RLWE};

pub type Output<B> = (Vec<B>, Vec<B>);

/// Splits the product ciphertexts M c into the sent answer, exactly as `Prover::prove` does:
/// a' = all mask coefficients (row-major), b' = constant coefficient of each body (sample extraction).
pub fn extract_output<const D: usize, F: Field>(
    c_prime: Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>,
) -> Output<F::BasePrimeField> {
    let (masks, bodies): (Vec<_>, Vec<_>) = c_prime.into_iter().map(|ct| ct.get_components()).unzip();
    let a_prime = masks.into_iter().flat_map(|mask| mask.into_iter().flat_map(|m| m.coeffs)).collect();
    let b_prime = bodies.into_iter().map(|body| body.coeffs[0]).collect();
    (a_prime, b_prime)
}

/// Absorbs the whole batched statement into the Fiat-Shamir transcript: k, then all k input
/// ciphertexts (every mask and the body of each block), then all k claimed outputs (a'_j then b'_j,
/// same encoding as the single-query protocol). The batching challenge gamma is squeezed right after
/// this, so it depends on every input and every claimed output.
pub fn absorb_statement<const D: usize, F: Field>(
    transcript: &mut Blake3Transcript<F>,
    c: &[Vec<RLWE<CyclotomicRing<D, F::BasePrimeField>>>],
    outputs: &[Output<F::BasePrimeField>],
) {
    assert_eq!(c.len(), outputs.len());
    transcript.absorb_bytes(&(c.len() as u64).to_le_bytes());
    for cj in c {
        let mut bytes = vec![];
        for ct in cj {
            for el in ct.get_ring_elements() {
                el.serialize(&mut bytes).unwrap();
            }
        }
        transcript.absorb_bytes_par(&bytes);
    }
    for (a_prime, b_prime) in outputs {
        let mut bytes = vec![];
        for x in a_prime.iter().chain(b_prime.iter()) {
            x.serialize_uncompressed(&mut bytes).unwrap();
        }
        transcript.absorb_bytes_par(&bytes);
    }
}

/// gamma^1, ..., gamma^k (the combination of the paper's appendix, sum_{j=1..k} gamma^j).
pub fn gamma_powers<F: Field>(gamma: F, k: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(k);
    let mut g = gamma;
    for _ in 0..k {
        out.push(g);
        g *= gamma;
    }
    out
}
