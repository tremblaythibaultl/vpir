//! Digest well-formedness proof.
//!
//! The digest commits to the NTT representation `M` of the database. This proof ties it to a
//! commitment to the database `A` itself and attests that
//! 1. all the entries of `A` lie in `[0, p)`;
//! 2. `M` is the NTT representation of the lift of `A` to the cyclotomic ring.
//!
//! The first statement is a lookup argument based on logarithmic derivatives (ia.cr/2022/1530),
//! instantiated with the layered sum-check of [`logup`]. The second one is a sum-check over the
//! coefficients of a single ring element, taken at a random row and column of the database.
//!
//! The proof is computed once per database and is publicly verifiable. Once it is verified,
//! the client only needs to keep the [`Digest`].

use std::sync::atomic::{AtomicU64, Ordering};

use ark_ff::{FftField, Field, PrimeField};
use ark_serialize::CanonicalSerialize;
use rayon::prelude::*;
use whir::crypto::fields::FieldWithSize;

use crate::{
    arith::{
        linalg::Matrix,
        ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
    },
    protocol::{
        Digest,
        logup::{self, FractionalSumProof, Numerators},
        pcs::whir::{Whir, WhirCommitment, WhirMultiProof, WhirProof},
        prover::Prover,
        sumcheck::{self, SumCheckProof, multilinear::MultilinearPolynomial},
        transcript::Blake3Transcript,
        utils::{compute_fpr_mle_partial_eval, precompute_fpr_powers_of_omega, tensor},
        verifier::Verifier,
    },
    rand::get_rng,
};

/// The multiplicities are sent in the clear when the plaintext modulus is at most
/// `2^MAX_LOG_P_IN_THE_CLEAR`. They are committed to otherwise.
pub const MAX_LOG_P_IN_THE_CLEAR: usize = 12;

/// Range of the number of variables of the polynomials the PCS can commit to: the first
/// folding round of WHIR takes 4 variables and the evaluation domain, twice as large as the
/// polynomial, is bounded by the two-adicity of the field.
const PCS_NUM_VARS: std::ops::RangeInclusive<usize> = 4..=31;

/// Number of occurrences of each element of `[0, p)` in the database.
#[derive(Clone)]
pub enum Multiplicities<F: Field> {
    Clear(Vec<F::BasePrimeField>),
    Committed {
        commitment: Vec<u8>,
        proof: WhirProof<F>,
    },
}

#[derive(Clone)]
pub struct DigestProof<F: Field> {
    /// Commitment to the multilinear extension of the database.
    pub a_mle_commitment: Vec<u8>,
    pub multiplicities: Multiplicities<F>,
    /// Sum over the entries `a` of the database of `1 / (beta - a)`.
    pub range_db_proof: FractionalSumProof<F>,
    /// Sum over `v` in `[0, p)` of `multiplicity(v) / (beta - v)`.
    pub range_table_proof: FractionalSumProof<F>,
    /// Sum-check for the consistency of the database with its NTT representation.
    pub ntt_sc_proof: SumCheckProof<F>,
    /// Evaluations of the database at the points output by the range check and by `ntt_sc_proof`.
    pub a_mle_proof: WhirMultiProof<F>,
    /// Evaluation of the NTT representation of the database, opening the commitment of the digest.
    pub m_crt_mle_proof: WhirProof<F>,
}

impl<F: Field + FieldWithSize> DigestProof<F> {
    pub fn size_in_bytes(&self) -> usize {
        let field_elt_size = F::field_size_in_bits() / 8;
        let multiplicities_size = match &self.multiplicities {
            Multiplicities::Clear(multiplicities) => {
                multiplicities.len() * field_elt_size / F::extension_degree() as usize
            }
            Multiplicities::Committed { commitment, proof } => {
                commitment.len() + field_elt_size + proof.proof.len()
            }
        };

        self.a_mle_commitment.len()
            + multiplicities_size
            + self.range_db_proof.size_in_bytes()
            + self.range_table_proof.size_in_bytes()
            + self.ntt_sc_proof.size_in_bytes()
            + self.a_mle_proof.claims.len() * field_elt_size
            + self.a_mle_proof.proof.len()
            + field_elt_size
            + self.m_crt_mle_proof.proof.len()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestError {
    /// The proof does not have the expected shape for the public parameters.
    Malformed,
    /// A sum-check of the range check was rejected.
    RangeCheck,
    /// The sum over the database does not match the sum over the table.
    RangeCheckSum,
    /// The range check is inconsistent with the committed database or multiplicities.
    RangeCheckLeaves,
    /// The sum-check for the NTT consistency was rejected,
    /// or is inconsistent with the committed polynomials.
    NttConsistency,
    /// Invalid evaluation proof for the database.
    DatabaseOpening,
    /// Invalid evaluation proof for the NTT representation of the database.
    NttOpening,
    /// Invalid evaluation proof for the multiplicities.
    MultiplicitiesOpening,
}

/// Initializes the Fiat-Shamir transcript with the public parameters and both commitments.
fn init_transcript<const D: usize, F: Field>(
    digest: &Digest,
    p: usize,
    a_mle_commitment: &[u8],
) -> Blake3Transcript<F> {
    let mut transcript = Blake3Transcript::<F>::new();
    transcript.absorb_bytes(b"digest-well-formedness");
    for dim in [D, digest.height, digest.width, p] {
        transcript.absorb_bytes(&(dim as u64).to_le_bytes());
    }
    transcript.absorb_bytes(&digest.m_crt_mle_commitment);
    transcript.absorb_bytes(a_mle_commitment);
    transcript
}

fn absorb_base_field_elements<F: Field>(
    elements: &[F::BasePrimeField],
    transcript: &mut Blake3Transcript<F>,
) {
    let mut bytes = Vec::with_capacity(8 * elements.len());
    for element in elements.iter() {
        element.serialize_uncompressed(&mut bytes).unwrap();
    }
    transcript.absorb_bytes(&bytes);
}

/// Evaluates at `point` the multilinear extension of the table `(0, 1, ..., 2^point.len() - 1)`.
fn identity_mle_eval<F: Field>(point: &[F]) -> F {
    point
        .iter()
        .fold(F::ZERO, |acc, coordinate| acc.double() + coordinate)
}

/// Partial evaluation `G(rho_inner, .)` of the multilinear extension of the matrix `G` which maps
/// the `D` database entries packed in a ring element to the NTT representation of that element.
/// `G` is `D` times the transpose of the inverse NTT matrix.
fn compute_g_mle_partial_eval<const D: usize, F: Field>(rho_inner: &[F]) -> Vec<F> {
    let d = F::from(D as u64);
    TfheBasedNtt::inv_over_field::<F>(&tensor(rho_inner))
        .into_iter()
        .map(|g| g * d)
        .collect()
}

/// Returns the entry as an index into the table `[0, p)`, if it belongs to it.
fn table_index<F: PrimeField>(entry: &F, p: usize) -> Option<usize> {
    let entry = entry.into_bigint();
    let limbs = entry.as_ref();
    (limbs[1..].iter().all(|limb| *limb == 0) && limbs[0] < p as u64).then(|| limbs[0] as usize)
}

/// Number of occurrences of each element of `[0, p)` in `entries`.
/// Entries outside of this range are ignored.
fn count_multiplicities<F: PrimeField>(entries: &[F], p: usize) -> Vec<F> {
    // Small tables are counted locally by each thread. Sharing the counters would have all
    // the threads write to the same few cache lines.
    const MAX_LOCAL_TABLE_SIZE: usize = 1 << 12;
    const CHUNK_SIZE: usize = 1 << 16;

    let counts = if p <= MAX_LOCAL_TABLE_SIZE {
        entries
            .par_chunks(CHUNK_SIZE)
            .fold(
                || vec![0u64; p],
                |mut counts, chunk| {
                    for entry in chunk.iter() {
                        if let Some(index) = table_index(entry, p) {
                            counts[index] += 1;
                        }
                    }
                    counts
                },
            )
            .reduce(
                || vec![0u64; p],
                |mut counts, other| {
                    for (count, o) in counts.iter_mut().zip(other.iter()) {
                        *count += *o;
                    }
                    counts
                },
            )
    } else {
        let counters = (0..p).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
        entries.par_iter().for_each(|entry| {
            if let Some(index) = table_index(entry, p) {
                counters[index].fetch_add(1, Ordering::Relaxed);
            }
        });
        counters
            .into_iter()
            .map(|counter| counter.into_inner())
            .collect()
    };

    counts.into_par_iter().map(F::from).collect()
}

/// Deviations from the honest prover, to test that the verifier rejects them.
/// The database committed to is always the one given to the prover. Each field replaces
/// something the honest prover derives from it, and the proof is otherwise computed as usual.
#[doc(hidden)]
pub struct Deviation<'a, F: Field> {
    /// Entries the multiplicities are counted on.
    pub multiplicities_from: Option<&'a [F::BasePrimeField]>,
    /// Entries the database side of the range check is run on.
    pub range_check_on: Option<&'a [F::BasePrimeField]>,
    /// Entries the NTT consistency sum-check is run on.
    pub ntt_check_on: Option<&'a [F::BasePrimeField]>,
    /// Index of a database entry whose fraction gets the numerator zero in the range check.
    pub zero_numerator_at: Option<usize>,
    /// Replaces a value of the table `[0, p)`.
    pub table_value: Option<(usize, F::BasePrimeField)>,
    /// Changes the multiplicities once the challenge of the range check is known.
    /// It only applies to multiplicities sent in the clear.
    #[allow(clippy::type_complexity)]
    pub multiplicities_after_challenge: Option<&'a dyn Fn(F, &mut [F::BasePrimeField])>,
}

impl<F: Field> Default for Deviation<'_, F> {
    fn default() -> Self {
        Self {
            multiplicities_from: None,
            range_check_on: None,
            ntt_check_on: None,
            zero_numerator_at: None,
            table_value: None,
            multiplicities_after_challenge: None,
        }
    }
}

impl<const D: usize, F> Prover<D, F>
where
    F: FftField,
{
    /// Proves that `digest` is well-formed with respect to the plaintext modulus `p`.
    ///
    /// `m` is the database and `m_crt_mle_commitment` the commitment to its NTT
    /// representation, as output by [`Self::preprocess`] along with `digest`.
    pub fn prove_digest(
        m: &Matrix<F::BasePrimeField>,
        digest: &Digest,
        m_crt_mle_commitment: &WhirCommitment<F>,
        p: usize,
    ) -> DigestProof<F> {
        Self::prove_digest_with(m, digest, m_crt_mle_commitment, p, &Deviation::default())
    }

    /// Same as [`Self::prove_digest`] for a prover which deviates from the protocol.
    #[doc(hidden)]
    pub fn prove_digest_with(
        m: &Matrix<F::BasePrimeField>,
        digest: &Digest,
        m_crt_mle_commitment: &WhirCommitment<F>,
        p: usize,
        deviation: &Deviation<F>,
    ) -> DigestProof<F> {
        assert!(p.is_power_of_two() && p >= 2);
        assert_eq!(m.data.len(), digest.height * digest.width * D);

        let log_p = p.ilog2() as usize;
        let log_d = D.ilog2() as usize;
        let num_vars = m.data.len().ilog2() as usize;
        assert_eq!(m.data.len(), 1 << num_vars);
        assert!(PCS_NUM_VARS.contains(&num_vars));
        assert!(log_p <= MAX_LOG_P_IN_THE_CLEAR || PCS_NUM_VARS.contains(&log_p));

        let whir = Whir::<F>::new(num_vars, &mut get_rng());
        let a_mle_commitment = whir.commit(&MultilinearPolynomial::new(m.data.clone(), num_vars));

        let mut transcript = init_transcript::<D, F>(digest, p, a_mle_commitment.as_bytes());

        let mut multiplicities =
            count_multiplicities(deviation.multiplicities_from.unwrap_or(&m.data), p);
        let multiplicities_commitment = if log_p <= MAX_LOG_P_IN_THE_CLEAR {
            absorb_base_field_elements(&multiplicities, &mut transcript);
            None
        } else {
            let whir = Whir::<F>::new(log_p, &mut get_rng());
            let commitment =
                whir.commit(&MultilinearPolynomial::new(multiplicities.clone(), log_p));
            transcript.absorb_bytes(commitment.as_bytes());
            Some((whir, commitment))
        };

        // Range check: sum_x 1 / (beta - A(x)) = sum_v multiplicity(v) / (beta - v)
        let beta = transcript.squeeze(1)[0];
        if let (Some(change), None) = (
            deviation.multiplicities_after_challenge,
            &multiplicities_commitment,
        ) {
            change(beta, &mut multiplicities);
        }

        let db_denominators = deviation
            .range_check_on
            .unwrap_or(&m.data)
            .par_iter()
            .map(|a| beta - F::from_base_prime_field(*a))
            .collect::<Vec<F>>();
        let db_numerators = match deviation.zero_numerator_at {
            None => Numerators::Ones,
            Some(index) => {
                let mut numerators = vec![F::ONE; db_denominators.len()];
                numerators[index] = F::ZERO;
                Numerators::Values(numerators)
            }
        };
        let (range_db_proof, range_db_point) =
            logup::prove(db_numerators, db_denominators, &mut transcript);

        let table_numerators = multiplicities
            .par_iter()
            .map(|mu| F::from_base_prime_field(*mu))
            .collect::<Vec<F>>();
        let mut table_denominators = (0..p as u64)
            .into_par_iter()
            .map(|v| beta - F::from(v))
            .collect::<Vec<F>>();
        if let Some((index, value)) = deviation.table_value {
            table_denominators[index] = beta - F::from_base_prime_field(value);
        }
        let (range_table_proof, range_table_point) = logup::prove(
            Numerators::Values(table_numerators),
            table_denominators,
            &mut transcript,
        );

        // NTT consistency at a random ring element:
        // M(rho_outer, rho_inner) = sum_l G(rho_inner, l) * A(rho_outer, l)
        let rho = transcript.squeeze(num_vars);
        let (rho_outer, rho_inner) = rho.split_at(num_vars - log_d);

        let tensor_rho_outer = tensor(rho_outer);
        let a_partially_evaluated = deviation
            .ntt_check_on
            .unwrap_or(&m.data)
            .par_chunks(D)
            .zip(tensor_rho_outer.par_iter())
            .fold(
                || vec![F::ZERO; D],
                |mut acc, (ring_element, r)| {
                    for (a, coeff) in acc.iter_mut().zip(ring_element.iter()) {
                        *a += r.mul_by_base_prime_field(coeff);
                    }
                    acc
                },
            )
            .reduce(
                || vec![F::ZERO; D],
                |mut acc, other| {
                    for (a, o) in acc.iter_mut().zip(other.iter()) {
                        *a += *o;
                    }
                    acc
                },
            );
        let g_partially_evaluated = compute_g_mle_partial_eval::<D, F>(rho_inner);

        let ntt_claim = g_partially_evaluated
            .iter()
            .zip(a_partially_evaluated.iter())
            .map(|(g, a)| *g * a)
            .sum::<F>();
        let (ntt_sc_proof, tau) = sumcheck::prove(
            ntt_claim,
            &mut vec![vec![
                MultilinearPolynomial::new(g_partially_evaluated, log_d),
                MultilinearPolynomial::new(a_partially_evaluated, log_d),
            ]],
            &[F::ONE],
            log_d,
            &mut transcript,
        );

        // Evaluation proofs
        let mut ntt_point = rho_outer.to_vec();
        ntt_point.extend_from_slice(&tau);

        let a_mle_commitment_bytes = a_mle_commitment.as_bytes().to_vec();
        let a_mle_proof = whir.open_many_owned(a_mle_commitment, &[&range_db_point, &ntt_point]);
        let m_crt_mle_proof = whir.open(m_crt_mle_commitment, &rho);

        let multiplicities = match multiplicities_commitment {
            None => Multiplicities::Clear(multiplicities),
            Some((whir, commitment)) => Multiplicities::Committed {
                proof: whir.open(&commitment, &range_table_point),
                commitment: commitment.as_bytes().to_vec(),
            },
        };

        DigestProof {
            a_mle_commitment: a_mle_commitment_bytes,
            multiplicities,
            range_db_proof,
            range_table_proof,
            ntt_sc_proof,
            a_mle_proof,
            m_crt_mle_proof,
        }
    }
}

impl<const D: usize, F> Verifier<D, F>
where
    F: FftField,
{
    /// Checks that `digest` commits to the NTT representation of a database
    /// whose entries all lie in `[0, p)`.
    /// This is run once, before any query is issued. It only takes public inputs.
    pub fn verify_digest(
        digest: &Digest,
        p: usize,
        proof: &DigestProof<F>,
    ) -> Result<(), DigestError> {
        // The dimensions of the digest are not trusted: sizes the PCS cannot handle are
        // rejected upfront rather than left to panic further down.
        let num_entries = digest
            .height
            .checked_mul(digest.width)
            .and_then(|ring_elements| ring_elements.checked_mul(D))
            .ok_or(DigestError::Malformed)?;
        if !p.is_power_of_two() || p < 2 || !num_entries.is_power_of_two() {
            return Err(DigestError::Malformed);
        }
        let log_p = p.ilog2() as usize;
        let log_d = D.ilog2() as usize;
        let num_vars = num_entries.ilog2() as usize;
        if !PCS_NUM_VARS.contains(&num_vars)
            || (log_p > MAX_LOG_P_IN_THE_CLEAR && !PCS_NUM_VARS.contains(&log_p))
        {
            return Err(DigestError::Malformed);
        }

        match &proof.multiplicities {
            Multiplicities::Clear(multiplicities)
                if log_p <= MAX_LOG_P_IN_THE_CLEAR && multiplicities.len() == p => {}
            Multiplicities::Committed { .. } if log_p > MAX_LOG_P_IN_THE_CLEAR => {}
            _ => return Err(DigestError::Malformed),
        }
        if proof.a_mle_proof.claims.len() != 2 {
            return Err(DigestError::Malformed);
        }

        let mut transcript = init_transcript::<D, F>(digest, p, &proof.a_mle_commitment);
        match &proof.multiplicities {
            Multiplicities::Clear(multiplicities) => {
                absorb_base_field_elements(multiplicities, &mut transcript)
            }
            Multiplicities::Committed { commitment, .. } => transcript.absorb_bytes(commitment),
        }

        // Range check
        let beta = transcript.squeeze(1)[0];

        let db_claim = logup::verify(&proof.range_db_proof, num_vars, &mut transcript)
            .ok_or(DigestError::RangeCheck)?;
        let table_claim = logup::verify(&proof.range_table_proof, log_p, &mut transcript)
            .ok_or(DigestError::RangeCheck)?;

        // Both sums are equal as fractions. The denominators are the products of the
        // denominators of the summands, none of which may vanish.
        if db_claim.denominator.is_zero()
            || table_claim.denominator.is_zero()
            || db_claim.numerator * table_claim.denominator
                != table_claim.numerator * db_claim.denominator
        {
            return Err(DigestError::RangeCheckSum);
        }

        let a_range_eval = proof.a_mle_proof.claims[0];
        let multiplicities_eval = match &proof.multiplicities {
            Multiplicities::Clear(multiplicities) => multiplicities
                .iter()
                .zip(tensor(&table_claim.point).iter())
                .map(|(mu, t)| t.mul_by_base_prime_field(mu))
                .sum::<F>(),
            Multiplicities::Committed { proof, .. } => proof.claim,
        };
        if db_claim.leaf_numerator != F::ONE
            || db_claim.leaf_denominator != beta - a_range_eval
            || table_claim.leaf_numerator != multiplicities_eval
            || table_claim.leaf_denominator != beta - identity_mle_eval(&table_claim.point)
        {
            return Err(DigestError::RangeCheckLeaves);
        }

        // NTT consistency
        let rho = transcript.squeeze(num_vars);
        let (rho_outer, rho_inner) = rho.split_at(num_vars - log_d);

        if !proof.ntt_sc_proof.is_well_formed(log_d, 2) {
            return Err(DigestError::Malformed);
        }
        let (ntt_claim, ntt_final_claim, tau) = proof
            .ntt_sc_proof
            .verify(log_d, 2, &mut transcript)
            .map_err(|_| DigestError::NttConsistency)?;

        // G(rho_inner, tau) = D * F'(tau, rho_inner)
        let fpr_powers = precompute_fpr_powers_of_omega::<D, F>();
        let g_eval = compute_fpr_mle_partial_eval::<D, F>(&tau, &fpr_powers)
            .evals()
            .iter()
            .zip(tensor(rho_inner).iter())
            .map(|(eval, t)| *eval * t)
            .sum::<F>()
            * F::from(D as u64);

        let a_ntt_eval = proof.a_mle_proof.claims[1];
        if ntt_claim != proof.m_crt_mle_proof.claim || ntt_final_claim != g_eval * a_ntt_eval {
            return Err(DigestError::NttConsistency);
        }

        // Evaluation proofs
        let mut ntt_point = rho_outer.to_vec();
        ntt_point.extend_from_slice(&tau);

        let whir = Whir::<F>::new(num_vars, &mut get_rng());
        whir.verify_many(
            &proof.a_mle_commitment,
            &proof.a_mle_proof,
            &[&db_claim.point, &ntt_point],
        )
        .map_err(|_| DigestError::DatabaseOpening)?;
        whir.verify(&digest.m_crt_mle_commitment, &proof.m_crt_mle_proof, &rho)
            .map_err(|_| DigestError::NttOpening)?;

        if let Multiplicities::Committed { commitment, proof } = &proof.multiplicities {
            Whir::<F>::new(log_p, &mut get_rng())
                .verify(commitment, proof, &table_claim.point)
                .map_err(|_| DigestError::MultiplicitiesOpening)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ark_ff::{Field, UniformRand};

    use super::{compute_g_mle_partial_eval, count_multiplicities, identity_mle_eval};
    use crate::{
        arith::{
            cyclotomic_ring::CyclotomicRing,
            field::{Field64, Field64_2},
            linalg::Matrix,
        },
        protocol::utils::tensor,
        rand::get_rng,
    };

    type F = Field64;
    type F2 = Field64_2;

    #[test]
    fn test_count_multiplicities() {
        // both the thread-local and the shared counters
        for p in [1usize << 3, 1 << 13] {
            let mut entries = (0..1u64 << 18)
                .map(|x| F::from((x * x + 3 * x) % p as u64))
                .collect::<Vec<_>>();
            // out-of-range entries are not counted
            entries[5] = F::from(p as u64);
            entries[6] = -F::from(1u64);

            let mut expected = vec![0u64; p];
            for (i, x) in (0..1u64 << 18).enumerate() {
                if i != 5 && i != 6 {
                    expected[((x * x + 3 * x) % p as u64) as usize] += 1;
                }
            }
            let expected = expected.into_iter().map(F::from).collect::<Vec<_>>();
            assert_eq!(count_multiplicities(&entries, p), expected);
        }
    }

    #[test]
    fn test_identity_mle() {
        let mut rng = get_rng();
        let point = (0..5).map(|_| F2::rand(&mut rng)).collect::<Vec<_>>();
        let expected = tensor(&point)
            .iter()
            .enumerate()
            .map(|(v, t)| *t * F2::from(v as u64))
            .sum::<F2>();
        assert_eq!(identity_mle_eval(&point), expected);
    }

    #[test]
    fn test_g_maps_database_entries_to_ntt_representation() {
        const D: usize = 1 << 10;
        let mut rng = get_rng();

        let entries = (0..D).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
        let lifted: Matrix<CyclotomicRing<D, F>> =
            Matrix::from_vec(entries.clone(), D).lift_to_rq::<D>();
        let crt = lifted.data[0].ntt_fwd();

        let rho_inner = (0..D.ilog2())
            .map(|_| F2::rand(&mut rng))
            .collect::<Vec<_>>();
        let expected = crt
            .iter()
            .zip(tensor(&rho_inner).iter())
            .map(|(slot, t)| t.mul_by_base_prime_field(slot))
            .sum::<F2>();
        let actual = compute_g_mle_partial_eval::<D, F2>(&rho_inner)
            .iter()
            .zip(entries.iter())
            .map(|(g, entry)| g.mul_by_base_prime_field(entry))
            .sum::<F2>();
        assert_eq!(actual, expected);
    }
}
