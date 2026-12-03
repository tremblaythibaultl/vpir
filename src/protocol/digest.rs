//! Digest well-formedness proof.
//!
//! The digest commits to the NTT representation `M` of the database. This proof attests that
//! the database `A` it encodes has all its entries in `[0, p)`.
//!
//! The map from a database to its NTT representation is linear and invertible over the field:
//! every committed `M` is the NTT representation of exactly one `A`, with entries in the field.
//! The proof is therefore a range check on this `A`, which is never committed to. The range
//! check is a lookup argument based on logarithmic derivatives (ia.cr/2022/1530), instantiated
//! with the layered sum-check of [`logup`]. It ends with a claim on the multilinear extension
//! of `A` at a random point, which a sum-check over the NTT slots of a single ring element
//! reduces to an evaluation of the committed `M`.
//!
//! The proof is computed once per database and is publicly verifiable.

use std::sync::atomic::{AtomicU64, Ordering};

use ark_ff::{FftField, Field, PrimeField};
use ark_serialize::CanonicalSerialize;
use rayon::prelude::*;
use whir::crypto::fields::FieldWithSize;

use crate::{
    arith::linalg::Matrix,
    protocol::{
        Digest,
        logup::{self, FractionalSumProof, Numerators},
        pcs::whir::{Whir, WhirCommitment, WhirProof},
        prover::Prover,
        sumcheck::{self, SumCheckProof, multilinear::MultilinearPolynomial},
        transcript::Blake3Transcript,
        utils::{compute_f_mle_partial_eval, precompute_f_powers_of_omega, tensor},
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
    pub multiplicities: Multiplicities<F>,
    /// Sum over the entries `a` of the database of `1 / (beta - a)`.
    pub range_db_proof: FractionalSumProof<F>,
    /// Sum over `v` in `[0, p)` of `multiplicity(v) / (beta - v)`.
    pub range_table_proof: FractionalSumProof<F>,
    /// Sum-check reducing the evaluation of the database at the point output by the range
    /// check to an evaluation of its NTT representation.
    pub db_eval_proof: SumCheckProof<F>,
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

        multiplicities_size
            + self.range_db_proof.size_in_bytes()
            + self.range_table_proof.size_in_bytes()
            + self.db_eval_proof.size_in_bytes()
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
    /// The range check is not a sum over fractions with numerator one,
    /// or is inconsistent with the table or with the multiplicities.
    RangeCheckLeaves,
    /// The range check is not run on the database encoded by the digest: the sum-check for
    /// the evaluation of the database was rejected, does not prove the evaluation the range
    /// check ends on, or is inconsistent with the polynomial committed to in the digest.
    DatabaseEvaluation,
    /// Invalid evaluation proof for the NTT representation of the database.
    NttOpening,
    /// Invalid evaluation proof for the multiplicities.
    MultiplicitiesOpening,
}

/// Initializes the Fiat-Shamir transcript with the public parameters and the digest.
fn init_transcript<const D: usize, F: Field>(digest: &Digest, p: usize) -> Blake3Transcript<F> {
    let mut transcript = Blake3Transcript::<F>::new();
    transcript.absorb_bytes(b"digest-well-formedness");
    for dim in [D, digest.height, digest.width, p] {
        transcript.absorb_bytes(&(dim as u64).to_le_bytes());
    }
    transcript.absorb_bytes(&digest.m_crt_mle_commitment);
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

/// Partial evaluation `H(r_inner, .)` of the multilinear extension of the matrix `H` which maps
/// the NTT representation of a ring element to the `D` database entries packed in it.
/// `H` is the transpose of the NTT matrix, divided by `D`.
fn compute_h_mle_partial_eval<const D: usize, F: Field>(
    r_inner: &[F],
    f_powers_of_omega: &[Vec<F>],
) -> Vec<F> {
    let d_inv = F::from(D as u64).inverse().unwrap();
    compute_f_mle_partial_eval::<D, F>(r_inner, f_powers_of_omega)
        .evals()
        .iter()
        .map(|h| *h * d_inv)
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
/// Each field replaces something the honest prover derives from the database or from its
/// NTT representation, and the proof is otherwise computed as usual.
#[doc(hidden)]
pub struct Deviation<'a, F: FftField> {
    /// Entries the multiplicities are counted on.
    pub multiplicities_from: Option<&'a [F::BasePrimeField]>,
    /// Entries the database side of the range check is run on.
    pub range_check_on: Option<&'a [F::BasePrimeField]>,
    /// NTT representation the evaluation of the database is computed from.
    pub evaluation_from: Option<&'a [F::BasePrimeField]>,
    /// Index of a database entry whose fraction gets the numerator zero in the range check.
    pub zero_numerator_at: Option<usize>,
    /// Replaces a value of the table `[0, p)`.
    pub table_value: Option<(usize, F::BasePrimeField)>,
    /// Changes the multiplicities once the challenge of the range check is known.
    /// It only applies to multiplicities sent in the clear.
    #[allow(clippy::type_complexity)]
    pub multiplicities_after_challenge: Option<&'a dyn Fn(F, &mut [F::BasePrimeField])>,
    /// Commitment opened in place of the one given to the prover.
    /// It is chosen once the evaluation point is known.
    #[allow(clippy::type_complexity)]
    pub opening_from: Option<&'a dyn Fn(&[F]) -> WhirCommitment<F>>,
}

impl<F: FftField> Default for Deviation<'_, F> {
    fn default() -> Self {
        Self {
            multiplicities_from: None,
            range_check_on: None,
            evaluation_from: None,
            zero_numerator_at: None,
            table_value: None,
            multiplicities_after_challenge: None,
            opening_from: None,
        }
    }
}

impl<const D: usize, F> Prover<D, F>
where
    F: FftField,
{
    /// Proves that `digest` is well-formed with respect to the plaintext modulus `p`.
    ///
    /// `m` is the database, `m_rq_crt` its NTT representation and `m_crt_mle_commitment` the
    /// commitment to the latter, as output by [`Self::preprocess`] along with `digest`.
    pub fn prove_digest(
        m: &Matrix<F::BasePrimeField>,
        m_rq_crt: &Matrix<F::BasePrimeField>,
        digest: &Digest,
        m_crt_mle_commitment: &WhirCommitment<F>,
        p: usize,
    ) -> DigestProof<F> {
        Self::prove_digest_with(
            m,
            m_rq_crt,
            digest,
            m_crt_mle_commitment,
            p,
            &Deviation::default(),
        )
    }

    /// Same as [`Self::prove_digest`] for a prover which deviates from the protocol.
    #[doc(hidden)]
    pub fn prove_digest_with(
        m: &Matrix<F::BasePrimeField>,
        m_rq_crt: &Matrix<F::BasePrimeField>,
        digest: &Digest,
        m_crt_mle_commitment: &WhirCommitment<F>,
        p: usize,
        deviation: &Deviation<F>,
    ) -> DigestProof<F> {
        assert!(p.is_power_of_two() && p >= 2);
        assert_eq!(m.data.len(), m_rq_crt.data.len());
        assert_eq!(m.data.len(), digest.height * digest.width * D);

        let log_p = p.ilog2() as usize;
        let log_d = D.ilog2() as usize;
        let num_vars = m.data.len().ilog2() as usize;
        assert_eq!(m.data.len(), 1 << num_vars);
        assert!(PCS_NUM_VARS.contains(&num_vars));
        assert!(log_p <= MAX_LOG_P_IN_THE_CLEAR || PCS_NUM_VARS.contains(&log_p));

        let mut transcript = init_transcript::<D, F>(digest, p);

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

        // Evaluation of the database at the point (r_outer, r_inner) output by the range check:
        // A(r_outer, r_inner) = sum_z H(r_inner, z) * M(r_outer, z)
        let (r_outer, r_inner) = range_db_point.split_at(num_vars - log_d);

        let tensor_r_outer = tensor(r_outer);
        let m_partially_evaluated = deviation
            .evaluation_from
            .unwrap_or(&m_rq_crt.data)
            .par_chunks(D)
            .zip(tensor_r_outer.par_iter())
            .fold(
                || vec![F::ZERO; D],
                |mut acc, (ring_element, r)| {
                    for (a, slot) in acc.iter_mut().zip(ring_element.iter()) {
                        *a += r.mul_by_base_prime_field(slot);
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
        let h_partially_evaluated =
            compute_h_mle_partial_eval::<D, F>(r_inner, &precompute_f_powers_of_omega::<D, F>());

        let db_eval = h_partially_evaluated
            .iter()
            .zip(m_partially_evaluated.iter())
            .map(|(h, m)| *h * m)
            .sum::<F>();
        let (db_eval_proof, tau) = sumcheck::prove(
            db_eval,
            &mut vec![vec![
                MultilinearPolynomial::new(h_partially_evaluated, log_d),
                MultilinearPolynomial::new(m_partially_evaluated, log_d),
            ]],
            &[F::ONE],
            log_d,
            &mut transcript,
        );

        // Evaluation proofs
        let mut eval_point = r_outer.to_vec();
        eval_point.extend_from_slice(&tau);

        let whir = Whir::<F>::new(num_vars, &mut get_rng());
        let m_crt_mle_proof = match deviation.opening_from {
            None => whir.open(m_crt_mle_commitment, &eval_point),
            Some(choose) => whir.open(&choose(&eval_point), &eval_point),
        };

        let multiplicities = match multiplicities_commitment {
            None => Multiplicities::Clear(multiplicities),
            Some((whir, commitment)) => Multiplicities::Committed {
                proof: whir.open(&commitment, &range_table_point),
                commitment: commitment.as_bytes().to_vec(),
            },
        };

        DigestProof {
            multiplicities,
            range_db_proof,
            range_table_proof,
            db_eval_proof,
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

        let mut transcript = init_transcript::<D, F>(digest, p);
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

        let multiplicities_eval = match &proof.multiplicities {
            Multiplicities::Clear(multiplicities) => multiplicities
                .iter()
                .zip(tensor(&table_claim.point).iter())
                .map(|(mu, t)| t.mul_by_base_prime_field(mu))
                .sum::<F>(),
            Multiplicities::Committed { proof, .. } => proof.claim,
        };
        if db_claim.leaf_numerator != F::ONE
            || table_claim.leaf_numerator != multiplicities_eval
            || table_claim.leaf_denominator != beta - identity_mle_eval(&table_claim.point)
        {
            return Err(DigestError::RangeCheckLeaves);
        }

        // The range check ends on the denominator `beta - A(r_outer, r_inner)`, where `A` must
        // be the database encoded by the digest:
        // A(r_outer, r_inner) = sum_z H(r_inner, z) * M(r_outer, z)
        let db_eval = beta - db_claim.leaf_denominator;
        let (r_outer, r_inner) = db_claim.point.split_at(num_vars - log_d);

        if !proof.db_eval_proof.is_well_formed(log_d, 2) {
            return Err(DigestError::Malformed);
        }
        let (db_eval_claim, db_eval_final_claim, tau) = proof
            .db_eval_proof
            .verify(log_d, 2, &mut transcript)
            .map_err(|_| DigestError::DatabaseEvaluation)?;

        let h_eval =
            compute_h_mle_partial_eval::<D, F>(r_inner, &precompute_f_powers_of_omega::<D, F>())
                .iter()
                .zip(tensor(&tau).iter())
                .map(|(h, t)| *h * t)
                .sum::<F>();

        if db_eval_claim != db_eval || db_eval_final_claim != h_eval * proof.m_crt_mle_proof.claim {
            return Err(DigestError::DatabaseEvaluation);
        }

        // Evaluation proofs
        let mut eval_point = r_outer.to_vec();
        eval_point.extend_from_slice(&tau);

        Whir::<F>::new(num_vars, &mut get_rng())
            .verify(
                &digest.m_crt_mle_commitment,
                &proof.m_crt_mle_proof,
                &eval_point,
            )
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

    use super::{compute_h_mle_partial_eval, count_multiplicities, identity_mle_eval};
    use crate::{
        arith::{
            cyclotomic_ring::CyclotomicRing,
            field::{Field64, Field64_2},
            linalg::Matrix,
        },
        protocol::utils::{precompute_f_powers_of_omega, tensor},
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
    fn test_h_maps_ntt_representation_to_database_entries() {
        const D: usize = 1 << 10;
        let mut rng = get_rng();

        let entries = (0..D).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
        let lifted: Matrix<CyclotomicRing<D, F>> =
            Matrix::from_vec(entries.clone(), D).lift_to_rq::<D>();
        let crt = lifted.data[0].ntt_fwd();

        let r_inner = (0..D.ilog2())
            .map(|_| F2::rand(&mut rng))
            .collect::<Vec<_>>();
        let expected = entries
            .iter()
            .zip(tensor(&r_inner).iter())
            .map(|(entry, t)| t.mul_by_base_prime_field(entry))
            .sum::<F2>();
        let f_powers = precompute_f_powers_of_omega::<D, F2>();
        let actual = compute_h_mle_partial_eval::<D, F2>(&r_inner, &f_powers)
            .iter()
            .zip(crt.iter())
            .map(|(h, slot)| h.mul_by_base_prime_field(slot))
            .sum::<F2>();
        assert_eq!(actual, expected);
    }
}
