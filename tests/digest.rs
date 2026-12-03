// Checks the digest well-formedness proof: the digest must commit to the NTT representation
// of a database whose entries all lie in [0, p).
use ark_ff::Field;
use matvecmul::{
    arith::{
        field::{Field64, Field64_2},
        linalg::Matrix,
    },
    protocol::{
        Digest,
        digest::{Deviation, DigestError, DigestProof, MAX_LOG_P_IN_THE_CLEAR, Multiplicities},
        pcs::whir::{Whir, WhirCommitment},
        prover::Prover,
        sumcheck::multilinear::MultilinearPolynomial,
        utils::tensor,
        verifier::Verifier,
    },
    rand::get_rng,
};

const D: usize = 1 << 10;
const P: usize = 1 << 4;
const WIDTH: usize = D << 2;
const HEIGHT: usize = 1 << 2;
type F = Field64;
type F2 = Field64_2;

/// Plaintext modulus for which the multiplicities are committed to.
const P_COMMITTED: usize = 1 << (MAX_LOG_P_IN_THE_CLEAR + 1);

fn database(a: usize, b: usize, p: usize) -> Matrix<F> {
    Matrix::from_vec(
        (1..=HEIGHT * WIDTH)
            .map(|x| F::from(((a * x + b) % p) as u64))
            .collect::<Vec<_>>(),
        WIDTH,
    )
}

/// Offline phase of the server, without the digest proof.
fn commit(m: &Matrix<F>) -> (Matrix<F>, Digest, WhirCommitment<F2>) {
    let (_, m_rq_crt, _, _, digest, commitment, _) = Prover::<D, F2>::preprocess(m, true);
    (m_rq_crt, digest, commitment.unwrap())
}

fn prove(m: &Matrix<F>, p: usize) -> (Digest, DigestProof<F2>) {
    prove_with(m, p, &Deviation::default())
}

fn prove_with(m: &Matrix<F>, p: usize, deviation: &Deviation<F2>) -> (Digest, DigestProof<F2>) {
    let (m_rq_crt, digest, commitment) = commit(m);
    let proof =
        Prover::<D, F2>::prove_digest_with(m, &m_rq_crt, &digest, &commitment, p, deviation);
    (digest, proof)
}

fn verify(digest: &Digest, p: usize, proof: &DigestProof<F2>) -> Result<(), DigestError> {
    Verifier::<D, F2>::verify_digest(digest, p, proof)
}

#[test]
fn honest_digest_is_accepted() {
    let (digest, proof) = prove(&database(1, 0, P), P);
    assert!(matches!(proof.multiplicities, Multiplicities::Clear(_)));
    assert_eq!(verify(&digest, P, &proof), Ok(()));
    println!("digest proof size: {} bytes", proof.size_in_bytes());

    // all the entries are even, and a single one of them is the largest possible value
    let mut m = database(2, 0, P);
    m.data[17] = F::from(P as u64 - 1);
    let (digest, proof) = prove(&m, P);
    assert_eq!(verify(&digest, P, &proof), Ok(()));

    // a table larger than needed
    let (digest, proof) = prove(&database(1, 0, P), 2 * P);
    assert_eq!(verify(&digest, 2 * P, &proof), Ok(()));
}

#[test]
fn honest_digest_is_accepted_with_committed_multiplicities() {
    let p = P_COMMITTED;
    let (digest, proof) = prove(&database(5, 1, p), p);
    assert!(matches!(
        proof.multiplicities,
        Multiplicities::Committed { .. }
    ));
    assert_eq!(verify(&digest, p, &proof), Ok(()));

    // a claimed evaluation of the multiplicities which is not the one of the range check
    let mut tampered = proof.clone();
    if let Multiplicities::Committed { proof, .. } = &mut tampered.multiplicities {
        proof.claim += F2::ONE;
    }
    assert_eq!(
        verify(&digest, p, &tampered),
        Err(DigestError::RangeCheckLeaves)
    );

    // An evaluation proof which is not an opening of the committed multiplicities.
    // This is the last check of the verifier: everything else in the proof is valid.
    let mut tampered = proof.clone();
    if let Multiplicities::Committed { proof, .. } = &mut tampered.multiplicities {
        proof.proof[0] ^= 1;
    }
    assert_eq!(
        verify(&digest, p, &tampered),
        Err(DigestError::MultiplicitiesOpening)
    );
}

#[test]
fn out_of_range_entry_is_rejected() {
    // smallest out-of-range value, a large one and a "negative" one
    for bad_entry in [F::from(P as u64), F::from(1u64 << 40), -F::ONE] {
        for position in [0, 12345, HEIGHT * WIDTH - 1] {
            let mut m = database(1, 0, P);
            m.data[position] = bad_entry;
            let (digest, proof) = prove(&m, P);
            assert_eq!(verify(&digest, P, &proof), Err(DigestError::RangeCheckSum));
        }
    }

    // same with committed multiplicities
    let mut m = database(5, 1, P_COMMITTED);
    m.data[3] = F::from(P_COMMITTED as u64);
    let (digest, proof) = prove(&m, P_COMMITTED);
    assert_eq!(
        verify(&digest, P_COMMITTED, &proof),
        Err(DigestError::RangeCheckSum)
    );

    // the entries lie in [0, P), which is not enough for the modulus P / 2
    let (digest, proof) = prove(&database(1, 0, P), P / 2);
    assert_eq!(
        verify(&digest, P / 2, &proof),
        Err(DigestError::RangeCheckSum)
    );
}

// The digests of the provers below encode a database with an out-of-range entry. They deviate
// from the protocol in a self-consistent way: every sum-check they run is valid. Each of them
// is stopped by a single check of the verifier.

/// A database with a single out-of-range entry, along with the same database where this
/// entry is replaced by `replacement`.
fn bad_database(p: usize, bad_entry: F, replacement: u64) -> (Matrix<F>, Matrix<F>) {
    // all the valid entries are even
    let mut m = database(2, 0, p);
    let mut fixed = database(2, 0, p);
    m.data[42] = bad_entry;
    fixed.data[42] = F::from(replacement);
    (m, fixed)
}

#[test]
fn out_of_range_entry_counted_as_a_valid_value_is_rejected() {
    for p in [P, P_COMMITTED] {
        for bad_entry in [F::from(p as u64 + 3), -F::ONE] {
            let (m, fixed) = bad_database(p, bad_entry, 6);
            let deviation = Deviation {
                multiplicities_from: Some(&fixed.data),
                ..Default::default()
            };
            let (digest, proof) = prove_with(&m, p, &deviation);
            // the two sums of fractions differ
            assert_eq!(verify(&digest, p, &proof), Err(DigestError::RangeCheckSum));
        }
    }
}

#[test]
fn range_check_on_another_database_is_rejected() {
    for p in [P, P_COMMITTED] {
        for bad_entry in [F::from(p as u64 + 3), -F::ONE] {
            let (m, fixed) = bad_database(p, bad_entry, 6);
            // The whole range check is run on a valid database. The evaluation of the
            // database is then honestly computed from its NTT representation.
            let deviation = Deviation {
                multiplicities_from: Some(&fixed.data),
                range_check_on: Some(&fixed.data),
                ..Default::default()
            };
            let (digest, proof) = prove_with(&m, p, &deviation);
            // the range check does not end on this evaluation
            assert_eq!(
                verify(&digest, p, &proof),
                Err(DigestError::DatabaseEvaluation)
            );
        }
    }
}

#[test]
fn proof_for_another_database_is_rejected() {
    for p in [P, P_COMMITTED] {
        for bad_entry in [F::from(p as u64 + 3), -F::ONE] {
            let (m, fixed) = bad_database(p, bad_entry, 6);
            // The whole proof is computed for a valid database, which differs from the one
            // encoded by the digest in a single entry. Only the evaluation proof opens the
            // commitment of the digest.
            let (fixed_rq_crt, _, _) = commit(&fixed);
            let deviation = Deviation {
                multiplicities_from: Some(&fixed.data),
                range_check_on: Some(&fixed.data),
                evaluation_from: Some(&fixed_rq_crt.data),
                ..Default::default()
            };
            let (digest, proof) = prove_with(&m, p, &deviation);
            // the sum-check does not end on an evaluation of the committed polynomial
            assert_eq!(
                verify(&digest, p, &proof),
                Err(DigestError::DatabaseEvaluation)
            );
        }
    }

    // a valid proof for the digest of another database
    let (digest, proof) = prove(&database(1, 0, P), P);
    let (digest_other, proof_other) = prove(&database(7, 3, P), P);
    assert_eq!(verify(&digest, P, &proof), Ok(()));
    assert_eq!(verify(&digest_other, P, &proof_other), Ok(()));
    assert!(verify(&digest_other, P, &proof).is_err());
}

#[test]
fn out_of_range_entry_left_out_of_the_sum_is_rejected() {
    for p in [P, P_COMMITTED] {
        let (m, _) = bad_database(p, F::from(p as u64 + 3), 6);
        // the fraction of the out-of-range entry is given the numerator zero
        let deviation = Deviation {
            zero_numerator_at: Some(42),
            ..Default::default()
        };
        let (digest, proof) = prove_with(&m, p, &deviation);
        // the numerators are not all ones
        assert_eq!(
            verify(&digest, p, &proof),
            Err(DigestError::RangeCheckLeaves)
        );
    }
}

#[test]
fn out_of_range_entry_added_to_the_table_is_rejected() {
    for p in [P, P_COMMITTED] {
        let bad_entry = F::from(p as u64 + 3);
        // The value 1 never occurs in the database. It is replaced by the out-of-range
        // entry in the table, whose multiplicity is then one.
        let (m, fixed) = bad_database(p, bad_entry, 1);
        let deviation = Deviation {
            multiplicities_from: Some(&fixed.data),
            table_value: Some((1, bad_entry)),
            ..Default::default()
        };
        let (digest, proof) = prove_with(&m, p, &deviation);
        // the table is not [0, p)
        assert_eq!(
            verify(&digest, p, &proof),
            Err(DigestError::RangeCheckLeaves)
        );
    }
}

#[test]
fn multiplicities_chosen_after_the_challenge_are_rejected() {
    use std::cell::Cell;

    let bad_entry = F::from(P as u64 + 3);
    let (m, fixed) = bad_database(P, bad_entry, 0);
    let honest_multiplicities = {
        let (_, proof) = prove(&fixed, P);
        match proof.multiplicities {
            Multiplicities::Clear(multiplicities) => multiplicities,
            _ => unreachable!(),
        }
    };

    // Once beta is known, the multiplicities of 0 and 1 are adjusted so that the two sums
    // of fractions are equal: the adjustment (x, y) solves
    //     x / beta + y / (beta - 1) = 1 / (beta - bad_entry) - 1 / beta
    // over the base field, i.e. coordinate by coordinate. The right-hand side accounts for
    // the out-of-range entry, which was counted as a zero.
    let challenge = Cell::new(None);
    let adjust = |beta: F2, multiplicities: &mut [F]| {
        let coordinates = |e: F2| e.to_base_prime_field_elements().collect::<Vec<F>>();
        let u = coordinates(beta.inverse().unwrap());
        let v = coordinates((beta - F2::ONE).inverse().unwrap());
        let t = coordinates(
            (beta - F2::from_base_prime_field(bad_entry))
                .inverse()
                .unwrap()
                - beta.inverse().unwrap(),
        );
        let det_inverse = (u[0] * v[1] - u[1] * v[0]).inverse().unwrap();
        multiplicities[0] += (t[0] * v[1] - t[1] * v[0]) * det_inverse;
        multiplicities[1] += (u[0] * t[1] - u[1] * t[0]) * det_inverse;
        challenge.set(Some(beta));
    };
    let deviation = Deviation {
        multiplicities_from: Some(&fixed.data),
        multiplicities_after_challenge: Some(&adjust),
        ..Default::default()
    };
    let (digest, proof) = prove_with(&m, P, &deviation);

    // The attack is correctly set up: for the challenge the multiplicities were adjusted to,
    // the sum over the database equals the sum over the table. A verifier whose challenge
    // did not depend on the multiplicities would accept this proof.
    let beta = challenge.get().unwrap();
    let Multiplicities::Clear(multiplicities) = &proof.multiplicities else {
        unreachable!()
    };
    assert_ne!(*multiplicities, honest_multiplicities);
    let db_sum = m
        .data
        .iter()
        .map(|a| (beta - F2::from_base_prime_field(*a)).inverse().unwrap())
        .sum::<F2>();
    let table_sum = multiplicities
        .iter()
        .enumerate()
        .map(|(v, mu)| {
            F2::from_base_prime_field(*mu) * (beta - F2::from(v as u64)).inverse().unwrap()
        })
        .sum::<F2>();
    assert_eq!(db_sum, table_sum);

    // the verifier derives its challenge from the multiplicities it is given
    assert_eq!(verify(&digest, P, &proof), Err(DigestError::RangeCheck));
}

#[test]
fn multiplicities_are_part_of_the_statement() {
    let (digest, proof) = prove(&database(1, 0, P), P);
    assert_eq!(verify(&digest, P, &proof), Ok(()));

    for v in 0..P {
        let mut tampered = proof.clone();
        if let Multiplicities::Clear(multiplicities) = &mut tampered.multiplicities {
            multiplicities[v] += F::ONE;
        }
        assert!(verify(&digest, P, &tampered).is_err());
    }
}

#[test]
fn proof_for_another_plaintext_modulus_is_rejected() {
    let m = database(1, 0, P);
    let (digest, proof) = prove(&m, 2 * P);
    assert_eq!(verify(&digest, 2 * P, &proof), Ok(()));

    // The shape of a proof depends on the modulus: number of multiplicities and
    // number of layers of the sum over the table.
    assert_eq!(verify(&digest, P, &proof), Err(DigestError::Malformed));
    let mut truncated = proof.clone();
    if let Multiplicities::Clear(multiplicities) = &mut truncated.multiplicities {
        multiplicities.truncate(P);
    }
    assert_eq!(verify(&digest, P, &truncated), Err(DigestError::RangeCheck));

    // moduli that are not supported
    for p in [0, 1, 3, P + 1] {
        assert_eq!(verify(&digest, p, &proof), Err(DigestError::Malformed));
    }
}

#[test]
fn unsupported_digest_dimensions_are_rejected() {
    let (digest, proof) = prove(&database(1, 0, P), P);

    let with_dimensions = |height: usize, width: usize| {
        let mut digest = digest.clone();
        digest.height = height;
        digest.width = width;
        verify(&digest, P, &proof)
    };
    // not a power of two
    assert_eq!(with_dimensions(3, 4), Err(DigestError::Malformed));
    assert_eq!(with_dimensions(0, 4), Err(DigestError::Malformed));
    // too large for the PCS, with and without overflow of the number of entries
    assert_eq!(
        with_dimensions(1 << 12, 1 << 10),
        Err(DigestError::Malformed)
    );
    assert_eq!(
        with_dimensions(1 << 40, 1 << 40),
        Err(DigestError::Malformed)
    );
    assert_eq!(with_dimensions(usize::MAX, 2), Err(DigestError::Malformed));
    // same number of entries, arranged differently
    assert_eq!(
        with_dimensions(digest.height * 2, digest.width / 2),
        Err(DigestError::RangeCheck)
    );
}

#[test]
fn digest_chosen_after_the_challenges_is_rejected() {
    use std::cell::RefCell;

    let m = database(1, 0, P);
    let (m_rq_crt, digest, commitment) = commit(&m);
    let num_vars = m.data.len().ilog2() as usize;

    // The server runs the proof for a valid database. Once the evaluation point is known, it
    // commits to another polynomial which takes the same value at that point: it adds
    // (x, y, 1) to the first three entries of the NTT representation, where
    //     x * eq(point, 0) + y * eq(point, 1) + eq(point, 2) = 0
    // over the base field, i.e. coordinate by coordinate. The database this polynomial
    // encodes has entries outside of [0, P).
    let chosen_commitment = RefCell::new(vec![]);
    let choose = |point: &[F2]| {
        let eq = tensor(point);
        let coordinates = |e: F2| e.to_base_prime_field_elements().collect::<Vec<F>>();
        let (u, v, t) = (coordinates(eq[0]), coordinates(eq[1]), coordinates(-eq[2]));
        let det_inverse = (u[0] * v[1] - u[1] * v[0]).inverse().unwrap();
        let mut data = m_rq_crt.data.clone();
        data[0] += (t[0] * v[1] - t[1] * v[0]) * det_inverse;
        data[1] += (u[0] * t[1] - u[1] * t[0]) * det_inverse;
        data[2] += F::ONE;

        let commitment = Whir::<F2>::new(num_vars, &mut get_rng())
            .commit(&MultilinearPolynomial::new(data, num_vars));
        chosen_commitment.replace(commitment.as_bytes().to_vec());
        commitment
    };
    let deviation = Deviation {
        opening_from: Some(&choose),
        ..Default::default()
    };
    let proof =
        Prover::<D, F2>::prove_digest_with(&m, &m_rq_crt, &digest, &commitment, P, &deviation);
    let chosen_digest = Digest {
        m_crt_mle_commitment: chosen_commitment.into_inner(),
        ..digest.clone()
    };

    // The attack is correctly set up: the chosen polynomial is not the honest one, yet it
    // evaluates to the same value at the evaluation point. A verifier whose challenges did
    // not depend on the digest would accept this proof for the chosen digest.
    let honest_proof = Prover::<D, F2>::prove_digest(&m, &m_rq_crt, &digest, &commitment, P);
    assert_ne!(chosen_digest, digest);
    assert_eq!(
        proof.m_crt_mle_proof.claim,
        honest_proof.m_crt_mle_proof.claim
    );

    // the verifier derives its challenges from the digest it is given
    assert_eq!(
        verify(&chosen_digest, P, &proof),
        Err(DigestError::RangeCheck)
    );
}

#[test]
fn evaluation_proof_is_bound_to_the_digest() {
    let (digest, proof) = prove(&database(1, 0, P), P);
    let (_, proof_other) = prove(&database(7, 3, P), P);

    // the evaluation proof of another valid proof
    let mut mixed = proof.clone();
    mixed.m_crt_mle_proof = proof_other.m_crt_mle_proof.clone();
    assert!(verify(&digest, P, &mixed).is_err());

    // wrong claimed evaluation
    let mut tampered = proof.clone();
    tampered.m_crt_mle_proof.claim += F2::ONE;
    assert_eq!(
        verify(&digest, P, &tampered),
        Err(DigestError::DatabaseEvaluation)
    );

    // Corrupted evaluation proof. The first bytes of a proof are field elements. We leave
    // the end of the proof alone: it holds length-prefixed hints, and the `whir` verifier
    // aborts on a corrupted length instead of returning an error.
    let mut tampered = proof.clone();
    tampered.m_crt_mle_proof.proof[0] ^= 1;
    assert_eq!(verify(&digest, P, &tampered), Err(DigestError::NttOpening));
}
