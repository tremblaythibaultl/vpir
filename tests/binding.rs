// Checks that proofs are bound to the database digest output by the offline phase.
use ark_ff::UniformRand;
use matvecmul::{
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
    rlwe::{RLWE, SIGMA_STANDALONE, encrypt},
};

const D: usize = 1 << 10;
const P: usize = 1 << 4;
const WIDTH: usize = D << 2;
const HEIGHT: usize = 1 << 2;
type F = Field64;
type F2 = Field64_2;

fn database(a: usize, b: usize) -> Matrix<F> {
    Matrix::from_vec(
        (1..=HEIGHT * WIDTH)
            .map(|x| F::from(((a * x + b) % P) as u64))
            .collect::<Vec<_>>(),
        WIDTH,
    )
}

fn query(shift: usize) -> Vec<RLWE<CyclotomicRing<D, F>>> {
    let sk = vec![CyclotomicRing::get_random_bin()];
    let v = (1..=WIDTH)
        .map(|x| ((x + shift) % P) as u64)
        .collect::<Vec<_>>();
    v.chunks(D)
        .map(|subvec| encrypt::<D, P, F>(&sk, subvec, SIGMA_STANDALONE))
        .collect::<Vec<_>>()
}

#[test]
fn digest_is_reused_across_queries() {
    let m = database(1, 0);

    // offline phase, run once
    let (m_rq, m_rq_crt, f_powers, fpr_powers, digest, commitment, transcript) =
        Prover::<D, F2>::preprocess(&m, true);

    // the client only holds the digest
    let (v_f_powers, v_fpr_powers, v_transcript) = Verifier::<D, F2>::preprocess(&digest);

    for shift in 0..3 {
        let c = query(shift);
        let proof = Prover::<D, F2>::prove(
            &m_rq,
            &m_rq_crt,
            &f_powers,
            &fpr_powers,
            &mut transcript.clone(),
            c.clone(),
            commitment.as_ref(),
        );
        let res = Verifier::<D, F2>::verify(
            &digest,
            &v_f_powers,
            &v_fpr_powers,
            &mut v_transcript.clone(),
            c,
            &proof,
        );
        assert!(res.is_ok());
    }
}

#[test]
fn proof_for_a_different_database_is_rejected() {
    let m = database(1, 0);
    let m_other = database(7, 3);
    let c = query(0);

    // honest offline phase: the client stores `digest`
    let (_, _, f_powers, fpr_powers, digest, commitment, transcript) =
        Prover::<D, F2>::preprocess(&m, true);
    let (v_f_powers, v_fpr_powers, v_transcript) = Verifier::<D, F2>::preprocess(&digest);

    let (m_other_rq, m_other_rq_crt, _, _, _, commitment_other, _) =
        Prover::<D, F2>::preprocess(&m_other, true);

    // The malicious server answers with `m_other`, starting from the honest transcript,
    // and opens its own commitment to `m_other`.
    let proof = Prover::<D, F2>::prove(
        &m_other_rq,
        &m_other_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript.clone(),
        c.clone(),
        commitment_other.as_ref(),
    );
    let res = Verifier::<D, F2>::verify(
        &digest,
        &v_f_powers,
        &v_fpr_powers,
        &mut v_transcript.clone(),
        c.clone(),
        &proof,
    );
    // the opening is not an opening of the commitment in the digest
    assert_eq!(res, Err(4));

    // Same, except that the malicious server opens the honest commitment.
    let proof = Prover::<D, F2>::prove(
        &m_other_rq,
        &m_other_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript.clone(),
        c.clone(),
        commitment.as_ref(),
    );
    let res = Verifier::<D, F2>::verify(
        &digest,
        &v_f_powers,
        &v_fpr_powers,
        &mut v_transcript.clone(),
        c,
        &proof,
    );
    // the opening is valid but the evaluation does not match that of the sum-checks
    assert_eq!(res, Err(1));
}

#[test]
fn honest_proof_is_rejected_under_another_digest() {
    let m = database(1, 0);
    let m_other = database(7, 3);
    let c = query(0);

    let (m_rq, m_rq_crt, f_powers, fpr_powers, _, commitment, mut transcript) =
        Prover::<D, F2>::preprocess(&m, true);
    let proof = Prover::<D, F2>::prove(
        &m_rq,
        &m_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript,
        c.clone(),
        commitment.as_ref(),
    );

    // the client holds the digest of another database
    let (_, _, _, _, digest_other, _, _) = Prover::<D, F2>::preprocess(&m_other, true);
    let (v_f_powers, v_fpr_powers, mut v_transcript) =
        Verifier::<D, F2>::preprocess(&digest_other);
    let res = Verifier::<D, F2>::verify(
        &digest_other,
        &v_f_powers,
        &v_fpr_powers,
        &mut v_transcript,
        c,
        &proof,
    );
    assert!(res.is_err());
}

#[test]
fn proof_without_opening_is_rejected() {
    let m = database(1, 0);
    let c = query(0);

    let (m_rq, m_rq_crt, f_powers, fpr_powers, digest, _, mut transcript) =
        Prover::<D, F2>::preprocess(&m, true);
    let proof = Prover::<D, F2>::prove(
        &m_rq,
        &m_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript,
        c.clone(),
        None,
    );

    let (v_f_powers, v_fpr_powers, mut v_transcript) = Verifier::<D, F2>::preprocess(&digest);
    let res = Verifier::<D, F2>::verify(
        &digest,
        &v_f_powers,
        &v_fpr_powers,
        &mut v_transcript,
        c,
        &proof,
    );
    assert_eq!(res, Err(4));
}

#[test]
fn pcs_opening_is_bound_to_commitment_and_statement() {
    let mut rng = get_rng();
    let num_vars = 12;

    let poly = MultilinearPolynomial::new(
        (0..1 << num_vars).map(|i| F::from(i as u64)).collect(),
        num_vars,
    );
    let poly_other = MultilinearPolynomial::new(
        (0..1 << num_vars).map(|i| F::from(3 * i as u64 + 1)).collect(),
        num_vars,
    );
    let point = (0..num_vars).map(|_| F2::rand(&mut rng)).collect::<Vec<_>>();
    let point_other = (0..num_vars).map(|_| F2::rand(&mut rng)).collect::<Vec<_>>();

    let whir = Whir::<F2>::new(num_vars, &mut rng);
    let commitment = whir.commit(&poly);
    let commitment_other = whir.commit(&poly_other);
    assert_ne!(commitment.as_bytes(), commitment_other.as_bytes());

    // the same commitment can be opened several times
    let proof = whir.open(&commitment, &point);
    let proof_other_point = whir.open(&commitment, &point_other);
    assert!(whir.verify(commitment.as_bytes(), &proof, &point).is_ok());
    assert!(
        whir.verify(commitment.as_bytes(), &proof_other_point, &point_other)
            .is_ok()
    );

    // wrong commitment
    assert!(
        whir.verify(commitment_other.as_bytes(), &proof, &point)
            .is_err()
    );
    // malformed commitment
    assert!(
        whir.verify(&commitment.as_bytes()[..16], &proof, &point)
            .is_err()
    );
    // wrong point
    assert!(
        whir.verify(commitment.as_bytes(), &proof, &point_other)
            .is_err()
    );
    // wrong claim
    let mut wrong_claim = proof.clone();
    wrong_claim.claim += F2::from(1u64);
    assert!(
        whir.verify(commitment.as_bytes(), &wrong_claim, &point)
            .is_err()
    );
}
