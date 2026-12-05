// End-to-end checks of the preprocessing setting with the parameters of the comparison
// with prior work (d = 2048, p = 2^24, sigma = 6.4): the hint is computed offline from
// public masks, the query consists of ciphertext bodies only, and the client decrypts
// the record from the stored hint and the online answer.
use ark_std::rand::Rng;
use matvecmul::{
    arith::{
        cyclotomic_ring::CyclotomicRing,
        field::{Field64, Field64_2},
        linalg::Matrix,
        ring::Ring,
    },
    protocol::{prover::Prover, verifier::Verifier},
    rand::get_rng,
    rlwe::{RLWE, SIGMA_COMPARISON, decrypt_answer, encrypt_with_mask},
};

const D: usize = 1 << 11;
const P: usize = 1 << 24;
// number of ring elements per row of the 6 GiB database of the comparison table:
// the noise of an answer only depends on the width of the database
const N: usize = 1 << 7;
const WIDTH: usize = D * N;
const HEIGHT: usize = 1 << 1;
type F = Field64;
type F2 = Field64_2;

fn retrieve_and_check(m: &Matrix<F>, indices: &[usize]) {
    // offline phase
    let (m_rq, m_rq_crt, f_powers, fpr_powers, digest, commitment, transcript) =
        Prover::<D, F2>::preprocess(m, true);

    let masks = (0..N)
        .map(|_| CyclotomicRing::<D, F>::get_random())
        .collect::<Vec<_>>();
    let masks_only = masks
        .iter()
        .map(|a| RLWE::new(vec![a.clone()], CyclotomicRing::zero()))
        .collect::<Vec<_>>();

    let hint_proof = Prover::<D, F2>::prove(
        &m_rq,
        &m_rq_crt,
        &f_powers,
        &fpr_powers,
        &mut transcript.clone(),
        masks_only.clone(),
        commitment.as_ref(),
    );

    let (v_f_powers, v_fpr_powers, v_transcript) = Verifier::<D, F2>::preprocess(&digest);
    assert!(
        Verifier::<D, F2>::verify(
            &digest,
            &v_f_powers,
            &v_fpr_powers,
            &mut v_transcript.clone(),
            masks_only,
            &hint_proof,
        )
        .is_ok()
    );
    // the bodies are zero in the offline phase
    assert!(hint_proof.b_prime.iter().all(|b| *b == F::from(0u64)));
    let hint = hint_proof.a_prime;

    // online phase: the masks are reused, with a fresh key for every query
    for &index in indices {
        let sk = vec![CyclotomicRing::<D, F>::get_random_bin()];
        let mut selection = vec![0u64; WIDTH];
        selection[index] = 1;
        let bodies_only = selection
            .chunks(D)
            .zip(masks.iter())
            .map(|(msg, mask)| {
                let body = encrypt_with_mask::<D, P, F>(
                    &sk,
                    std::slice::from_ref(mask),
                    msg,
                    SIGMA_COMPARISON,
                );
                RLWE::new(vec![CyclotomicRing::zero()], body)
            })
            .collect::<Vec<_>>();

        let answer_proof = Prover::<D, F2>::prove(
            &m_rq,
            &m_rq_crt,
            &f_powers,
            &fpr_powers,
            &mut transcript.clone(),
            bodies_only.clone(),
            commitment.as_ref(),
        );

        assert!(
            Verifier::<D, F2>::verify(
                &digest,
                &v_f_powers,
                &v_fpr_powers,
                &mut v_transcript.clone(),
                bodies_only,
                &answer_proof,
            )
            .is_ok()
        );
        // the masks are zero in the online phase: the answer consists of the bodies only
        assert!(answer_proof.a_prime.iter().all(|a| *a == F::from(0u64)));

        let record = hint
            .chunks(D)
            .zip(answer_proof.b_prime.iter())
            .map(|(a_prime, b_prime)| decrypt_answer::<D, P, F>(&sk[0], a_prime, *b_prime))
            .collect::<Vec<F>>();
        let expected = (0..HEIGHT)
            .map(|row| m.data[row * WIDTH + index])
            .collect::<Vec<F>>();
        assert_eq!(record, expected, "wrong record at index {}", index);
    }
}

#[test]
fn records_are_retrieved_from_a_random_database() {
    let mut rng = get_rng();
    let m = Matrix::from_vec(
        (0..HEIGHT * WIDTH)
            .map(|_| F::from(rng.gen_range(0..P as u64)))
            .collect::<Vec<_>>(),
        WIDTH,
    );
    retrieve_and_check(&m, &[0, 1, D - 1, D, WIDTH / 2 + 17, WIDTH - 1]);
}

#[test]
fn records_are_retrieved_from_the_database_with_the_largest_noise() {
    // every entry is p - 1, except in the retrieved records
    let mut data = vec![F::from(P as u64 - 1); HEIGHT * WIDTH];
    let indices = [3, WIDTH - D + 5];
    for (k, &index) in indices.iter().enumerate() {
        for row in 0..HEIGHT {
            data[row * WIDTH + index] = F::from((1000 * k + row) as u64);
        }
    }
    retrieve_and_check(&Matrix::from_vec(data, WIDTH), &indices);
}
