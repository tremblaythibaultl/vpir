fn main() {}

#[cfg(test)]
mod test {
    use std::ops::Neg;

    use ark_ff::PrimeField;
    use matvecmul::{
        arith::{
            cyclotomic_ring::CyclotomicRing,
            field::{Field64, Field64_2},
            linalg::Matrix,
        },
        protocol::{prover::Prover, verifier::Verifier},
        rlwe::{LWE, SIGMA_STANDALONE, encrypt, lwe_decrypt},
    };

    #[test]
    // #[ignore]
    fn test_functionality() {
        pub const D: usize = 1 << 10;
        pub const P: usize = 1 << 8;
        pub const INTEGER_WIDTH: usize = 1 << 20;
        pub const INTEGER_HEIGHT: usize = 1 << 1;
        pub type F = Field64;
        pub type F2 = Field64_2;

        // generate matrix data
        let data = (1..=INTEGER_HEIGHT * INTEGER_WIDTH)
            .map(|x| F::from((x % P) as u64))
            .collect::<Vec<_>>();

        let m = Matrix::from_vec(data, INTEGER_WIDTH);
        // generate vector data
        let v = (1..=INTEGER_WIDTH)
            .map(|x| (x % P) as u64)
            .collect::<Vec<_>>();

        // compute plaintext matrix-vector multiplication
        let m_v = m
            .mat_vec_mul(&v.iter().map(|&v_i| F::from(v_i)).collect::<Vec<F>>())
            .iter()
            .map(|y_i| {
                let y_i_u64 = y_i.into_bigint().0[0];
                F::from(y_i_u64 % P as u64)
            })
            .collect::<Vec<F>>();

        // generate a secret key
        let sk = vec![CyclotomicRing::get_random_bin()];

        // encrypt the vector
        let c = v
            .chunks(D)
            .map(|subvec| encrypt::<D, P, F>(&sk, &subvec, SIGMA_STANDALONE))
            .collect::<Vec<_>>();

        // ask the prover to compute the encrypted matrix-vector multiplication and return the result

        // offline phase: the server commits to the database and publishes the digest
        let (m_rq, m_rq_crt, f_powers, fpr_powers, digest, m_crt_mle_commitment, mut transcript) =
            Prover::<D, F2>::preprocess(&m, true);

        let proof = Prover::<D, F2>::prove(
            &m_rq,
            &m_rq_crt,
            &f_powers,
            &fpr_powers,
            &mut transcript,
            c.clone(),
            m_crt_mle_commitment.as_ref(),
        );

        let res = proof
            .a_prime
            .chunks(D)
            .zip(proof.b_prime.iter())
            .map(|(a, b)| {
                let mut reordered_a = Vec::<F>::with_capacity(D);
                reordered_a.push(a[0]);
                a.iter()
                    .skip(1)
                    .rev()
                    .for_each(|a_i| reordered_a.push(a_i.neg()));

                let lwe = LWE {
                    mask: reordered_a,
                    body: *b,
                };
                lwe_decrypt::<D, P, F>(&sk[0].coeffs, &lwe)
            })
            .collect::<Vec<F>>();

        // assert correctness of the protocol
        assert_eq!(m_v, *res);

        // the client only holds the digest
        let (f_powers, fpr_powers, mut transcript) = Verifier::<D, F2>::preprocess(&digest);

        let verifier_res =
            Verifier::<D, F2>::verify(&digest, &f_powers, &fpr_powers, &mut transcript, c, &proof);

        assert!(verifier_res.is_ok());
    }
}
