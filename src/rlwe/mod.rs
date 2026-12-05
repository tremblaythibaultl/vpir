use crate::arith::polynomial_ring::PolynomialRing;
use crate::arith::ring::Ring;
use crate::{arith::cyclotomic_ring::CyclotomicRing, rand::get_rng};
use ark_ff::{BigInteger, PrimeField};
use rand_distr::{Distribution, Normal};

// RLWE rank
pub const K: usize = 1;

/// Standard deviation of the RLWE error in the standalone evaluation setting
/// (d = 1024, p = 16).
pub const SIGMA_STANDALONE: f64 = 8589934592.0; // 2^33

/// Standard deviation of the RLWE error in the setting of the comparison with prior work
/// (d = 2048, p = 2^24).
pub const SIGMA_COMPARISON: f64 = 6.4;

#[derive(Debug, Clone)]
pub struct RLWE<R> {
    mask: Vec<R>,
    body: R,
}

#[derive(Debug, Clone)]
pub struct LWE<F> {
    pub mask: Vec<F>,
    pub body: F,
}

// Performs encryption with a fresh uniformly random mask and an error of standard deviation `sigma`
pub fn encrypt<const D: usize, const P: usize, F: PrimeField>(
    sk: &Vec<CyclotomicRing<D, F>>,
    msg: &[u64],
    sigma: f64,
) -> RLWE<CyclotomicRing<D, F>> {
    // sample random mask
    let a: Vec<CyclotomicRing<D, F>> = (0..K).map(|_| CyclotomicRing::get_random()).collect();

    let body = encrypt_with_mask::<D, P, F>(sk, &a, msg, sigma);

    RLWE { mask: a, body }
}

/// Computes the body of the encryption of `msg` under the given `mask`.
/// In the preprocessing setting the masks are public and fixed in the offline phase, and
/// the query consists of the bodies only. A mask must not be used twice with the same key.
pub fn encrypt_with_mask<const D: usize, const P: usize, F: PrimeField>(
    sk: &Vec<CyclotomicRing<D, F>>,
    mask: &[CyclotomicRing<D, F>],
    msg: &[u64],
    sigma: f64,
) -> CyclotomicRing<D, F> {
    // ensure message is in message space
    for m in msg {
        assert!(
            *m < P as u64,
            "Message value {} is too large for the given plaintext modulus {}",
            m,
            P
        );
    }

    // ensure the message is of the correct length
    assert!(
        msg.len() == D,
        "Message length {} does not match the cyclotomic ring degree {}",
        msg.len(),
        D
    );

    // compute body
    let b: CyclotomicRing<D, F> = mask.iter().zip(sk).map(|(ai, si)| ai.mul(&si)).sum();

    let delta: u64 = F::MODULUS.as_ref()[0] / P as u64;

    // sample error
    let normal = Normal::new(0.0, sigma).unwrap();

    let mut rng = get_rng();

    let mut mu_coeffs = Vec::<F>::with_capacity(D);
    for i in 0..D {
        let e = normal.sample(&mut rng).round() as i64;

        // the error is reduced modulo q, not modulo 2^64
        let e = if e >= 0 {
            F::from(e as u64)
        } else {
            -F::from(e.unsigned_abs())
        };

        mu_coeffs.push(F::from(delta * msg[i]) + e);
    }

    b.add(&CyclotomicRing::from_coeffs(&mu_coeffs))
}

pub fn rlwe_decrypt<const D: usize, const P: usize, F: PrimeField>(
    sk: &Vec<CyclotomicRing<D, F>>,
    c: &RLWE<CyclotomicRing<D, F>>,
) -> Vec<F> {
    let b: CyclotomicRing<D, F> = c.mask.iter().zip(sk).map(|(ai, si)| ai.mul(&si)).sum();

    let mu_star = c.body.sub(&b);

    let mut res = Vec::<F>::with_capacity(D);

    let q = F::MODULUS.as_ref()[0];

    for i in 0..D {
        // assumes the field is 64 bits
        let mu_star_coeff = u64::from_le_bytes(
            mu_star.coeffs[i].into_bigint().to_bytes_le()[..8]
                .try_into()
                .unwrap(),
        );

        // Standard BFV decoding: round(t * v / q) mod t
        // Uses u128 to avoid overflow: (2*t*v + q) / (2*q) mod t
        let p = P as u128;

        let decoded =
            (((2u128 * p * mu_star_coeff as u128 + q as u128) / (2u128 * q as u128)) % p) as u64;

        res.push(F::from(decoded));
    }

    res
}

impl<const D: usize, F: PrimeField> RLWE<CyclotomicRing<D, F>> {
    pub fn lift_to_polynomial_ring(&self) -> RLWE<PolynomialRing<D, F>> {
        let mask = self
            .mask
            .iter()
            .map(|elem| PolynomialRing::<D, F>::from_cyclotomic(elem))
            .collect::<Vec<_>>()
            .into_iter()
            .collect();

        let body = PolynomialRing::<D, F>::from_cyclotomic(&self.body);

        RLWE { mask, body }
    }

    // sample extracts the first coefficient of the RLWE ciphertext, which is sufficient for our purposes
    // because the first coefficient represents the result of the dot-product.
    pub fn sample_extract(&self) -> LWE<F> {
        let mut mask = Vec::<F>::with_capacity(D);
        mask.push(self.mask[0].coeffs[0]);

        for i in (1..D).rev() {
            mask.push(self.mask[0].coeffs[i].neg());
        }

        let body = self.body.coeffs[0];

        LWE { mask, body }
    }

    pub fn to_lwe(&self) -> LWE<F> {
        let mask = self.mask[0].coeffs.clone();

        let body = self.body.coeffs[0];

        LWE { mask, body }
    }
}

/// Decrypts one entry of an answer: `a_prime` holds the `D` mask coefficients output by the
/// server for one row of the database and `b_prime` the corresponding sample-extracted body.
pub fn decrypt_answer<const D: usize, const P: usize, F: PrimeField>(
    sk: &CyclotomicRing<D, F>,
    a_prime: &[F],
    b_prime: F,
) -> F {
    assert_eq!(a_prime.len(), D);

    // sample extraction of the constant coefficient
    let mut mask = Vec::<F>::with_capacity(D);
    mask.push(a_prime[0]);
    a_prime
        .iter()
        .skip(1)
        .rev()
        .for_each(|a_i| mask.push(-*a_i));

    let lwe = LWE {
        mask,
        body: b_prime,
    };

    lwe_decrypt::<D, P, F>(&sk.coeffs, &lwe)
}

pub fn lwe_decrypt<const D: usize, const P: usize, F: PrimeField>(sk: &Vec<F>, c: &LWE<F>) -> F {
    let b = c.mask.iter().zip(sk).map(|(ai, si)| ai.mul(si)).sum::<F>();

    let mu_star_f = c.body - b;

    let v = u64::from_le_bytes(
        mu_star_f.into_bigint().to_bytes_le()[..8]
            .try_into()
            .unwrap(),
    );

    // Standard BFV decoding: round(t * v / q) mod t
    let q: u64 = F::MODULUS.as_ref()[0];
    let t = P as u128;
    let num = 2u128 * t * v as u128 + q as u128;
    let den = 2u128 * q as u128;
    let decoded = ((num / den) % t) as u64;

    F::from(decoded)
}

impl<R: Ring> RLWE<R> {
    pub fn new(mask: Vec<R>, body: R) -> Self {
        assert_eq!(mask.len(), K);
        RLWE { mask, body }
    }

    pub fn zero() -> Self {
        RLWE {
            mask: vec![R::zero(); K],
            body: R::zero(),
        }
    }

    pub fn add_assign(&mut self, rhs: &RLWE<R>) {
        for (p1, p2) in self.mask.iter_mut().zip(&rhs.mask) {
            p1.add_assign(p2);
        }
        self.body.add_assign(&rhs.body);
    }

    pub fn mul_constant(&self, rhs: &R) -> RLWE<R> {
        let res_mask = self.mask.iter().map(|p| p.mul(rhs)).collect::<Vec<R>>();
        let res_body = self.body.mul(rhs);

        RLWE {
            mask: res_mask,
            body: res_body,
        }
    }

    pub fn get_ring_elements(&self) -> Vec<&R> {
        let mut elements = self.mask.iter().collect::<Vec<_>>();
        elements.push(&self.body);
        elements
    }

    pub fn get_ring_element(&self, index: usize) -> Option<&R> {
        if index < self.mask.len() {
            Some(&self.mask[index])
        } else if index == self.mask.len() {
            Some(&self.body)
        } else {
            None
        }
    }

    pub fn get_components(self) -> (Vec<R>, R) {
        (self.mask, self.body)
    }

    pub fn rank(&self) -> usize {
        self.mask.len()
    }
}

#[cfg(test)]
mod test {
    use crate::arith::{cyclotomic_ring::CyclotomicRing, field::Field64};

    use super::{SIGMA_STANDALONE, encrypt, lwe_decrypt, rlwe_decrypt};

    #[test]
    fn test_enc_dec() {
        const D: usize = 2;
        const P: usize = 16;

        let msg_enc = vec![2, 3];

        let sk = vec![CyclotomicRing::<D, Field64>::get_random_bin()];

        let c = encrypt::<D, P, Field64>(&sk, &msg_enc, SIGMA_STANDALONE);

        let msg_dec = rlwe_decrypt::<D, P, Field64>(&sk, &c);

        assert_eq!(
            msg_dec,
            vec![Field64::from(msg_enc[0]), Field64::from(msg_enc[1])]
        )
    }

    #[test]
    fn test_sample_extract() {
        const D: usize = 16;
        const P: usize = 16;

        let msg_enc = vec![2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7];

        let sk = vec![CyclotomicRing::<D, Field64>::get_random_bin()];

        let c = encrypt::<D, P, Field64>(&sk, &msg_enc, SIGMA_STANDALONE);

        let lwe_sample = c.sample_extract();

        assert_eq!(lwe_sample.mask[0], c.mask[0].coeffs[0]);
        assert_eq!(lwe_sample.body, c.body.coeffs[0]);
        let rlwe_pt = rlwe_decrypt::<D, P, Field64>(&sk, &c);
        let lwe_pt = lwe_decrypt::<D, P, Field64>(&sk[0].coeffs, &lwe_sample);
        assert_eq!(rlwe_pt[0], lwe_pt);
    }
}
