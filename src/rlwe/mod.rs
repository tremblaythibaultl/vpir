use crate::arith::polynomial_ring::PolynomialRing;
use crate::arith::ring::Ring;
use crate::{arith::cyclotomic_ring::CyclotomicRing, rand::get_rng};
use ark_ff::{BigInteger, PrimeField};
use rand_distr::{Distribution, Normal};

// RLWE rank
pub const K: usize = 1;
// Noise standard deviation. Without a feature: the original 2^33 (100-bit set of the eprint).
// Paper parameter sets (Table 6, 128-bit security, 2^-64 failure per coefficient):
//   d10: Round 1 at b=2, d=2^10, sigma = 2^40.8
//   d11: Round 1 at b>=3, d=2^11, sigma = sigma_max(b=3) = 2^37.8 (any b in 3..8 fits at this d)
//   d12: Round 2, d=2^12, p=2^24, sigma = 3.2 (2^1.7)
pub const SIGMA: f64 = if cfg!(feature = "d10") {
    1.9143609338e12 // 2^40.8
} else if cfg!(feature = "d11") {
    2.3929511673e11 // 2^37.8
} else if cfg!(feature = "d12") {
    3.2 // 2^1.7, the minimal width: with p = 2^24 the Round-2 ceiling 64 - log2(2r) - log2(m)/2 - 48 stays above it up to m = 2^20
} else {
    8589934592.0 // 2^33
};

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

// Performs encryption
pub fn encrypt<const D: usize, const P: usize, F: PrimeField>(
    sk: &Vec<CyclotomicRing<D, F>>,
    msg: &[u64],
) -> RLWE<CyclotomicRing<D, F>> {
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

    // sample random mask
    let a: Vec<CyclotomicRing<D, F>> = (0..K).map(|_| CyclotomicRing::get_random()).collect();

    // compute body
    let b: CyclotomicRing<D, F> = a.iter().zip(sk).map(|(ai, si)| ai.mul(&si)).sum();

    let delta: u64 = F::MODULUS.as_ref()[0] / P as u64;

    // sample error
    let normal = Normal::new(0.0, SIGMA).unwrap();

    let mut rng = get_rng();

    let mut mu_coeffs = Vec::<F>::with_capacity(D);
    for i in 0..D {
        let e = normal.sample(&mut rng).round() as i64;

        let mu = (delta as u128 * msg[i] as u128) as u64;
        // Add the signed error in the field. (Adding it modulo 2^64 encodes a negative e as
        // 2^64 - |e|, which reduces to 2^32 - 1 - |e| mod q and injects a spurious +2^32.)
        let mu_f = if e >= 0 {
            F::from(mu) + F::from(e as u64)
        } else {
            F::from(mu) - F::from(e.unsigned_abs())
        };
        mu_coeffs.push(mu_f);
    }

    RLWE {
        mask: a,
        body: b.add(&CyclotomicRing::from_coeffs(&mu_coeffs)),
    }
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

    use super::{encrypt, lwe_decrypt, rlwe_decrypt};

    #[test]
    fn test_enc_dec() {
        const D: usize = 2;
        const P: usize = 16;

        let msg_enc = vec![2, 3];

        let sk = vec![CyclotomicRing::<D, Field64>::get_random_bin()];

        let c = encrypt::<D, P, Field64>(&sk, &msg_enc);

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

        let c = encrypt::<D, P, Field64>(&sk, &msg_enc);

        let lwe_sample = c.sample_extract();

        assert_eq!(lwe_sample.mask[0], c.mask[0].coeffs[0]);
        assert_eq!(lwe_sample.body, c.body.coeffs[0]);
        let rlwe_pt = rlwe_decrypt::<D, P, Field64>(&sk, &c);
        let lwe_pt = lwe_decrypt::<D, P, Field64>(&sk[0].coeffs, &lwe_sample);
        assert_eq!(rlwe_pt[0], lwe_pt);
    }
}
