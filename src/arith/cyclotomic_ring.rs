use std::{iter::Sum, marker::PhantomData, ptr};

use ark_ff::{Field, PrimeField};
use ark_serialize::SerializationError;
use ark_std::rand::Rng;

use crate::{
    arith::ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
    rand::get_rng,
};

use super::ring::Ring;

// At what point we start using NTT for multiplication.
const NTT_CUTOFF: usize = 2;

/// Represents an element of F\[X\]/(X^N + 1).
#[derive(Clone, Debug)]
pub struct CyclotomicRing<const D: usize, F: PrimeField, N: Ntt + Clone + Default = TfheBasedNtt> {
    pub coeffs: Vec<F>,
    _ntt: PhantomData<N>,
}

impl<const D: usize, F: PrimeField, N: Ntt + Clone + Default> CyclotomicRing<D, F, N> {
    pub fn from_coeffs(coeffs: &[F]) -> Self {
        assert!(
            coeffs.len() == D,
            "Coefficient vector must have length equal to the degree of the cyclotomic ring"
        );

        Self {
            coeffs: coeffs.to_vec(),
            _ntt: PhantomData,
        }
    }

    pub fn add_constant(&self, constant: F) -> Self {
        let mut res: Self = self.clone();
        res.coeffs[0] = res.coeffs[0] + constant;
        res
    }

    pub fn add_constant_assign(&mut self, constant: F) {
        self.coeffs[0] = self.coeffs[0] + constant;
    }

    /// Multiplies the residue polynomial by X^{exponent} = X^{2N + exponent}.
    /// `exponent` is assumed to be reduced modulo 2N.
    pub fn multiply_by_monomial(&self, exponent: usize) -> Self {
        let mut rotated_coeffs = Vec::<F>::with_capacity(D);

        let reverse = exponent >= D;
        let exponent = exponent % D;

        for i in 0..D {
            rotated_coeffs.push({
                if i < exponent {
                    if reverse {
                        self.coeffs[i + D - exponent]
                    } else {
                        -self.coeffs[i + D - exponent]
                    }
                } else if reverse {
                    -self.coeffs[i - exponent]
                } else {
                    self.coeffs[i - exponent]
                }
            })
        }

        Self {
            coeffs: rotated_coeffs,
            _ntt: PhantomData,
        }
    }

    pub fn get_random() -> Self {
        let mut rng = get_rng();

        let coeffs = (0..D).map(|_| F::rand(&mut rng)).collect();

        Self {
            coeffs,
            _ntt: PhantomData,
        }
    }

    pub fn get_random_bin() -> Self {
        let mut rng = get_rng();

        let coeffs = (0..D).map(|_| F::from(rng.gen_range(0..=1))).collect();

        Self {
            coeffs,
            _ntt: PhantomData,
        }
    }

    pub fn basic_mul(&self, rhs: &Self) -> Self {
        let mut coeffs = Vec::<F>::with_capacity(D);
        for i in 0..D {
            let mut coeff = F::ZERO;
            for j in 0..i + 1 {
                coeff = coeff + (self.coeffs[j] * rhs.coeffs[i - j]);
            }
            for j in i + 1..D {
                coeff = coeff - (self.coeffs[j] * rhs.coeffs[D - j + i]);
            }
            coeffs.push(coeff);
        }
        Self {
            coeffs,
            _ntt: PhantomData,
        }
    }

    pub fn ntt_mul(&self, rhs: &Self) -> Self {
        Self {
            coeffs: N::mul::<F>(&self.coeffs, &rhs.coeffs),
            _ntt: PhantomData,
        }
    }

    // in bit reversed order
    pub fn ntt_fwd(&self) -> Vec<F> {
        N::fwd::<F>(&self.coeffs)
    }

    pub fn ntt_inv(crt: &[F]) -> Self {
        Self {
            coeffs: N::inv::<F>(crt),
            _ntt: PhantomData,
        }
    }

    pub fn serialize(&self, bytes: &mut Vec<u8>) -> Result<(), SerializationError> {
        for coeff in &self.coeffs {
            coeff.serialize_uncompressed(&mut *bytes)?;
        }
        Ok(())
    }
}

impl<const D: usize, F: PrimeField, N: Ntt + Clone + Default> Default for CyclotomicRing<D, F, N> {
    fn default() -> Self {
        Self {
            coeffs: vec![F::ZERO; D],
            _ntt: PhantomData,
        }
    }
}

impl<const D: usize, F: PrimeField> Sum for CyclotomicRing<D, F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(CyclotomicRing::default(), |sum, summand| sum.add(&summand))
    }
}

impl<const D: usize, F: PrimeField> Ring for CyclotomicRing<D, F> {
    const DEGREE: usize = D;
    type BaseField = F;

    fn add(&self, rhs: &CyclotomicRing<D, F>) -> Self {
        let mut res = Self::default();
        for i in 0..D {
            res.coeffs[i] = self.coeffs[i] + rhs.coeffs[i];
        }
        res
    }

    fn add_assign(&mut self, rhs: &CyclotomicRing<D, F>) {
        for i in 0..D {
            self.coeffs[i] = self.coeffs[i] + rhs.coeffs[i];
        }
    }

    fn sub(&self, rhs: &CyclotomicRing<D, F>) -> Self {
        let mut res = Self::default();
        for i in 0..D {
            res.coeffs[i] = self.coeffs[i] - rhs.coeffs[i];
        }
        res
    }

    fn sub_assign(&mut self, rhs: &CyclotomicRing<D, F>) {
        for i in 0..D {
            self.coeffs[i] = self.coeffs[i] - rhs.coeffs[i];
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        if D <= NTT_CUTOFF {
            return self.basic_mul(rhs);
        }
        self.ntt_mul(rhs)
    }

    fn zero() -> Self {
        Self::default()
    }

    fn one() -> Self {
        let mut coeffs = vec![F::ZERO; D];
        coeffs[0] = F::ONE;
        Self {
            coeffs,
            _ntt: PhantomData,
        }
    }

    fn is_zero(&self) -> bool {
        self.coeffs.iter().all(|&c| c.is_zero())
    }

    fn neg(&self) -> Self {
        let coeffs = self.coeffs.iter().map(|&c| c.neg()).collect();
        Self {
            coeffs,
            _ntt: PhantomData,
        }
    }

    fn scalar_mul(&self, scalar: F) -> Self {
        let coeffs = self.coeffs.iter().map(|&c| c * scalar).collect();
        Self {
            coeffs,
            _ntt: PhantomData,
        }
    }

    fn random() -> Self {
        Self::get_random()
    }
}

#[cfg(test)]
mod test {
    use std::marker::PhantomData;

    use crate::arith::{
        cyclotomic_ring::{CyclotomicRing, NTT_CUTOFF},
        field::{Field7, Field7_2, Field64},
        ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
        ring::Ring,
    };
    use ark_ff::{AdditiveGroup, Field};
    use rand::{Rng, rng};
    use sha3::digest::typenum::assert_type;

    #[test]
    /// Tests that the monomial multiplication is coherent with multiplication.
    fn test_monomial_mult() {
        for _ in 0..100 {
            const D: usize = 2;
            let mut monomial_coeffs = vec![Field64::ZERO; D];
            let monomial_non_null_term = rng().random_range(0..2 * D);

            if monomial_non_null_term < D {
                monomial_coeffs[monomial_non_null_term] = Field64::ONE;
            } else {
                monomial_coeffs[monomial_non_null_term % D] = -Field64::ONE;
            }

            let monomial = CyclotomicRing::<D, Field64> {
                coeffs: monomial_coeffs,
                _ntt: PhantomData,
            };

            let polynomial = CyclotomicRing::get_random();

            let res_mul = polynomial.mul(&monomial);
            let res_monomial_mul = polynomial.multiply_by_monomial(monomial_non_null_term);

            assert_eq!(res_mul.coeffs, res_monomial_mul.coeffs);
        }
    }

    #[test]
    fn test_basic_mul() {
        const D: usize = 4;
        let lhs = CyclotomicRing::<D, Field64>::from_coeffs(&[
            Field64::from(1u64),
            Field64::from(2u64),
            Field64::from(0u64),
            Field64::from(3u64),
        ]);

        let rhs = CyclotomicRing::<D, Field64>::from_coeffs(&[
            Field64::from(0u64),
            Field64::from(1u64),
            Field64::from(9u64),
            Field64::from(0u64),
        ]);

        let res = lhs.basic_mul(&rhs);
        assert_eq!(
            res.coeffs,
            vec![
                Field64::from(18446744069414584318u64),
                Field64::from(18446744069414584295u64),
                Field64::from(11u64),
                Field64::from(18u64)
            ]
        );
    }

    #[test]
    fn test_ntt_mul() {
        const D: usize = NTT_CUTOFF * 8;
        let lhs = CyclotomicRing::<D, Field64>::get_random();
        let rhs = CyclotomicRing::<D, Field64>::get_random();

        let basic_res = lhs.basic_mul(&rhs);
        let ntt_res = lhs.ntt_mul(&rhs);
        assert_eq!(basic_res.coeffs, ntt_res.coeffs);
    }

    #[test]
    fn test_ntt_mul_small() {
        const D: usize = 16;

        let mut coeffs = vec![
            Field7::from(94u64),
            Field7::from(31u64),
            Field7::from(8u64),
            Field7::from(40u64),
            Field7::from(7u64),
            Field7::from(7u64),
            Field7::from(29u64),
            Field7::from(73u64),
            Field7::from(96u64),
            Field7::from(88u64),
            Field7::from(17u64),
            Field7::from(81u64),
            Field7::from(76u64),
            Field7::from(23u64),
            Field7::from(1u64),
            Field7::from(35u64),
        ];

        println!("Coeffs: {:?}\n", coeffs);

        let elt = CyclotomicRing::<D, Field7>::from_coeffs(&coeffs);
        let crt = elt.ntt_fwd();
        println!("NTT coeffs: {:?}\n", crt);
        let inv = TfheBasedNtt::inv::<Field7>(&crt);
        println!("Inv NTT coeffs: {:?}\n", inv);

        // let mut conj_coeffs = vec![coeffs[0]];
        // conj_coeffs.append(
        //     &mut coeffs[1..]
        //         .iter()
        //         .rev()
        //         .map(|c| c.neg())
        //         .collect::<Vec<Field7>>(),
        // );

        // println!("conj coeffs: {:?}\n", &conj_coeffs);

        // let conj_elt = CyclotomicRing::<D, Field7>::from_coeffs(&conj_coeffs);
        // let conj_crt = conj_elt.ntt_fwd();
        // println!("NTT conj coeffs: {:?}\n", conj_crt);
    }

    #[test]
    fn test_mul_via_ntt() {
        const D: usize = NTT_CUTOFF * 8;
        let lhs = CyclotomicRing::<D, Field64>::get_random();
        let rhs = CyclotomicRing::<D, Field64>::get_random();

        let basic_res = lhs.basic_mul(&rhs);
        let mul_res = lhs.mul(&rhs);
        assert_eq!(basic_res.coeffs, mul_res.coeffs);
    }

    #[test]
    fn test_mul_via_basic() {
        const D: usize = NTT_CUTOFF / 2;
        let lhs = CyclotomicRing::<D, Field64>::get_random();
        let rhs = CyclotomicRing::<D, Field64>::get_random();

        let basic_res = lhs.basic_mul(&rhs);
        let mul_res = lhs.mul(&rhs);
        assert_eq!(basic_res.coeffs, mul_res.coeffs);
    }

    // Since the ring over Fp splits fully, the NTT for the ring over Fp^2
    // can be computed by performing two NTTs on the ring over Fp.
    #[test]
    fn test_ntt_fwd_over_quadratic_extension() {
        const D: usize = NTT_CUTOFF * 8;

        let coeffs_1 = (1..=D)
            .map(|i| Field7::from(i as u64))
            .collect::<Vec<Field7>>();

        let elt1 = CyclotomicRing::<D, Field7>::from_coeffs(&coeffs_1);
        let crt1 = elt1.ntt_fwd();

        let coeffs_2 = (1..=D)
            .map(|i| Field7::from((i + 1) as u64))
            .collect::<Vec<Field7>>();

        let elt2 = CyclotomicRing::<D, Field7>::from_coeffs(&coeffs_2);
        let crt2 = elt2.ntt_fwd();

        let coeffs_ext_field = coeffs_1
            .into_iter()
            .zip(coeffs_2.into_iter())
            .map(|(c1, c2)| {
                let mut elts = Vec::with_capacity(2);
                elts.push(c1);
                elts.push(c2);
                Field7_2::from_base_prime_field_elems(elts.into_iter()).unwrap()
            })
            .collect::<Vec<Field7_2>>();

        let fwd_ntt_ext_field =
            TfheBasedNtt::fwd_over_extension_field::<Field7_2>(&coeffs_ext_field);

        let expected_ext_field = crt1
            .into_iter()
            .zip(crt2.into_iter())
            .map(|(c1, c2)| Field7_2::from_base_prime_field_elems([c1, c2]).unwrap())
            .collect::<Vec<Field7_2>>();

        assert_eq!(fwd_ntt_ext_field, expected_ext_field);
    }

    // Since the ring over Fp splits fully, the NTT for the ring over Fp^2
    // can be computed by performing two NTTs on the ring over Fp.
    #[test]
    fn test_ntt_inv_over_quadratic_extension() {
        const D: usize = NTT_CUTOFF * 8;

        let coeffs_1 = (1..=D)
            .map(|i| Field7::from(i as u64))
            .collect::<Vec<Field7>>();

        let elt1 = CyclotomicRing::<D, Field7>::from_coeffs(&coeffs_1);
        let crt1 = elt1.ntt_fwd();

        let coeffs_2 = (1..=D)
            .map(|i| Field7::from((i + 1) as u64))
            .collect::<Vec<Field7>>();

        let elt2 = CyclotomicRing::<D, Field7>::from_coeffs(&coeffs_2);
        let crt2 = elt2.ntt_fwd();

        let crt_ext_field = crt1
            .iter()
            .zip(crt2.iter())
            .map(|(c1, c2)| {
                let mut elts = Vec::with_capacity(2);
                elts.push(*c1);
                elts.push(*c2);
                Field7_2::from_base_prime_field_elems(elts.into_iter()).unwrap()
            })
            .collect::<Vec<Field7_2>>();

        let inv_ntt_ext_field = TfheBasedNtt::inv_over_extension_field::<Field7_2>(&crt_ext_field);

        let expected_ext_field = coeffs_1
            .into_iter()
            .zip(coeffs_2.into_iter())
            .map(|(c1, c2)| Field7_2::from_base_prime_field_elems([c1, c2]).unwrap())
            .collect::<Vec<Field7_2>>();

        assert_eq!(inv_ntt_ext_field, expected_ext_field);
    }
}
