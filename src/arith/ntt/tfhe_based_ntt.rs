use std::{
    collections::{HashMap, hash_map::Entry},
    ptr,
    sync::{Arc, OnceLock, RwLock},
};

use ark_ff::{Field, PrimeField};
use tfhe_ntt::prime64::Plan;
use whir::poly_utils::coeffs;

use crate::arith::{
    cyclotomic_ring::CyclotomicRing,
    field::{Field7, Field7_2},
    ntt::ntt::Ntt,
};

// Inspired by https://github.com/zama-ai/tfhe-rs/blob/5fa8cc8563cfd87fba4ad1a0421df648c7cfeb82/tfhe/src/core_crypto/commons/math/ntt/ntt64.rs
// Key is (D, modulus).
type PlanMap = RwLock<HashMap<(usize, u64), Arc<OnceLock<Arc<Plan>>>>>;
static PLANS: OnceLock<PlanMap> = OnceLock::new();
fn plans() -> &'static PlanMap {
    PLANS.get_or_init(|| RwLock::new(HashMap::new()))
}

#[derive(Clone, Debug, Default)]
pub struct TfheBasedNtt;

impl TfheBasedNtt {
    // Gets a static plan for the 64 bit NTT. If the polynomial size or the prime modulus are not suitable, it panics.
    fn ntt_plan_64<F: PrimeField>(polynomial_size: usize) -> Arc<Plan> {
        assert_eq!(F::MODULUS.as_ref().len(), 1, "Modulus must fit in 64 bits.");
        let modulus = F::MODULUS.as_ref()[0];
        let global_plans = plans();
        let get_plan = || {
            let plans = global_plans.read().unwrap();
            let plan = plans.get(&(polynomial_size, modulus)).cloned();
            drop(plans);
            plan.map(|p| {
                p.get_or_init(|| {
                    Arc::new(
                        Plan::try_new(polynomial_size, modulus)
                            .expect("Failed to create tfhe-ntt plan"),
                    )
                })
                .clone()
            })
        };

        if let Some(plan) = get_plan() {
            return plan;
        }

        // Could not find a plan of the given size, we lock the map again and try to insert it.
        let mut plans = global_plans.write().unwrap();
        if let Entry::Vacant(v) = plans.entry((polynomial_size, modulus)) {
            v.insert(Arc::new(OnceLock::new()));
        }

        drop(plans);
        get_plan().unwrap()
    }
}

impl Ntt for TfheBasedNtt {
    fn mul<F: PrimeField>(lhs: &[F], rhs: &[F]) -> Vec<F> {
        assert_eq!(
            lhs.len(),
            rhs.len(),
            "NTT multiplication requires equal sized inputs."
        );
        let polynomial_size = lhs.len();
        let plan = Self::ntt_plan_64::<F>(polynomial_size);
        // From https://github.com/zama-ai/tfhe-rs/blob/main/tfhe-ntt/examples/mul_poly_prime.rs
        // Converting to u64 should be safe as we assume that the modulus fits in 64 bits and that's checked at NTT plan creation.
        let mut lhs_u64 = lhs
            .iter()
            .map(|c| c.into_bigint().as_ref()[0])
            .collect::<Vec<_>>();
        let mut rhs_u64 = rhs
            .iter()
            .map(|c| c.into_bigint().as_ref()[0])
            .collect::<Vec<_>>();
        plan.fwd(&mut lhs_u64);
        plan.fwd(&mut rhs_u64);
        plan.mul_assign_normalize(&mut lhs_u64, &rhs_u64);
        plan.inv(&mut lhs_u64);
        lhs_u64.iter().map(|&x| F::from(x)).collect::<Vec<_>>()
    }

    fn fwd<F: PrimeField>(poly: &[F]) -> Vec<F> {
        let polynomial_size = poly.len();
        let plan = Self::ntt_plan_64::<F>(polynomial_size);
        let mut poly_u64 = poly
            .iter()
            .map(|c| c.into_bigint().as_ref()[0])
            .collect::<Vec<_>>();
        plan.fwd(&mut poly_u64);

        let mut reordered = vec![0u64; polynomial_size];
        for i in 0..polynomial_size {
            reordered[i.reverse_bits() as usize
                >> (usize::BITS as usize - polynomial_size.ilog2() as usize)] = poly_u64[i];
        }

        let (first, second) = reordered.split_at_mut(polynomial_size / 2);

        let p1: *mut [u64] = first;
        let p2: *mut [u64] = second;
        unsafe {
            let p1_fixed = p1 as *mut [u64; 8];
            let p2_fixed = p2 as *mut [u64; 8];
            ptr::swap(p1_fixed, p2_fixed);
        }

        reordered.reverse();

        let mut res = vec![F::ZERO; polynomial_size];
        for (i, coeff) in reordered.iter().enumerate() {
            res[i] = F::from(*coeff);
        }
        res
    }

    fn inv<F: PrimeField>(crt: &[F]) -> Vec<F> {
        let polynomial_size = crt.len();
        let plan = Self::ntt_plan_64::<F>(polynomial_size);

        let mut poly_u64 = crt
            .iter()
            .map(|c| c.into_bigint().as_ref()[0])
            .collect::<Vec<u64>>();

        poly_u64.reverse();

        let (first, second) = poly_u64.split_at_mut(polynomial_size / 2);

        let p1: *mut [u64] = first;
        let p2: *mut [u64] = second;
        unsafe {
            let p1_fixed = p1 as *mut [u64; 8];
            let p2_fixed = p2 as *mut [u64; 8];
            ptr::swap(p1_fixed, p2_fixed);
        }

        let mut reordered = vec![0u64; polynomial_size];

        for i in 0..polynomial_size {
            reordered[i.reverse_bits() as usize
                >> (usize::BITS as usize - polynomial_size.ilog2() as usize)] = poly_u64[i];
        }
        plan.inv(&mut reordered);

        let res = reordered
            .iter()
            // tfhe-ntt inverse returns the ntt without normalization, so we need to multiply by D^-1
            .map(|&c| F::from(c) * F::from(crt.len() as u64).inverse().unwrap())
            .collect::<Vec<F>>();

        res
    }

    fn fwd_over_field<F: Field>(crt: &[F]) -> Vec<F> {
        if F::extension_degree() == 2 {
            return Self::fwd_over_extension_field::<F>(crt);
        }
        assert_eq!(
            F::extension_degree(),
            1,
            "NTT fwd only implemented for degree 1 extensions."
        );

        let polynomial_size = crt.len();
        let mut poly_bpf = Vec::<F::BasePrimeField>::with_capacity(polynomial_size);
        for c in crt.iter() {
            let bpf_elts = c
                .to_base_prime_field_elements()
                .collect::<Vec<F::BasePrimeField>>();
            poly_bpf.push(bpf_elts[0]);
        }
        let poly_bpf_fwd = Self::fwd(&mut poly_bpf);
        let res_over_f = poly_bpf_fwd
            .iter()
            .map(|&c| F::from_base_prime_field_elems([c]).unwrap())
            .collect::<Vec<F>>();

        res_over_f
    }

    fn inv_over_field<F: Field>(crt: &[F]) -> Vec<F> {
        if F::extension_degree() == 2 {
            return Self::inv_over_extension_field::<F>(crt);
        }
        assert_eq!(
            F::extension_degree(),
            1,
            "NTT inverse only implemented for degree 1 extensions."
        );

        let polynomial_size = crt.len();
        let mut poly_bpf = Vec::<F::BasePrimeField>::with_capacity(polynomial_size);
        for c in crt.iter() {
            let bpf_elts = c
                .to_base_prime_field_elements()
                .collect::<Vec<F::BasePrimeField>>();
            poly_bpf.push(bpf_elts[0]);
        }
        let poly_bpf_inv = Self::inv(&mut poly_bpf);
        let res_over_f = poly_bpf_inv
            .iter()
            .map(|&c| F::from_base_prime_field_elems([c]).unwrap())
            .collect::<Vec<F>>();

        res_over_f
    }

    fn fwd_over_extension_field<F: Field>(poly: &[F]) -> Vec<F> {
        assert_eq!(
            F::extension_degree(),
            2,
            "NTT forward only implemented for quadratic extensions."
        );
        // assumes the ring fully splits over Fp, i.e. all roots of unity are in the base prime field.

        let polynomial_size = poly.len();
        let mut poly_bpf_1 = Vec::<F::BasePrimeField>::with_capacity(polynomial_size);
        let mut poly_bpf_2 = Vec::<F::BasePrimeField>::with_capacity(polynomial_size);
        for c in poly.iter() {
            let bpf_elts = c
                .to_base_prime_field_elements()
                .collect::<Vec<F::BasePrimeField>>();
            poly_bpf_1.push(bpf_elts[0]);
            poly_bpf_2.push(bpf_elts[1]);
        }
        let poly_bpf_1_fwd = Self::fwd(&mut poly_bpf_1);
        let poly_bpf_2_fwd = Self::fwd(&mut poly_bpf_2);
        let res_over_f = poly_bpf_1_fwd
            .iter()
            .zip(poly_bpf_2_fwd.iter())
            .map(|(&c1, &c2)| F::from_base_prime_field_elems([c1, c2]).unwrap())
            .collect::<Vec<F>>();

        res_over_f
    }

    fn inv_over_extension_field<F: Field>(crt: &[F]) -> Vec<F> {
        assert_eq!(
            F::extension_degree(),
            2,
            "NTT inverse only implemented for quadratic extensions."
        );
        // assumes the ring fully splits over Fp, i.e. all roots of unity are in the base prime field.

        let polynomial_size = crt.len();
        let mut poly_bpf_1 = Vec::<F::BasePrimeField>::with_capacity(polynomial_size);
        let mut poly_bpf_2 = Vec::<F::BasePrimeField>::with_capacity(polynomial_size);
        for c in crt.iter() {
            let bpf_elts = c
                .to_base_prime_field_elements()
                .collect::<Vec<F::BasePrimeField>>();
            poly_bpf_1.push(bpf_elts[0]);
            poly_bpf_2.push(bpf_elts[1]);
        }
        let poly_bpf_1_inv = Self::inv(&mut poly_bpf_1);
        let poly_bpf_2_inv = Self::inv(&mut poly_bpf_2);
        let res_over_f = poly_bpf_1_inv
            .iter()
            .zip(poly_bpf_2_inv.iter())
            .map(|(&c1, &c2)| F::from_base_prime_field_elems([c1, c2]).unwrap())
            .collect::<Vec<F>>();

        res_over_f
    }
}
