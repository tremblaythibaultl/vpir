use std::{
    collections::{HashMap, hash_map::Entry},
    ptr,
    sync::{Arc, OnceLock, RwLock},
};

use crate::{arith::ring::Ring, protocol::utils::tensor};

use ark_ff::{Field, PrimeField};
use tfhe_ntt::prime64::Plan;
use whir::poly_utils::coeffs;

use crate::arith::{
    cyclotomic_ring::CyclotomicRing,
    field::{Field7, Field7_2, Field64},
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

        let mut res = vec![F::ZERO; polynomial_size];
        for (i, coeff) in reordered.iter().enumerate() {
            res[i] = F::from(*coeff);
        }
        // println!("TFHE NTT FWD result: {:?}", res);
        res
    }

    fn inv<F: PrimeField>(crt: &[F]) -> Vec<F> {
        let polynomial_size = crt.len();
        let plan = Self::ntt_plan_64::<F>(polynomial_size);

        let mut poly_u64 = crt
            .iter()
            .map(|c| c.into_bigint().as_ref()[0])
            .collect::<Vec<u64>>();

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

    fn linear_tensor_fpr<F: Field>(chal: &[F], powers_of_omega: &Vec<Vec<F>>) -> Vec<F> {
        let d = 1 << chal.len() as u64;

        let mut tab = vec![F::ZERO; d as usize];
        tab[0] = F::ONE;

        for i in 0..chal.len() as usize {
            for j in (0..(1 << i)).rev() {
                let power_of_omega = powers_of_omega[i][j as usize];
                let old_val = tab[j as usize];
                tab[(j + (1 << i)) as usize] =
                    old_val * ((F::one() - chal[i]) - chal[i] * power_of_omega);
                tab[j as usize] = old_val * (F::one() - chal[i] + chal[i] * power_of_omega);
            }
        }
        let d_inv = F::from(d).inverse().unwrap();
        tab.iter_mut().for_each(|x| *x *= d_inv);

        tab
    }

    fn linear_f_tensor<F: Field>(chal: &[F], powers_of_omega: &Vec<Vec<F>>) -> Vec<F> {
        let d = 1 << chal.len();

        let mut tab = vec![F::ZERO; d as usize];
        tab[0] = F::ONE;

        for i in 0..chal.len() as usize {
            for j in (0..(1 << i)).rev() {
                let power_of_omega = powers_of_omega[i][j as usize];

                tab[(j + (1 << i)) as usize] =
                    tab[j as usize] * ((F::one() - chal[i]) - chal[i] * power_of_omega);
                tab[j as usize] = tab[j as usize] * (F::one() - chal[i] + chal[i] * power_of_omega);
            }
        }

        tab
    }
}

#[test]
fn test_linear_ntts() {
    type F = Field64;
    let rho = vec![
        F::from(3u64),
        F::from(4u64),
        F::from(5u64),
        F::from(6u64),
        F::from(7u64),
        F::from(8u64),
        F::from(9u64),
        F::from(11u64),
        F::from(12u64),
        F::from(14u64),
    ];

    let d = 1024;

    let tensor_rho = tensor(&rho);

    // These are the primitive 2d-th roots of unity that match the ones used by tfhe-ntt
    // For p = 2^64 - 2^32 + 1 (Goldilocks prime)
    let log_d = rho.len();
    let omega = match log_d {
        4 => F::from(64_u64),                    // d=16
        5 => F::from(8_u64),                     // d=32
        6 => F::from(2198989700608_u64),         // d=64
        10 => F::from(8816101479115663336_u64),  // d=1024
        11 => F::from(10974926054405199669_u64), // d=2048
        12 => F::from(1206500561358145487_u64),  // d=4096
        _ => panic!("Unsupported dimension log_d={}", log_d),
    };

    // the powers of omega are precomputed for efficiency

    let mut powers_of_omega_1 = Vec::<Vec<F>>::with_capacity(log_d);
    for i in 0..log_d {
        let layer_root = omega.pow([d / (1 << (i + 1))]);
        let mut layer_powers = vec![F::from(0u64); 1 << i];
        for j in (0..(1 << i)).rev() {
            layer_powers[j as usize] = layer_root.inverse().unwrap().pow([2 * j + 1]);
        }
        powers_of_omega_1.push(layer_powers);
    }

    let a = TfheBasedNtt::linear_tensor_fpr(&rho, &powers_of_omega_1);

    let scaled_tensor_rho = tensor_rho
        .iter()
        .map(|&x| x * F::from(d).inverse().unwrap())
        .collect::<Vec<F>>();

    let mut fwd_scaled_tensor_rho = TfheBasedNtt::fwd_over_field(&scaled_tensor_rho);
    fwd_scaled_tensor_rho.reverse();

    assert_eq!(a, fwd_scaled_tensor_rho);

    let mut powers_of_omega_2 = Vec::<Vec<F>>::with_capacity(log_d);
    for i in 0..log_d {
        let layer_root = omega.pow([d / (1 << (i + 1))]);
        let mut layer_powers = vec![F::from(0u64); 1 << i];
        for j in (0..(1 << i)).rev() {
            layer_powers[j as usize] = layer_root.pow([2 * j + 1]);
        }
        powers_of_omega_2.push(layer_powers);
    }

    let b = TfheBasedNtt::linear_f_tensor(&rho, &powers_of_omega_2);
    let fwd_tensor_rho = TfheBasedNtt::fwd_over_field(&tensor_rho);

    assert_eq!(b, fwd_tensor_rho);
}

#[test]
fn test_tfhe_ntt_omega() {
    type F = Field64;

    for log_d in [4_usize, 5, 6, 10, 11, 12] {
        let d = 1 << log_d;

        let mut poly = vec![F::from(0_u64); d];
        poly[1] = F::from(1_u64);

        let ntt_result = TfheBasedNtt::fwd::<F>(&poly);

        println!("\nd = {} (log_d = {}):", d, log_d);
        println!("  Inferred omega (2d-th root): {:?}", ntt_result[0]);
    }
}
