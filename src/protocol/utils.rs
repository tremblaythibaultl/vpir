use ark_ff::Field;

use crate::{
    arith::{
        field::{Field7, Field64},
        ntt::{ntt::Ntt, tfhe_based_ntt::TfheBasedNtt},
    },
    protocol::sumcheck::multilinear::MultilinearPolynomial,
};

pub fn build_eq_poly<F: Field>(r: &[F], buf: &mut Vec<F>) {
    if r.len() == 1 {
        buf.push(F::one() - r[0]);
        buf.push(r[0]);
    } else {
        build_eq_poly(&r[1..], buf);

        let mut res = vec![F::zero(); buf.len() << 1];
        res.iter_mut().enumerate().for_each(|(i, val)| {
            let bi = buf[i >> 1];
            let tmp = r[0] * bi;
            if i & 1 == 0 {
                *val = bi - tmp;
            } else {
                *val = tmp;
            }
        });
        *buf = res;
    }
}

// Computes the sum over the boolean hypercube of the product of a vector of MLEs
pub fn sum_over_boolean_hypercube<F: Field>(mles: &[MultilinearPolynomial<F>]) -> F {
    let len = mles[0].evals().len();

    // Check all MLEs have the same length
    for mle in mles.iter() {
        assert_eq!(mle.evals().len(), len);
    }

    let mut sum = F::ZERO;

    for i in 0..len {
        let prod: F = mles.iter().map(|mle| mle.evals()[i]).product();
        sum += prod;
    }

    sum
}

// Computes the tensor product: for r = [r_0, r_1, ...], returns
// [(1-r_0)(1-r_1)..., (1-r_0)(1-r_1)...r_n, ..., r_0*r_1*...*r_n]
// Result has length 2^n where n = r.len()
pub fn tensor<F: Field>(r: &[F]) -> Vec<F> {
    if r.is_empty() {
        return vec![F::one()];
    }

    let n = r.len();
    let size = 1 << n; // 2^n
    let mut result = vec![F::one(); size];

    for (j, rj) in r.iter().enumerate() {
        let stride = 1 << (n - 1 - j);
        for i in 0..size {
            if (i / stride) & 1 == 0 {
                result[i] *= F::one() - rj;
            } else {
                result[i] *= *rj;
            }
        }
    }

    result
}

pub fn compute_f_mle_partial_eval<const D: usize, F: Field>(
    sigma_inner: &[F],
) -> MultilinearPolynomial<F> {
    let log_d = D.ilog2() as usize;
    let omega: F = F::from(get_omega_u64(log_d));

    let mut powers_of_omega = Vec::<Vec<F>>::with_capacity(log_d);
    for i in 0..log_d {
        let layer_root = omega.pow([(D as u64) >> (i + 1)]);
        let mut layer_powers = vec![F::ZERO; 1 << i];
        for j in (0..(1usize << i)).rev() {
            layer_powers[j] = layer_root.pow([2 * j as u64 + 1]);
        }
        powers_of_omega.push(layer_powers);
    }

    let mle_evals = TfheBasedNtt::linear_f_tensor(sigma_inner, &powers_of_omega);
    MultilinearPolynomial::new(mle_evals, log_d)
}

pub fn compute_fpr_mle_partial_eval<const D: usize, F: Field>(
    rho_inner: &[F],
) -> MultilinearPolynomial<F> {
    let log_d = D.ilog2() as usize;
    let omega: F = F::from(get_omega_u64(log_d));

    let mut powers_of_omega = Vec::<Vec<F>>::with_capacity(log_d);
    for i in 0..log_d {
        let layer_root = omega.pow([(D as u64) >> (i + 1)]);
        let layer_root_inv = layer_root.inverse().unwrap();
        let mut layer_powers = vec![F::ZERO; 1 << i];
        for j in (0..(1usize << i)).rev() {
            layer_powers[j] = layer_root_inv.pow([2 * j as u64 + 1]);
        }
        powers_of_omega.push(layer_powers);
    }

    let mle_evals = TfheBasedNtt::linear_tensor_fpr(rho_inner, &powers_of_omega);
    MultilinearPolynomial::new(mle_evals, log_d)
}

// returns the raw u64 value of the primitive 2d-th root of unity used by tfhe-ntt.
// see `tfhe_based_ntt::test_tfhe_ntt_omega()` for how these were computed.
pub fn get_omega_u64(log_d: usize) -> u64 {
    match log_d {
        4 => 64_u64,                    // d=16
        5 => 8_u64,                     // d=32
        6 => 2198989700608_u64,         // d=64
        10 => 8816101479115663336_u64,  // d=1024
        11 => 10974926054405199669_u64, // d=2048
        12 => 1206500561358145487_u64,  // d=4096
        _ => panic!("Unsupported dimension log_d={}", log_d),
    }
}

// returns the primitive 2d-th root of unity used by tfhe-ntt as a Field64 element.
pub fn get_omega(log_d: usize) -> Field64 {
    Field64::from(get_omega_u64(log_d))
}

#[test]
fn test_tensor() {
    type F = Field7;
    let r = vec![F::from(3u64), F::from(5u64)];
    let t = tensor(&r);
    assert_eq!(
        t,
        vec![
            F::from(8u64),
            F::from(87u64),
            F::from(85u64),
            F::from(15u64)
        ]
    );
}
