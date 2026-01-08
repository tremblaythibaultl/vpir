use ark_ff::Field;

use crate::{
    arith::{field::Field7, ntt::ntt::Ntt},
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
