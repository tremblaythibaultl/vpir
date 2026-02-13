use ark_ff::{Field, PrimeField};

pub trait Ntt {
    fn mul<F: PrimeField>(lhs: &[F], rhs: &[F]) -> Vec<F>;
    fn fwd<F: PrimeField>(poly: &[F]) -> Vec<F>;
    fn inv<F: PrimeField>(poly: &[F]) -> Vec<F>;
    fn fwd_over_extension_field<F: Field>(poly: &[F]) -> Vec<F>;
    fn inv_over_extension_field<F: Field>(poly: &[F]) -> Vec<F>;
    // TODO: remove this
    fn fwd_over_field<F: Field>(poly: &[F]) -> Vec<F>;
    fn inv_over_field<F: Field>(poly: &[F]) -> Vec<F>;
    fn linear_tensor_fpr<F: Field>(poly: &[F], powers_of_omega: &Vec<Vec<F>>) -> Vec<F>;
    fn linear_f_tensor<F: Field>(poly: &[F], powers_of_omega: &Vec<Vec<F>>) -> Vec<F>;
}
