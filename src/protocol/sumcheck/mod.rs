use ark_ff::Field;
use rayon::prelude::*;

use crate::protocol::{
    sumcheck::{multilinear::MultilinearPolynomial, univariate::UnivariatePolynomial},
    transcript::{self, Blake3Transcript},
};
use whir::crypto::fields::FieldWithSize;

pub mod multilinear;
pub mod univariate;
#[derive(Clone)]
pub struct SumCheckProof<F: Field> {
    claim: F,
    polys: Vec<UnivariatePolynomial<F>>,
}

impl<F: Field> SumCheckProof<F> {
    /// Assembles a proof from the claimed sum and the round polynomials.
    /// This is meant for provers specialized to a particular summand.
    pub fn new(claim: F, polys: Vec<UnivariatePolynomial<F>>) -> Self {
        Self { claim, polys }
    }

    /// The claimed sum.
    pub fn claim(&self) -> F {
        self.claim
    }

    /// The round polynomials, for tests which tamper with a proof.
    #[cfg(test)]
    pub(crate) fn polys_mut(&mut self) -> &mut Vec<UnivariatePolynomial<F>> {
        &mut self.polys
    }

    /// Checks that the proof has the shape expected by [`Self::verify`], which panics otherwise.
    pub fn is_well_formed(&self, num_vars: usize, max_degree: usize) -> bool {
        self.polys.len() == num_vars
            && self
                .polys
                .iter()
                .all(|poly| !poly.coeffs().is_empty() && poly.coeffs().len() <= max_degree + 1)
    }

    pub fn verify(
        &self,
        num_vars: usize,
        max_degree: usize,
        transcript: &mut Blake3Transcript<F>,
    ) -> Result<(F, F, Vec<F>), usize> {
        assert_eq!(self.polys.len(), num_vars);

        let mut claim = self.claim;
        let mut challenges = Vec::<F>::with_capacity(num_vars);

        transcript.absorb(&claim);

        for i in 0..self.polys.len() {
            // verify degree
            assert!(self.polys[i].coeffs().len() <= max_degree + 1);

            for c in self.polys[i].coeffs().iter() {
                transcript.absorb(c);
            }

            let challenge = transcript.squeeze(1)[0];

            let zero_one_eval =
                self.polys[i].coeffs()[0] + self.polys[i].coeffs().iter().sum::<F>();

            let bound_poly = self.polys[i].eval(&challenge);

            if !(claim == zero_one_eval) {
                return Err(i);
            }

            claim = bound_poly;
            challenges.push(challenge);
        }

        return Ok((self.claim, claim, challenges));
    }

    pub fn size_in_bytes(&self) -> usize {
        let field_elt_size = F::field_size_in_bits() / 8;

        let univariates_deg = self
            .polys
            .iter()
            .map(|poly| poly.coeffs().len() - 1)
            .max()
            .unwrap_or(0);

        let num_rounds = self.polys.len();

        ((univariates_deg + 1) * num_rounds + 1) * field_elt_size // add one field elt for the claim
    }
}

// Method to generate prover messages for batched sumcheck protocol for arbitrary-degree products of MLEs.
// Proves statements of the form:
//   claim = sum_b [ coefficients[0] * prod(mle_groups[0]) + coefficients[1] * prod(mle_groups[1]) + ... ]
// where each group is a product of multilinear polynomials.
// Inspired from Libra's sum-check for product of multilinear polynomials (ia.cr/2019/317).
pub fn prove<F: Field>(
    claim: F,
    mle_groups: &mut Vec<Vec<MultilinearPolynomial<F>>>,
    coefficients: &[F],
    num_vars: usize,
    transcript: &mut transcript::Blake3Transcript<F>,
) -> (SumCheckProof<F>, Vec<F>) {
    assert_eq!(mle_groups.len(), coefficients.len());

    // max_degree is the maximum number of MLEs in any single group
    let max_degree = mle_groups
        .iter()
        .map(|group| group.len())
        .max()
        .unwrap_or(0);

    let mut challenges = Vec::<F>::with_capacity(num_vars);
    let mut round_polys = Vec::<UnivariatePolynomial<F>>::with_capacity(num_vars);

    transcript.absorb(&claim);

    for _ in 0..num_vars {
        // we assume all MLEs have the same size
        let mle_half = mle_groups[0][0].evals().len() / 2;

        let evals_to_sum: Vec<Vec<F>> = (0..mle_half)
            .into_par_iter()
            .map(|poly_term_i| {
                let mut evals = vec![F::zero(); max_degree + 1];

                for (group, &coeff) in mle_groups.iter().zip(coefficients.iter()) {
                    // term for t=0
                    let t_zero_prod: F = group.iter().map(|mle| mle.evals()[poly_term_i]).product();
                    evals[0] += coeff * t_zero_prod;

                    // term for t=1
                    let t_one_evals: Vec<F> = group
                        .iter()
                        .map(|mle| mle.evals()[mle_half + poly_term_i])
                        .collect();
                    evals[1] += coeff * t_one_evals.iter().product::<F>();

                    // terms for t=(2..=max_degree)
                    let mut t_i_evals = t_one_evals;
                    for t in 2..=max_degree {
                        let mut poly_evals = vec![F::zero(); group.len()];
                        group.iter().enumerate().for_each(|(i, mle)| {
                            poly_evals[i] = t_i_evals[i] + mle.evals()[mle_half + poly_term_i]
                                - mle.evals()[poly_term_i];
                        });
                        evals[t] += coeff * poly_evals.iter().product::<F>();
                        t_i_evals = poly_evals;
                    }
                }

                evals
            })
            .collect();

        let round_poly_evaluations = evals_to_sum.into_par_iter().reduce(
            || vec![F::zero(); max_degree + 1],
            |mut acc, evals| {
                for (i, &eval) in evals.iter().enumerate() {
                    acc[i] += eval;
                }
                acc
            },
        );

        let round_poly = UnivariatePolynomial::new_from_eval_points(round_poly_evaluations);

        for c in round_poly.coeffs().iter() {
            transcript.absorb(c);
        }

        round_polys.push(round_poly);

        let random_challenge = transcript.squeeze(1)[0];

        challenges.push(random_challenge);

        // bind all MLEs across all groups to the challenge
        mle_groups.par_iter_mut().for_each(|group| {
            group
                .par_iter_mut()
                .for_each(|mle| mle.bind_to_challenge(&random_challenge));
        });
    }

    (
        SumCheckProof {
            claim,
            polys: round_polys,
        },
        challenges,
    )
}

#[cfg(test)]
mod tests {
    use crate::{
        arith::field::Field64_2,
        protocol::{
            sumcheck::{multilinear::MultilinearPolynomial, prove},
            transcript,
        },
    };

    pub type F = Field64_2;

    #[test]
    fn test_sum_check() {
        let evals_1 = vec![
            F::from(1),
            F::from(2),
            F::from(3),
            F::from(4),
            F::from(5),
            F::from(6),
            F::from(7),
            F::from(8),
            F::from(1),
            F::from(2),
            F::from(3),
            F::from(4),
            F::from(5),
            F::from(6),
            F::from(7),
            F::from(8),
        ];
        let evals_2 = vec![
            F::from(5),
            F::from(6),
            F::from(7),
            F::from(8),
            F::from(9),
            F::from(10),
            F::from(11),
            F::from(12),
            F::from(5),
            F::from(6),
            F::from(7),
            F::from(8),
            F::from(9),
            F::from(10),
            F::from(11),
            F::from(12),
        ];

        let claim = evals_1
            .iter()
            .zip(evals_2.iter())
            .map(|(a, b)| a * b)
            .sum::<F>();

        let num_vars = 4;
        let max_degree = 2;

        let mut mle_1 = MultilinearPolynomial::new(evals_1, num_vars);
        let mut mle_2 = MultilinearPolynomial::new(evals_2, num_vars);

        let mut p_transcript = transcript::Blake3Transcript::<F>::new();

        let (proof, _) = prove(
            claim,
            &mut vec![vec![mle_1.clone(), mle_2.clone()]],
            &[F::from(1)],
            num_vars,
            &mut p_transcript,
        );

        let mut v_transcript = transcript::Blake3Transcript::<F>::new();

        let (_, final_claim, verifier_challenges) = proof
            .verify(num_vars, max_degree, &mut v_transcript)
            .unwrap();

        for chal in verifier_challenges {
            mle_1.bind_to_challenge(&chal);
            mle_2.bind_to_challenge(&chal);
        }

        let mle_1_eval = mle_1.evals()[0];
        let mle_2_eval = mle_2.evals()[0];
        let final_eval = mle_1_eval * mle_2_eval;

        assert_eq!(final_eval, final_claim)
    }

    #[test]
    fn test_batched_sum_check() {
        let num_vars = 4;
        let n = 1 << num_vars;

        // Group 1: A(b) * B(b)
        let evals_a: Vec<F> = (1..=n).map(|i| F::from(i as u64)).collect();
        let evals_b: Vec<F> = (1..=n).map(|i| F::from((i + 4) as u64)).collect();

        // Group 2: C(b) * D(b)
        let evals_c: Vec<F> = (1..=n).map(|i| F::from((i * 2) as u64)).collect();
        let evals_d: Vec<F> = (1..=n).map(|i| F::from((i + 1) as u64)).collect();

        let rho = F::from(42);

        // claim = sum_b [ A(b)*B(b) + rho * C(b)*D(b) ]
        let s1: F = evals_a
            .iter()
            .zip(evals_b.iter())
            .map(|(a, b)| *a * b)
            .sum();
        let s2: F = evals_c
            .iter()
            .zip(evals_d.iter())
            .map(|(c, d)| *c * d)
            .sum();
        let claim = s1 + rho * s2;

        let mut mle_a = MultilinearPolynomial::new(evals_a, num_vars);
        let mut mle_b = MultilinearPolynomial::new(evals_b, num_vars);
        let mut mle_c = MultilinearPolynomial::new(evals_c, num_vars);
        let mut mle_d = MultilinearPolynomial::new(evals_d, num_vars);

        let max_degree = 2; // max group size is 2

        let mut p_transcript = transcript::Blake3Transcript::<F>::new();

        let (proof, _) = prove(
            claim,
            &mut vec![
                vec![mle_a.clone(), mle_b.clone()],
                vec![mle_c.clone(), mle_d.clone()],
            ],
            &[F::from(1), rho],
            num_vars,
            &mut p_transcript,
        );

        let mut v_transcript = transcript::Blake3Transcript::<F>::new();

        let (_, final_claim, verifier_challenges) = proof
            .verify(num_vars, max_degree, &mut v_transcript)
            .unwrap();

        for chal in verifier_challenges.iter() {
            mle_a.bind_to_challenge(chal);
            mle_b.bind_to_challenge(chal);
            mle_c.bind_to_challenge(chal);
            mle_d.bind_to_challenge(chal);
        }

        let expected_final =
            mle_a.evals()[0] * mle_b.evals()[0] + rho * mle_c.evals()[0] * mle_d.evals()[0];

        assert_eq!(expected_final, final_claim);
    }
}
