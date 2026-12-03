//! Layered sum-check for sums of fractions, following Papini and Haböck (ia.cr/2023/1284).
//!
//! Given numerators `p` and denominators `q` indexed by the boolean hypercube, the prover
//! convinces the verifier that `sum_x p(x) / q(x) = P / Q` for the pair `(P, Q)` it sends.
//! The fractions are added pairwise along a binary tree,
//! `(p_l, q_l) + (p_r, q_r) = (p_l * q_r + p_r * q_l, q_l * q_r)`,
//! and each layer of the tree is reduced to the one below with a sum-check.
//! The protocol ends with a claim on the multilinear extensions of `p` and `q` at a single point.
//! No auxiliary polynomial is committed to.
//!
//! Multilinear extensions follow the convention of
//! [`MultilinearPolynomial`](crate::protocol::sumcheck::multilinear::MultilinearPolynomial): the first
//! variable is the most significant bit of the index. The two children of a node are the
//! nodes of the layer below whose index differs in the most significant bit.

use ark_ff::Field;
use rayon::prelude::*;
use whir::crypto::fields::FieldWithSize;

use crate::protocol::{
    sumcheck::{SumCheckProof, univariate::UnivariatePolynomial},
    transcript::Blake3Transcript,
};

/// Below this size, sums and updates are not worth parallelizing.
const PAR_THRESHOLD: usize = 1 << 12;

/// Numerators of the fractions being summed.
pub enum Numerators<F> {
    /// All numerators are equal to one. They are never materialized.
    Ones,
    Values(Vec<F>),
}

#[derive(Clone)]
pub struct FractionalSumProof<F: Field> {
    /// For each layer, from the two children of the root down to the leaves, the values
    /// `(p(0, r), p(1, r), q(0, r), q(1, r))` where `r` is the output point of the sum-check
    /// of the layer (the empty point for the first layer).
    pub layer_evals: Vec<[F; 4]>,
    /// One sum-check per layer, except for the first one.
    pub sumchecks: Vec<SumCheckProof<F>>,
}

impl<F: Field + FieldWithSize> FractionalSumProof<F> {
    pub fn size_in_bytes(&self) -> usize {
        let field_elt_size = F::field_size_in_bits() / 8;
        self.layer_evals.len() * 4 * field_elt_size
            + self
                .sumchecks
                .iter()
                .map(|sumcheck| sumcheck.size_in_bytes())
                .sum::<usize>()
    }
}

/// Output of the verifier. The sum of the fractions is `numerator / denominator` provided the
/// multilinear extensions of the numerators and of the denominators respectively evaluate to
/// `leaf_numerator` and `leaf_denominator` at `point`, which is left to the caller to check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FractionalSumClaim<F> {
    pub numerator: F,
    pub denominator: F,
    pub point: Vec<F>,
    pub leaf_numerator: F,
    pub leaf_denominator: F,
}

/// Adds the fractions of a layer pairwise.
fn fold_layer<F: Field>(numerators: Option<&[F]>, denominators: &[F]) -> (Vec<F>, Vec<F>) {
    let half = denominators.len() / 2;
    let (q_left, q_right) = denominators.split_at(half);

    let folded_denominators = q_left
        .par_iter()
        .zip(q_right.par_iter())
        .map(|(l, r)| *l * r)
        .collect();

    let folded_numerators = match numerators {
        None => q_left
            .par_iter()
            .zip(q_right.par_iter())
            .map(|(l, r)| *l + r)
            .collect(),
        Some(numerators) => {
            let (p_left, p_right) = numerators.split_at(half);
            (0..half)
                .into_par_iter()
                .map(|i| p_left[i] * q_right[i] + p_right[i] * q_left[i])
                .collect()
        }
    };

    (folded_numerators, folded_denominators)
}

fn absorb_layer_evals<F: Field>(evals: &[F; 4], transcript: &mut Blake3Transcript<F>) {
    for eval in evals.iter() {
        transcript.absorb(eval);
    }
}

/// Reduces the claims on the two halves of a layer to a claim on the whole layer.
fn merge_claims<F: Field>(evals: &[F; 4], gamma: F) -> (F, F) {
    (
        evals[0] + gamma * (evals[1] - evals[0]),
        evals[2] + gamma * (evals[3] - evals[2]),
    )
}

/// Proves the value of `sum_x numerators(x) / denominators(x)`.
/// Returns the proof along with the point at which the multilinear extensions of the
/// numerators and denominators are queried by the verifier.
pub fn prove<F: Field>(
    numerators: Numerators<F>,
    denominators: Vec<F>,
    transcript: &mut Blake3Transcript<F>,
) -> (FractionalSumProof<F>, Vec<F>) {
    prove_with_claimed_root(numerators, denominators, transcript, None)
}

/// Same as [`prove`], except that the prover may send values of its choice for the two
/// children of the root, i.e. claim another sum, and runs the rest of the protocol honestly.
/// This models a prover lying about the sum. It is only meant to test the verifier.
fn prove_with_claimed_root<F: Field>(
    numerators: Numerators<F>,
    denominators: Vec<F>,
    transcript: &mut Blake3Transcript<F>,
    claimed_root: Option<[F; 4]>,
) -> (FractionalSumProof<F>, Vec<F>) {
    let num_vars = denominators.len().ilog2() as usize;
    assert_eq!(denominators.len(), 1 << num_vars);
    assert!(num_vars >= 1, "at least two fractions are required");

    let numerators = match numerators {
        Numerators::Ones => None,
        Numerators::Values(values) => {
            assert_eq!(values.len(), denominators.len());
            Some(values)
        }
    };

    // layers[0] holds the leaves and layers[num_vars - 1] the two children of the root
    let mut layers = Vec::<(Option<Vec<F>>, Vec<F>)>::with_capacity(num_vars);
    layers.push((numerators, denominators));
    for _ in 1..num_vars {
        let (p, q) = layers.last().unwrap();
        let (p_folded, q_folded) = fold_layer(p.as_deref(), q);
        layers.push((Some(p_folded), q_folded));
    }

    let mut layer_evals = Vec::<[F; 4]>::with_capacity(num_vars);
    let mut sumchecks = Vec::<SumCheckProof<F>>::with_capacity(num_vars - 1);

    // the children of the root are sent in the clear
    let (p, q) = layers.pop().unwrap();
    let evals = match p {
        None => [F::ONE, F::ONE, q[0], q[1]],
        Some(p) => [p[0], p[1], q[0], q[1]],
    };
    let sent_evals = claimed_root.unwrap_or(evals);
    absorb_layer_evals(&sent_evals, transcript);
    layer_evals.push(sent_evals);

    let gamma = transcript.squeeze(1)[0];
    let (mut p_claim, mut q_claim) = merge_claims(&evals, gamma);
    let mut point = vec![gamma];

    while let Some((mut p, mut q)) = layers.pop() {
        let lambda = transcript.squeeze(1)[0];
        let claim = p_claim + lambda * q_claim;

        let half = q.len() / 2;
        let (q_left, q_right) = q.split_at_mut(half);
        let p_halves = p.as_mut().map(|p| p.split_at_mut(half));
        let (sumcheck, challenges, evals) =
            prove_layer(&point, p_halves, q_left, q_right, lambda, claim, transcript);

        absorb_layer_evals(&evals, transcript);
        layer_evals.push(evals);
        sumchecks.push(sumcheck);

        let gamma = transcript.squeeze(1)[0];
        (p_claim, q_claim) = merge_claims(&evals, gamma);
        point = std::iter::once(gamma).chain(challenges).collect();
    }

    (
        FractionalSumProof {
            layer_evals,
            sumchecks,
        },
        point,
    )
}

/// Tables of the equality function for all the suffixes of `point`:
/// the `i`-th table holds the evaluations of `eq(point[i + 1..], .)` over the boolean hypercube.
fn eq_suffix_tables<F: Field>(point: &[F]) -> Vec<Vec<F>> {
    let mut tables = Vec::<Vec<F>>::with_capacity(point.len());
    let mut current = vec![F::ONE];
    for i in (1..point.len()).rev() {
        let r = point[i];
        let mut next = vec![F::ZERO; 2 * current.len()];
        let (low, high) = next.split_at_mut(current.len());
        let update = |((l, h), c): ((&mut F, &mut F), &F)| {
            *h = *c * r;
            *l = *c - *h;
        };
        if current.len() >= PAR_THRESHOLD {
            low.par_iter_mut()
                .zip(high.par_iter_mut())
                .zip(current.par_iter())
                .for_each(update);
        } else {
            low.iter_mut()
                .zip(high.iter_mut())
                .zip(current.iter())
                .for_each(update);
        }
        tables.push(std::mem::replace(&mut current, next));
    }
    tables.push(current);
    tables.reverse();
    tables
}

/// Sums `eq[x] * summand(x)` for `x` in `[0, eq.len())`, where the summand returns two values.
fn weighted_sums<F: Field>(eq: &[F], summand: impl Fn(usize) -> (F, F) + Sync) -> (F, F) {
    let term = |x: usize| {
        let (a, b) = summand(x);
        (eq[x] * a, eq[x] * b)
    };
    let add = |a: (F, F), b: (F, F)| (a.0 + b.0, a.1 + b.1);
    if eq.len() >= PAR_THRESHOLD {
        (0..eq.len())
            .into_par_iter()
            .with_min_len(PAR_THRESHOLD / 4)
            .map(term)
            .reduce(|| (F::ZERO, F::ZERO), add)
    } else {
        (0..eq.len()).map(term).fold((F::ZERO, F::ZERO), add)
    }
}

/// Binds the first variable of the multilinear polynomial held in `evals[..len]` to `challenge`.
/// The result is written to `evals[..len / 2]`.
fn bind<F: Field>(evals: &mut [F], len: usize, challenge: F) {
    let (low, high) = evals[..len].split_at_mut(len / 2);
    let update = |(l, h): (&mut F, &F)| *l += challenge * (*h - *l);
    if low.len() >= PAR_THRESHOLD {
        low.par_iter_mut()
            .with_min_len(PAR_THRESHOLD / 4)
            .zip(high.par_iter())
            .for_each(update);
    } else {
        low.iter_mut().zip(high.iter()).for_each(update);
    }
}

/// Sum-check prover for a layer of the tree, i.e. for the claim
/// `claim = sum_x eq(point, x) * (p_l(x) * q_r(x) + p_r(x) * q_l(x) + lambda * q_l(x) * q_r(x))`.
/// The numerators are all ones when `p_halves` is `None`.
///
/// The messages are the same as those of [`sumcheck::prove`](crate::protocol::sumcheck::prove)
/// for this summand. They are computed faster for two reasons. First, the summand is rewritten
/// as `p_l * q_r + q_l * (p_r + lambda * q_r)`, where the second factor is multilinear.
/// Second, the factor of `eq` which depends on the variable of the current round is taken out
/// of the sum. What remains has degree 2 in that variable. It is evaluated at 0 and 2, and its
/// value at 1 follows from the claim of the round.
///
/// The inputs are overwritten. Returns the proof, the challenges and the values
/// `(p_l, p_r, q_l, q_r)` at the challenges.
fn prove_layer<F: Field>(
    point: &[F],
    mut p_halves: Option<(&mut [F], &mut [F])>,
    q_left: &mut [F],
    q_right: &mut [F],
    lambda: F,
    claim: F,
    transcript: &mut Blake3Transcript<F>,
) -> (SumCheckProof<F>, Vec<F>, [F; 4]) {
    let num_vars = point.len();
    assert_eq!(q_left.len(), 1 << num_vars);
    assert_eq!(q_right.len(), 1 << num_vars);

    // p_r <- p_r + lambda * q_r
    if let Some((p_left, p_right)) = p_halves.as_mut() {
        assert_eq!(p_left.len(), 1 << num_vars);
        assert_eq!(p_right.len(), 1 << num_vars);
        let update = |(p, q): (&mut F, &F)| *p += lambda * q;
        if p_right.len() >= PAR_THRESHOLD {
            p_right
                .par_iter_mut()
                .zip(q_right.par_iter())
                .for_each(update);
        } else {
            p_right.iter_mut().zip(q_right.iter()).for_each(update);
        }
    }

    let eq_tables = eq_suffix_tables(point);
    let two = F::from(2u64);
    let three = F::from(3u64);
    let five = F::from(5u64);

    let mut challenges = Vec::<F>::with_capacity(num_vars);
    let mut round_polys = Vec::<UnivariatePolynomial<F>>::with_capacity(num_vars);

    transcript.absorb(&claim);

    // eq(point[..round], challenges)
    let mut eq_prefix = F::ONE;
    let mut round_claim = claim;
    let mut len = 1usize << num_vars;

    for round in 0..num_vars {
        let half = len / 2;
        let eq = &eq_tables[round];
        let r = point[round];

        // g(t) = sum_x eq(point[round + 1..], x) * h(t, x), where h is the summand without
        // its eq factor and with its first `round` variables bound to the challenges.
        let (ql, qr) = (&q_left[..len], &q_right[..len]);
        let p = p_halves.as_ref().map(|(pl, pr)| (&pl[..len], &pr[..len]));
        let summand_at_zero_and_two = |x: usize| {
            let (ql_0, ql_1) = (ql[x], ql[x + half]);
            let (qr_0, qr_1) = (qr[x], qr[x + half]);
            let ql_2 = ql_1.double() - ql_0;
            let qr_2 = qr_1.double() - qr_0;
            match p {
                None => (
                    qr_0 + ql_0 * (F::ONE + lambda * qr_0),
                    qr_2 + ql_2 * (F::ONE + lambda * qr_2),
                ),
                Some((pl, pr)) => {
                    let (pl_0, pl_1) = (pl[x], pl[x + half]);
                    let (pr_0, pr_1) = (pr[x], pr[x + half]);
                    let pl_2 = pl_1.double() - pl_0;
                    let pr_2 = pr_1.double() - pr_0;
                    (pl_0 * qr_0 + ql_0 * pr_0, pl_2 * qr_2 + ql_2 * pr_2)
                }
            }
        };
        let (g_0, g_2) = weighted_sums(eq, summand_at_zero_and_two);

        // round_claim = eq_prefix * ((1 - r) * g(0) + r * g(1))
        let g_1 = match (eq_prefix * r).inverse() {
            Some(inverse) => (round_claim - eq_prefix * (F::ONE - r) * g_0) * inverse,
            None => {
                let summand_at_one = |x: usize| {
                    let (ql_1, qr_1) = (ql[x + half], qr[x + half]);
                    let value = match p {
                        None => qr_1 + ql_1 * (F::ONE + lambda * qr_1),
                        Some((pl, pr)) => pl[x + half] * qr_1 + ql_1 * pr[x + half],
                    };
                    (value, F::ZERO)
                };
                weighted_sums(eq, summand_at_one).0
            }
        };
        let g_3 = g_0 - three * g_1 + three * g_2;

        // the round polynomial is t -> eq_prefix * eq(r, t) * g(t)
        let round_poly = UnivariatePolynomial::new_from_eval_points(vec![
            eq_prefix * (F::ONE - r) * g_0,
            eq_prefix * r * g_1,
            eq_prefix * (three * r - F::ONE) * g_2,
            eq_prefix * (five * r - two) * g_3,
        ]);
        for c in round_poly.coeffs().iter() {
            transcript.absorb(c);
        }

        let challenge = transcript.squeeze(1)[0];

        round_claim = round_poly.eval(&challenge);
        eq_prefix *= r * challenge + (F::ONE - r) * (F::ONE - challenge);

        bind(q_left, len, challenge);
        bind(q_right, len, challenge);
        if let Some((p_left, p_right)) = p_halves.as_mut() {
            bind(p_left, len, challenge);
            bind(p_right, len, challenge);
        }
        len = half;

        round_polys.push(round_poly);
        challenges.push(challenge);
    }

    let evals = match p_halves {
        None => [F::ONE, F::ONE, q_left[0], q_right[0]],
        Some((p_left, p_right)) => [
            p_left[0],
            p_right[0] - lambda * q_right[0],
            q_left[0],
            q_right[0],
        ],
    };

    (SumCheckProof::new(claim, round_polys), challenges, evals)
}

/// Evaluates the multilinear extension of the equality function at `(a, b)`.
pub fn eq_eval<F: Field>(a: &[F], b: &[F]) -> F {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(a_i, b_i)| *a_i * b_i + (F::ONE - a_i) * (F::ONE - b_i))
        .product()
}

/// Verifies a proof for a sum of `2^num_vars` fractions.
/// Returns `None` if the proof is rejected.
pub fn verify<F: Field>(
    proof: &FractionalSumProof<F>,
    num_vars: usize,
    transcript: &mut Blake3Transcript<F>,
) -> Option<FractionalSumClaim<F>> {
    if num_vars < 1 || proof.layer_evals.len() != num_vars || proof.sumchecks.len() != num_vars - 1
    {
        return None;
    }

    let evals = &proof.layer_evals[0];
    absorb_layer_evals(evals, transcript);
    let numerator = evals[0] * evals[3] + evals[1] * evals[2];
    let denominator = evals[2] * evals[3];

    let gamma = transcript.squeeze(1)[0];
    let (mut p_claim, mut q_claim) = merge_claims(evals, gamma);
    let mut point = vec![gamma];

    for (sumcheck, evals) in proof.sumchecks.iter().zip(proof.layer_evals[1..].iter()) {
        let layer_num_vars = point.len();
        let lambda = transcript.squeeze(1)[0];

        if !sumcheck.is_well_formed(layer_num_vars, 3) {
            return None;
        }
        let (original_claim, final_claim, challenges) =
            sumcheck.verify(layer_num_vars, 3, transcript).ok()?;
        if original_claim != p_claim + lambda * q_claim {
            return None;
        }

        absorb_layer_evals(evals, transcript);
        let expected = eq_eval(&point, &challenges)
            * (evals[0] * evals[3] + evals[1] * evals[2] + lambda * evals[2] * evals[3]);
        if final_claim != expected {
            return None;
        }

        let gamma = transcript.squeeze(1)[0];
        (p_claim, q_claim) = merge_claims(evals, gamma);
        point = std::iter::once(gamma).chain(challenges).collect();
    }

    Some(FractionalSumClaim {
        numerator,
        denominator,
        point,
        leaf_numerator: p_claim,
        leaf_denominator: q_claim,
    })
}

#[cfg(test)]
mod tests {
    use ark_ff::{AdditiveGroup, Field, UniformRand};

    use super::{
        FractionalSumClaim, Numerators, prove, prove_layer, prove_with_claimed_root, verify,
    };
    use crate::{
        arith::field::Field64_2,
        protocol::{
            sumcheck::{
                self, SumCheckProof, multilinear::MultilinearPolynomial,
                univariate::UnivariatePolynomial,
            },
            transcript::Blake3Transcript,
            utils::tensor,
        },
        rand::get_rng,
    };

    type F = Field64_2;

    fn evaluate(evals: &[F], point: &[F]) -> F {
        evals
            .iter()
            .zip(tensor(point).iter())
            .map(|(e, t)| *e * t)
            .sum()
    }

    fn run(numerators: Option<Vec<F>>, denominators: Vec<F>) -> FractionalSumClaim<F> {
        let num_vars = denominators.len().ilog2() as usize;
        let mut p_transcript = Blake3Transcript::<F>::new();
        let (proof, point) = prove(
            numerators
                .clone()
                .map_or(Numerators::Ones, Numerators::Values),
            denominators.clone(),
            &mut p_transcript,
        );

        let mut v_transcript = Blake3Transcript::<F>::new();
        let claim = verify(&proof, num_vars, &mut v_transcript).unwrap();
        assert_eq!(claim.point, point);

        let numerators = numerators.unwrap_or(vec![F::ONE; denominators.len()]);
        assert_eq!(claim.leaf_numerator, evaluate(&numerators, &point));
        assert_eq!(claim.leaf_denominator, evaluate(&denominators, &point));

        let sum = numerators
            .iter()
            .zip(denominators.iter())
            .map(|(p, q)| *p * q.inverse().unwrap())
            .sum::<F>();
        assert_eq!(claim.numerator, sum * claim.denominator);
        assert_eq!(claim.denominator, denominators.iter().product::<F>());

        // both parties end up in the same transcript state
        assert_eq!(p_transcript.squeeze(1), v_transcript.squeeze(1));
        claim
    }

    #[test]
    fn test_fractional_sum() {
        let mut rng = get_rng();
        for num_vars in 1..=8 {
            let n = 1 << num_vars;
            let numerators = (0..n).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
            let denominators = (0..n).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
            run(Some(numerators), denominators.clone());
            run(None, denominators);
        }
    }

    // The specialized prover for a layer sends the same messages as the generic sum-check.
    #[test]
    fn test_layer_prover_matches_generic_sumcheck() {
        let mut rng = get_rng();
        // Sizes on both sides of the parallelization threshold. The sums and updates of a
        // layer are parallel from 13 variables on, and its equality tables from 14.
        for num_vars in [1, 2, 5, 13, 14] {
            let n = 1 << num_vars;
            let mut random = |len: usize| (0..len).map(|_| F::rand(&mut rng)).collect::<Vec<F>>();
            let mut point = random(num_vars);
            if num_vars == 5 {
                // exercises the rounds in which the claim does not determine g(1)
                point[0] = F::ZERO;
                point[3] = F::ZERO;
            }
            let lambda = random(1)[0];
            let (q_left, q_right) = (random(n), random(n));

            for numerators in [None, Some((random(n), random(n)))] {
                let (p_left, p_right) = numerators
                    .clone()
                    .unwrap_or((vec![F::ONE; n], vec![F::ONE; n]));
                let mle = |evals: &Vec<F>| MultilinearPolynomial::new(evals.clone(), num_vars);
                let eq = MultilinearPolynomial::new(tensor(&point), num_vars);
                let mut groups = vec![
                    vec![eq.clone(), mle(&p_left), mle(&q_right)],
                    vec![eq.clone(), mle(&p_right), mle(&q_left)],
                    vec![eq, mle(&q_left), mle(&q_right)],
                ];
                let claim = (0..n)
                    .map(|x| {
                        groups[0][0].evals()[x]
                            * (p_left[x] * q_right[x]
                                + p_right[x] * q_left[x]
                                + lambda * q_left[x] * q_right[x])
                    })
                    .sum::<F>();

                let mut expected_transcript = Blake3Transcript::<F>::new();
                let (expected_proof, expected_challenges) = sumcheck::prove(
                    claim,
                    &mut groups,
                    &[F::ONE, F::ONE, lambda],
                    num_vars,
                    &mut expected_transcript,
                );
                let expected_evals = [
                    groups[0][1].evals()[0],
                    groups[1][1].evals()[0],
                    groups[1][2].evals()[0],
                    groups[0][2].evals()[0],
                ];

                let mut transcript = Blake3Transcript::<F>::new();
                let (mut ql, mut qr) = (q_left.clone(), q_right.clone());
                let mut numerators = numerators;
                let (proof, challenges, evals) = prove_layer(
                    &point,
                    numerators
                        .as_mut()
                        .map(|(pl, pr)| (pl.as_mut_slice(), pr.as_mut_slice())),
                    &mut ql,
                    &mut qr,
                    lambda,
                    claim,
                    &mut transcript,
                );

                assert_eq!(challenges, expected_challenges);
                assert_eq!(evals, expected_evals);
                assert_eq!(proof.claim(), expected_proof.claim());
                assert_eq!(proof.size_in_bytes(), expected_proof.size_in_bytes());
                // the transcripts absorbed the same round polynomials
                assert_eq!(transcript.squeeze(1), expected_transcript.squeeze(1));
                assert!(
                    proof
                        .verify(num_vars, 3, &mut Blake3Transcript::<F>::new())
                        .is_ok()
                );
            }
        }
    }

    // A prover which claims a sum that is not the one of its fractions, and is otherwise
    // honest: all its sum-checks are valid, and they end on the right values of the leaves.
    #[test]
    fn test_wrong_sum_is_rejected() {
        let mut rng = get_rng();
        for num_vars in 2..=6 {
            let n = 1 << num_vars;
            let numerators = (0..n).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
            let denominators = (0..n).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
            let (honest_proof, _) = prove(
                Numerators::Values(numerators.clone()),
                denominators.clone(),
                &mut Blake3Transcript::<F>::new(),
            );

            for i in 0..4 {
                let mut claimed_root = honest_proof.layer_evals[0];
                claimed_root[i] += F::ONE;
                let (proof, _) = prove_with_claimed_root(
                    Numerators::Values(numerators.clone()),
                    denominators.clone(),
                    &mut Blake3Transcript::<F>::new(),
                    Some(claimed_root),
                );
                // the first sum-check does not prove the claim derived from the root
                assert!(verify(&proof, num_vars, &mut Blake3Transcript::<F>::new()).is_none());
            }
        }
    }

    #[test]
    fn test_tampered_proof_is_rejected() {
        let mut rng = get_rng();
        let num_vars = 6;
        let n = 1 << num_vars;
        let numerators = (0..n).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
        let denominators = (0..n).map(|_| F::rand(&mut rng)).collect::<Vec<_>>();
        let (proof, _) = prove(
            Numerators::Values(numerators),
            denominators,
            &mut Blake3Transcript::<F>::new(),
        );

        for layer in 0..num_vars {
            for i in 0..4 {
                let mut tampered = proof.clone();
                tampered.layer_evals[layer][i] += F::ONE;
                // every layer is tied to the one above by a sum-check
                assert!(verify(&tampered, num_vars, &mut Blake3Transcript::<F>::new()).is_none());
            }
        }

        // Tampering with a round polynomial. Changing its constant coefficient by `delta`
        // changes the value it is checked against by `2 * delta`, and its evaluation at the
        // challenge by `delta`. The former is caught by the sum-check verifier. Compensating
        // for it in the next coefficient leaves a wrong evaluation at the challenge, which is
        // only caught by the checks tying the sum-check to the layers above and below.
        for layer in 0..num_vars - 1 {
            for round in 0..=layer {
                let mut tampered = proof.clone();
                let poly = &mut tampered.sumchecks[layer].polys_mut()[round];
                let mut coeffs = poly.coeffs().to_vec();
                coeffs[0] += F::ONE;
                coeffs[1] -= F::from(2u64);
                *poly = UnivariatePolynomial::new(coeffs);
                assert!(verify(&tampered, num_vars, &mut Blake3Transcript::<F>::new()).is_none());
            }
        }
        // a claimed sum which is not the one implied by the layer above
        for layer in 0..num_vars - 1 {
            let mut tampered = proof.clone();
            let sumcheck = &tampered.sumchecks[layer];
            let mut polys = sumcheck.clone().polys_mut().clone();
            let mut coeffs = polys[0].coeffs().to_vec();
            coeffs[0] += F::ONE;
            polys[0] = UnivariatePolynomial::new(coeffs);
            // the first round polynomial is consistent with the new claim
            tampered.sumchecks[layer] = SumCheckProof::new(sumcheck.claim() + F::from(2u64), polys);
            assert!(verify(&tampered, num_vars, &mut Blake3Transcript::<F>::new()).is_none());
        }

        // wrong number of layers
        assert!(verify(&proof, num_vars + 1, &mut Blake3Transcript::<F>::new()).is_none());
        assert!(verify(&proof, num_vars - 1, &mut Blake3Transcript::<F>::new()).is_none());
    }
}
