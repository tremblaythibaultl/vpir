use std::marker::PhantomData;

use ark_crypto_primitives::{
    crh::{CRHScheme, TwoToOneCRHScheme},
    merkle_tree::Config,
};
use ark_ff::{FftField, Field};
use ark_serialize::CanonicalSerialize;
use ark_std::rand::RngCore;
use spongefish::{
    CommonUnitToBytes, DomainSeparator, ProverState, VerifierState,
    codecs::arkworks_algebra::{FieldToUnitSerialize, UnitToField},
};
use spongefish_pow::blake3::Blake3PoW;
use whir::{
    crypto::merkle_tree::{
        blake3::{Blake3Compress, Blake3LeafHash, Blake3MerkleTreeParams},
        parameters::default_config,
    },
    parameters::{
        DeduplicationStrategy, FoldingFactor, MerkleProofStrategy, MultivariateParameters,
        ProtocolParameters, SoundnessType, default_max_pow,
    },
    poly_utils::{evals::EvaluationsList, multilinear::MultilinearPoint},
    whir::{
        committer::{CommitmentReader, CommitmentWriter, Witness},
        domainsep::{DigestDomainSeparator, WhirDomainSeparator},
        parameters::WhirConfig,
        prover::Prover,
        statement::{Statement, Weights},
        utils::{DigestToUnitDeserialize, DigestToUnitSerialize},
        verifier::Verifier,
    },
};

use crate::protocol::sumcheck::multilinear::MultilinearPolynomial;

pub type PowStrategy = Blake3PoW;

/// Evaluation proof for a polynomial committed to in the offline phase.
/// The commitment is *not* part of the proof: the verifier supplies it from the digest.
#[derive(Clone)]
pub struct WhirProof<F> {
    pub claim: F,
    pub proof: Vec<u8>,
}

/// Commitment to a polynomial, together with the prover-side data required to open it.
/// It is computed once and reused for every evaluation proof.
pub struct WhirCommitment<F, MerkleConfig = Blake3MerkleTreeParams<F>>
where
    F: FftField + CanonicalSerialize,
    MerkleConfig: Config<Leaf = [F]> + Clone,
{
    /// The public commitment string (Merkle root followed by the out-of-domain answers).
    bytes: Vec<u8>,
    root: MerkleConfig::InnerDigest,
    ood_answers: Vec<F>,
    witness: Witness<F, MerkleConfig>,
}

impl<F, MerkleConfig> WhirCommitment<F, MerkleConfig>
where
    F: FftField + CanonicalSerialize,
    MerkleConfig: Config<Leaf = [F]> + Clone,
{
    /// The public commitment string, to be published as part of the digest.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

pub struct Whir<
    F: FftField + CanonicalSerialize,
    MerkleConfig: Config<Leaf = [F]> + Clone = Blake3MerkleTreeParams<F>,
> {
    num_variables: usize,
    domainsep: DomainSeparator,
    params: WhirConfig<F, MerkleConfig, PowStrategy>,
    _phantom: PhantomData<MerkleConfig>,
}

impl<F, MerkleConfig> Whir<F, MerkleConfig>
where
    F: Field + FftField + CanonicalSerialize,
    MerkleConfig: Config<Leaf = [F]> + Clone,
    MerkleConfig::InnerDigest: AsRef<[u8]> + From<[u8; 32]>,
    DomainSeparator: DigestDomainSeparator<MerkleConfig>,
    ProverState: DigestToUnitSerialize<MerkleConfig>,
    for<'a> VerifierState<'a>: DigestToUnitDeserialize<MerkleConfig>,
{
    pub const SECURITY_LEVEL: usize = 100;
    pub const RATE: usize = 1;
    pub const FIRST_ROUND_FOLDING_FACTOR: usize = 4;
    pub const FOLDING_FACTOR: usize = 4;
    pub const SOUNDNESS_TYPE: SoundnessType = SoundnessType::ConjectureList;
    pub const BATCH_SIZE: usize = 1;
    const MERKLE_DIGEST_SIZE: usize = 32;
    const STATEMENT_DIGEST_SIZE: usize = 32;

    pub fn new<R: RngCore>(num_variables: usize, rng: &mut R) -> Self
    where
        <<MerkleConfig as Config>::LeafHash as CRHScheme>::Parameters: From<()>,
        <<MerkleConfig as Config>::TwoToOneHash as TwoToOneCRHScheme>::Parameters: From<()>,
    {
        let (leaf_hash_params, two_to_one_params) =
            default_config::<F, Blake3LeafHash<F>, Blake3Compress>(rng);

        let multivariate_params = MultivariateParameters::<F>::new(num_variables);
        let whir_params = ProtocolParameters::<MerkleConfig, PowStrategy> {
            initial_statement: true,
            security_level: Self::SECURITY_LEVEL,
            pow_bits: default_max_pow(num_variables, Self::RATE),
            folding_factor: FoldingFactor::ConstantFromSecondRound(
                Self::FIRST_ROUND_FOLDING_FACTOR,
                Self::FOLDING_FACTOR,
            ),
            leaf_hash_params: leaf_hash_params.into(),
            two_to_one_params: two_to_one_params.into(),
            soundness_type: Self::SOUNDNESS_TYPE,
            _pow_parameters: Default::default(),
            starting_log_inv_rate: Self::RATE,
            batch_size: Self::BATCH_SIZE,
            deduplication_strategy: DeduplicationStrategy::Enabled,
            merkle_proof_strategy: MerkleProofStrategy::Compressed,
        };

        let params =
            WhirConfig::<F, MerkleConfig, PowStrategy>::new(multivariate_params, whir_params);

        Self {
            num_variables,
            // WHIR does not absorb the statement being proven into its transcript,
            // so we bind the evaluation point and claim ourselves.
            domainsep: DomainSeparator::new("matvecmul")
                .commit_statement(&params)
                .absorb(Self::STATEMENT_DIGEST_SIZE, "evaluation-statement")
                .add_whir_proof(&params),
            params,
            _phantom: PhantomData,
        }
    }

    /// Size in bytes of a commitment for the parameters of this instance.
    pub fn commitment_size(&self) -> usize {
        Self::MERKLE_DIGEST_SIZE + self.params.committment_ood_samples * F::ZERO.compressed_size()
    }

    /// Commits to `poly`. This is the only place where the polynomial is encoded and hashed.
    pub fn commit(
        &self,
        poly: &MultilinearPolynomial<F::BasePrimeField>,
    ) -> WhirCommitment<F, MerkleConfig> {
        let mut prover_state = self.domainsep.to_prover_state();
        let evals = EvaluationsList::new(poly.evals().to_vec());
        let coeffs = evals.to_coeffs();
        let committer = CommitmentWriter::new(self.params.clone());
        let witness = committer.commit(&mut prover_state, &coeffs).unwrap();
        let bytes = prover_state.narg_string().to_vec();
        assert_eq!(bytes.len(), self.commitment_size());

        // Recover the Merkle root and out-of-domain answers from the commitment string,
        // which are needed to replay the commitment phase when opening.
        let mut verifier_state = self.domainsep.to_verifier_state(&bytes);
        let parsed = CommitmentReader::new(&self.params)
            .parse_commitment(&mut verifier_state)
            .unwrap();

        WhirCommitment {
            bytes,
            root: parsed.root,
            ood_answers: parsed.ood_answers.into_iter().next().unwrap_or_default(),
            witness,
        }
    }

    /// Proves the evaluation at `point` of the polynomial committed to in `commitment`.
    /// The commitment is left untouched and may be opened any number of times.
    pub fn open(
        &self,
        commitment: &WhirCommitment<F, MerkleConfig>,
        point: &[F],
    ) -> WhirProof<F> {
        // `whir` consumes the witness, hence the copy.
        self.open_witness(
            commitment.root.clone(),
            &commitment.ood_answers,
            commitment.witness.clone(),
            point,
        )
    }

    // Commits to `poly` and proves that it evaluates to a particular value at `point`.
    pub fn commit_and_prove(
        &self,
        poly: &MultilinearPolynomial<F::BasePrimeField>,
        point: &[F],
    ) -> (Vec<u8>, WhirProof<F>) {
        let WhirCommitment {
            bytes,
            root,
            ood_answers,
            witness,
        } = self.commit(poly);
        let proof = self.open_witness(root, &ood_answers, witness, point);
        (bytes, proof)
    }

    fn open_witness(
        &self,
        root: MerkleConfig::InnerDigest,
        ood_answers: &[F],
        witness: Witness<F, MerkleConfig>,
        point: &[F],
    ) -> WhirProof<F> {
        // Replay the commitment phase so that the transcript is in the state it was in
        // right after the (offline) commitment.
        let mut prover_state = self.domainsep.to_prover_state();
        prover_state.add_digest(root).unwrap();
        if !ood_answers.is_empty() {
            let mut ood_points = vec![F::ZERO; ood_answers.len()];
            prover_state
                .fill_challenge_scalars(&mut ood_points)
                .unwrap();
            prover_state.add_scalars(ood_answers).unwrap();
        }
        let commitment_size = prover_state.narg_string().len();

        let mut statement: Statement<F> = Statement::<F>::new(self.num_variables);
        let point = MultilinearPoint(point.to_vec());
        let claim = witness.batched_poly().evaluate(&point);
        prover_state
            .public_bytes(&Self::statement_digest(&point.0, &claim))
            .unwrap();
        let weights = Weights::evaluation(point);
        statement.add_constraint(weights, claim);
        let prover = Prover::new(self.params.clone());

        prover.prove(&mut prover_state, statement, witness).unwrap();

        WhirProof {
            // the commitment is already known to the verifier
            proof: prover_state.narg_string()[commitment_size..].to_vec(),
            claim,
        }
    }

    /// Checks that `proof` is a valid opening *of `commitment`* at `point`.
    /// `commitment` must come from the digest held by the verifier.
    // Returns Ok if proof verification succeeded and Err otherwise.
    pub fn verify(
        &self,
        commitment: &[u8],
        proof: &WhirProof<F>,
        point: &[F],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            commitment.len() == self.commitment_size(),
            "malformed commitment"
        );
        // The Merkle root and out-of-domain answers are read from `commitment` and never from the proof.
        let narg_string = [commitment, &proof.proof].concat();

        let commitment_reader = CommitmentReader::new(&self.params);
        let verifier = Verifier::new(&self.params);
        let mut verifier_state = self.domainsep.to_verifier_state(&narg_string);
        let parsed_commitment = commitment_reader.parse_commitment(&mut verifier_state)?;
        verifier_state.public_bytes(&Self::statement_digest(point, &proof.claim))?;
        let mut statement: Statement<F> = Statement::<F>::new(self.num_variables);
        let point = MultilinearPoint(point.to_vec());
        let weights = Weights::evaluation(point);
        statement.add_constraint(weights, proof.claim);
        verifier.verify(&mut verifier_state, &parsed_commitment, &statement)?;
        Ok(())
    }

    fn statement_digest(point: &[F], claim: &F) -> [u8; 32] {
        let mut bytes = vec![];
        point.serialize_uncompressed(&mut bytes).unwrap();
        claim.serialize_uncompressed(&mut bytes).unwrap();
        blake3::hash(&bytes).into()
    }
}
