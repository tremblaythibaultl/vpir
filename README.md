# vpir: verifiable matrix-vector multiplication under RLWE

This crate is the cryptographic primitive behind both rounds of the private dense retrieval protocol: a server multiplies a plaintext matrix by an RLWE-encrypted vector and proves the product correct with a sumcheck-based argument whose polynomial commitment is [WHIR](https://github.com/WizardOfMenlo/whir). It is an adaptation of the implementation accompanying ePrint 2026/027, with three additions for the paper: a ternary secret key, the three parameter sets of the paper selected by Cargo features, and the `paper_bench` binary that produces the timing table.

**Warning.** This code was written for academic purposes and is not ready for production use.

## Build

Rust 1.85 or later (edition 2024). From this directory:

```bash
cargo build --release --bin paper_bench --features d10 --target-dir target-d10
cargo build --release --bin paper_bench --features d11 --target-dir target-d11
cargo build --release --bin paper_bench --features d12 --target-dir target-d12
```

The features are mutually exclusive and fix the ring dimension `D` and the noise width `SIGMA` (`src/rlwe/mod.rs`):

| feature | ring dimension | noise | role in the paper |
|---------|----------------|-------|-------------------|
| `d10` | 2^10 | 2^40.8 | Round 1 at b = 2 |
| `d11` | 2^11 | 2^37.8 | Round 1 at b >= 3 (sigma_max at b = 3, so every b in 3..8 fits) |
| `d12` | 2^12 | 3.2 | Round 2 (p = 2^24, one-hot query) |

Without a feature the crate keeps the original 100-bit set of the ePrint (sigma = 2^33). The modulus is the Goldilocks prime 2^64 - 2^32 + 1 (`src/arith/field.rs`) and the RLWE rank is `K = 1`; the prover assumes rank 1, so a rank-2 instantiation is not runnable.

## Timing one round

```
paper_bench <t> <h> <reps> <log2_p> <entry_bound> [--onehot] [--k <n>] [--tamper-check]
```

multiplies an `h x (t * D)` plaintext matrix with entries uniform in `[0, entry_bound)` by an encrypted vector with the same bound, under plaintext modulus `2^log2_p`, `reps` times. Round 1 on SciFact is `t = 1, h = 8192` with `log2_p = 13, entry_bound = 2` at b = 2 (feature `d10`) or `log2_p = 15, entry_bound = 4` at b = 3 (feature `d11`). Round 2 on a corpus of `m` chunks is `t = ceil(m / 4096), h = 512, log2_p = 24, entry_bound = 2^24 --onehot` (feature `d12`). Every decrypted result is asserted equal to the plaintext product mod p, so a run also validates the noise level of its parameter set.

The binary prints one JSON object on stdout per run and progress on stderr. Fields: the parameters (`D, K, log2_sigma, t, h, log2_p, entry_bound, onehot, threads, reps`), the one-time server preprocessing time, medians over the repetitions of key generation plus encryption, the homomorphic product alone (`matvec_s`), product plus proof (`prove_s`), verification and decryption, and the proof, upload and response sizes in bytes. `proof_bytes` is the size of the serialized proof. `upload_bytes` and `response_bytes` are the online communication of the round, by the accounting of the paper's cost section: the body components of the query ciphertexts (`t * D` coefficients of 8 bytes per query) and the sample-extracted bodies of the answer (`h` coefficients per query). The paper's tables use the same accounting at the unpadded corpus sizes: `analysis/cost_table.py` and `analysis/latency_table.py` in the companion repository compute it from the shapes and `proof_bytes`, and turn these files into the rows of the two timing tables.

With `--k <n>` (default 1) the harness times `n` queries answered under one batched proof, as in the appendix "Batched Top-k Retrieval": `n` encrypted vectors (one-hot at distinct indices with `--onehot`), `n` products, one proof of the random linear combination of the `n` claims, one verification and `n` decryptions. The JSON object then carries `"k": n`; `keygen_encrypt_s` and `decrypt_s` cover the `n` queries, `prove_s` the `n` products and the proof, and `verify_s` the one verification. `k = 1` runs the single-query code path unchanged. After the timed repetitions the batched run alters one mask and one body coefficient of each answer in turn and asserts that verification rejects; `--tamper-check` additionally runs, for each answer, a cheating prover whose transcript is consistent with a false answer and asserts that it is rejected. The elapsed-time table of the paper uses `t = 64` and `128`, `h = 512`, `log2_p = 24 --onehot` at `k = 1` and `k = 5` (feature `d12`) for Round 2, and `t = 1`, `h = 262144` and `524288`, `log2_p = 15, entry_bound = 4` (feature `d11`) for Round 1.

Thread count is `RAYON_NUM_THREADS`. The paper's numbers are medians of 5 on 48 threads of an AMD EPYC 9654; the 10^6-row shapes are one repetition, and the d = 2^11 one has a working set above one socket's memory and was run with `numactl --interleave=all` on a whole node.

## Cluster scripts

`scripts/` holds the SLURM scripts we used. `stage_cluster.sh` copies the checkout to the cluster and vendors the crate graph on the login node so that jobs build offline; `bench.sbatch` builds the three features and runs the smoke shapes, the Round-1 shapes (h in 4096, 8192, 16384, 131072 at `d10` and `d11`) and the abstract-length Round-2 shapes, with `BIG=1` for 10^6 rows; `bench_r2_chunks.sbatch` runs the chunk-length Round-2 shapes of the paper's table; `bench_batch.sbatch` runs the batched Round-2 shapes of the elapsed-time table at `k = 1` and `k = 5`, and its header gives the `SHAPES` line that runs the Round-1 shapes of that table with `bench.sbatch`; `criterion.sbatch` cross-checks `paper_bench` against the original criterion benchmark at one shape. Results land in `$VPIR_OUT/<jobid>.<feature>.jsonl`; the files behind the paper are in the companion repository under `results/vpir/` and `results/vpir-batch/`.

## Tests and the original benchmark

```bash
cargo test --release              # unit tests
cargo test --release -- --ignored # end-to-end test
cargo test --release --test batched # batched proof: completeness, exact decryption, rejection of tampered answers
BENCH_SHAPES=1:8192 cargo bench   # criterion benchmark at one t:h shape (all shapes without the variable)
```

## Code structure

- `arith`: the fields, (cyclotomic) polynomial rings, NTT and linear algebra.
- `rlwe`: Regev-style RLWE encryption, sample extraction and decryption.
- `protocol/sumcheck`: the sumcheck protocol for a product of linear sumchecks, after Libra.
- `protocol/prover`, `protocol/verifier`: the argument for the matrix-vector product (`prove` / `verify`) and its batched form for k queries (`prove_batched` / `verify_batched`).
- `protocol/batch`: the pieces both sides of the batched protocol share: statement absorption, the batching challenge and output extraction.
- `protocol/transcript`: a Fiat-Shamir transcript over BLAKE3.
- `protocol/pcs`: the wrapper around the WHIR polynomial commitment.
- `bin/paper_bench.rs`: the timing harness described above; `benches/bench.rs`: the criterion benchmark of the original library.
