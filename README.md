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
paper_bench <t> <h> <reps> <log2_p> <entry_bound> [--onehot]
```

multiplies an `h x (t * D)` plaintext matrix with entries uniform in `[0, entry_bound)` by an encrypted vector with the same bound, under plaintext modulus `2^log2_p`, `reps` times. Round 1 on SciFact is `t = 1, h = 8192` with `log2_p = 13, entry_bound = 2` at b = 2 (feature `d10`) or `log2_p = 15, entry_bound = 4` at b = 3 (feature `d11`). Round 2 on a corpus of `m` chunks is `t = ceil(m / 4096), h = 512, log2_p = 24, entry_bound = 2^24 --onehot` (feature `d12`). Every decrypted result is asserted equal to the plaintext product mod p, so a run also validates the noise level of its parameter set.

The binary prints one JSON object on stdout per run and progress on stderr. Fields: the parameters (`D, K, log2_sigma, t, h, log2_p, entry_bound, onehot, threads, reps`), the one-time server preprocessing time, medians over the repetitions of key generation plus encryption, the homomorphic product alone (`matvec_s`), product plus proof (`prove_s`), verification and decryption, and the proof, upload and response sizes in bytes. The response size is what this implementation sends, one ring element per output row; the paper reports the packed response, cf. `analysis/cost_table.py` in the companion repository of the paper, which turns these files into the rows of the timing table.

Thread count is `RAYON_NUM_THREADS`. The paper's numbers are medians of 5 on 48 threads of an AMD EPYC 9654; the 10^6-row shapes are one repetition, and the d = 2^11 one has a working set above one socket's memory and was run with `numactl --interleave=all` on a whole node.

## Cluster scripts

`scripts/` holds the SLURM scripts we used. `stage_cluster.sh` copies the checkout to the cluster and vendors the crate graph on the login node so that jobs build offline; `bench.sbatch` builds the three features and runs the smoke shapes, the Round-1 shapes (h in 4096, 8192, 16384, 131072 at `d10` and `d11`) and the abstract-length Round-2 shapes, with `BIG=1` for 10^6 rows; `bench_r2_chunks.sbatch` runs the chunk-length Round-2 shapes of the paper's table; `criterion.sbatch` cross-checks `paper_bench` against the original criterion benchmark at one shape. Results land in `$VPIR_OUT/<jobid>.<feature>.jsonl`; the files behind the paper are in the companion repository under `results/vpir/`.

## Tests and the original benchmark

```bash
cargo test --release              # unit tests
cargo test --release -- --ignored # end-to-end test
BENCH_SHAPES=1:8192 cargo bench   # criterion benchmark at one t:h shape (all shapes without the variable)
```

## Code structure

- `arith`: the fields, (cyclotomic) polynomial rings, NTT and linear algebra.
- `rlwe`: Regev-style RLWE encryption, sample extraction and decryption.
- `protocol/sumcheck`: the sumcheck protocol for a product of linear sumchecks, after Libra.
- `protocol/prover`, `protocol/verifier`: the argument for the matrix-vector product.
- `protocol/transcript`: a Fiat-Shamir transcript over BLAKE3.
- `protocol/pcs`: the wrapper around the WHIR polynomial commitment.
- `bin/paper_bench.rs`: the timing harness described above; `benches/bench.rs`: the criterion benchmark of the original library.
