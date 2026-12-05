This repo holds code that implements a maliciously-secure (verifiable) Private Information Retrieval (PIR) protocol.
This code is an adaptation of that at [matvecmul](https://github.com/tremblaythibaultl/matvecmul).

__WARNING__ : This code was developped for academic purposes and is not ready for production use.

### Build
The build process mainly relies on Rust and has been tested on MacOS with ARM64 and Linux with AMD64.

#### Requirements

- [Rust](https://rust-lang.org/tools/install/)
- [Python](https://www.python.org/downloads/) (optional)

#### Instructions
To build the project, make sure Rust is properly installed and the repository is properly cloned.
Then, it suffices to run
```bash
cargo build --release
```
from the project's root directory.

### Tests and benchmarks
The project comes with unit and end-to-end tests as well as exhaustive benchmarks.
To execute the unit tests, run
```bash
cargo test --release
```

The end-to-end test can be executed with
```bash
cargo test --release -- --ignored
``` 

To reproduce the results presented in the paper, one may run the provided benchmarks by executing 
```bash
cargo bench | tee <filename>
```
from the project root. This will save the benchmark results to the `<filename>` file.

The digest well-formedness proof can be timed for a single database size with
```bash
cargo run --release --example digest -- <log_d> <log_m> <log_n> <log_p>
```
where the database has $2^{\texttt{log\_m}}$ rows of $2^{\texttt{log\_n} + \texttt{log\_d}}$ entries in $[0, 2^{\texttt{log\_p}})$.

#### Comparison with prior work
The comparison with prior work uses the preprocessing setting of the protocol with the second parameter set below ($d = 2048$, $p = 2^{24}$, $\sigma = 6.4$).
It is reproduced by a single end-to-end run:
```bash
RUSTFLAGS="-C target-cpu=native" cargo run --release --example comparison -- <log_m> <log_n> [reps]
```
where the database has $2^{\texttt{log\_m}}$ rows of $2^{\texttt{log\_n} + 11}$ entries of 24 bits, and a record is a column of the database.

- `13 7` is the 6 GiB database of the comparison table ($2^{18}$ records of 24 KiB). It needs 384 GiB of memory.
- `6 7` is a 48 MiB database with the same number of records. It runs in about 15 seconds on a laptop and needs 4 GB of memory.

The comparison table was measured on a node with two AMD EPYC 9654 processors (192 cores) and 768 GB of memory, with 48 threads pinned to every fourth core:
```bash
RAYON_NUM_THREADS=48 taskset -c 0-191:4 ./target/release/examples/comparison 13 7 3
```
One repetition takes 15 to 21 minutes there.
The run prints one line of timings per repetition, then a summary with one line per row of the comparison table, computed from the medians.
Timings of the commitment and of the proofs vary by up to a factor of two between repetitions and between nodes, and proof sizes vary by about 1% from one query to the next.

The run goes through the three phases of the protocol and checks that the decrypted record is the right one:

1. offline, once per database: the server commits to the database, proves that the digest is well formed, and computes the hint for public query masks along with a proof of its correctness;
2. once per client: the client verifies the digest and the hint, and stores them;
3. online: the client sends the bodies of its encrypted query, the server answers with a proof, and the client verifies the proof and decrypts the record.

### Code structure

- The [`arith`](src/arith) module defines the fields used in the protocol and provides arithmetic primitives related to (cyclotomic) polynomial rings and linear algebra.
- The [`rlwe`](src/rlwe) module provides basic functionalities related to Regev-style Ring-LWE encryption, including encryption under a given mask and decryption of an answer from a stored hint, as used in the preprocessing setting.
- The [`protocol`](src/protocol) module is divided into several submodules, as follows:
    - [`sumcheck`](src/protocol/sumcheck) provides an implementation of the sumcheck protocol for a product of linear sumchecks, inspired by the [Libra](https://doi.org/10.1007/978-3-030-26954-8_24) paper;
    - [`prover`](src/protocol/prover) and [`verifier`](src/protocol/verifier) respectively implement the SNARG protocol prover and verifier, as described in the paper. `Prover::preprocess` is the offline phase: it commits to the database once and outputs the public `Digest`. The verifier never sees the database: it holds the `Digest` only, and every proof is verified against the commitment it contains;
    - [`digest`](src/protocol/digest.rs) implements the digest well-formedness proof. `Prover::prove_digest` proves that the `Digest` commits to the NTT representation of a database whose entries all lie in $[0, p)$, and `Verifier::verify_digest` is the one-time check run by a client before it issues any query;
    - [`logup`](src/protocol/logup.rs) provides the layered sum-check for sums of fractions used by the range check of the digest well-formedness proof;
    - [`transcript`](src/protocol/transcript/) implements a Fiat-Shamir transcript using BLAKE3;
    - [`pcs`](src/protocol/pcs/) provides a wrapper around the [WHIR](https://github.com/WizardOfMenlo/whir) polynomial commitment scheme.

### Cryptographic parameters
Two parameter sets are used. In both, $q = 2^{64} - 2^{32} + 1$ and the RLWE rank is $\kappa = 1$.

| Setting | $d$ | $p$ | $\sigma$ | Entry point |
| --- | --- | --- | --- | --- |
| Standalone evaluation | $1024$ | $16$ | $2^{33}$ | [`bench.rs`](benches/bench.rs) |
| Comparison with prior work | $2048$ | $2^{24}$ | $6.4$ | [`comparison.rs`](examples/comparison.rs) |

Parameters related to the finite fields ($q$, extension degree) are defined in [`field.rs`](src/arith/field.rs).
The RLWE rank and the two error standard deviations (`SIGMA_STANDALONE`, `SIGMA_COMPARISON`) are defined in the [`rlwe`](src/rlwe/mod.rs) module, and the standard deviation is an argument of the encryption functions.
The ring degree, the plaintext modulus and the database dimensions are defined at the top of each entry point.

There is no need to change the parameters to reproduce the results presented in the paper.
Executing the benchmark routine as described above will iterate through all parameter sets of the standalone evaluation, and the `comparison` example runs the second setting.
