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

### Code structure

- The [`arith`](src/arith) module defines the fields used in the protocol and provides arithmetic primitives related to (cyclotomic) polynomial rings and linear algebra.
- The [`rlwe`](src/rlwe) module provides basic functionalities related to Regev-style Ring-LWE encryption.
- The [`protocol`](src/protocol) module is divided into several submodules, as follows:
    - [`sumcheck`](src/protocol/sumcheck) provides an implementation of the sumcheck protocol for a product of linear sumchecks, inspired by the [Libra](https://doi.org/10.1007/978-3-030-26954-8_24) paper;
    - [`prover`](src/protocol/prover) and [`verifier`](src/protocol/verifier) respectively implement the SNARG protocol prover and verifier, as described in the paper. `Prover::preprocess` is the offline phase: it commits to the database once and outputs the public `Digest`. The verifier never sees the database: it holds the `Digest` only, and every proof is verified against the commitment it contains;
    - [`digest`](src/protocol/digest.rs) implements the digest well-formedness proof. `Prover::prove_digest` proves that the `Digest` commits to the NTT representation of a database whose entries all lie in $[0, p)$, and `Verifier::verify_digest` is the one-time check run by a client before it issues any query;
    - [`logup`](src/protocol/logup.rs) provides the layered sum-check for sums of fractions used by the range check of the digest well-formedness proof;
    - [`transcript`](src/protocol/transcript/) implements a Fiat-Shamir transcript using BLAKE3;
    - [`pcs`](src/protocol/pcs/) provides a wrapper around the [WHIR](https://github.com/WizardOfMenlo/whir) polynomial commitment scheme.

### Cryptographic parameters
Parameters related to the finite fields ($q$ extension degree) are defined in [`field.rs`](src/arith/field.rs).
Those specific to RLWE ciphertexts ($\sigma, \kappa$) are defined in the [`rlwe`](src/rlwe/mod.rs) module.
The rest are defined directly in the [`bench.rs`](benches/bench.rs) file.

There is no need to change the parameters to reproduce the results presented in the paper. 
Executing the benchmark routine as described above will iterate through all relevant parameter sets.
