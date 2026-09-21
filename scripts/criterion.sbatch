#!/bin/bash
#SBATCH --job-name=pdr-criterion
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Cross-check of paper_bench against the criterion bench of the original library at one shape
# (default: SciFact Round 1, t=1, h=8192, D=2^10, 48 threads). BENCH_SHAPES="t:h,..." selects
# shapes; GROUPS filters criterion groups.
#   sbatch --account=<account> scripts/criterion.sbatch
set -euo pipefail
module load StdEnv/2023 rust/1.85.0
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$SLURM_CPUS_PER_TASK}
export BENCH_SHAPES=${BENCH_SHAPES:-1:8192}
SRC=${VPIR_SRC:-$SLURM_SUBMIT_DIR}
OUT=${VPIR_OUT:-$SRC/results}
mkdir -p "$OUT"
cp -r "$SRC" "$SLURM_TMPDIR/vpir" && cd "$SLURM_TMPDIR/vpir"
cargo bench --offline --bench bench -- "${GROUPS:-prover_computation|verifier_computation|result_decryption|vector_encryption}" 2>&1 | tee "$OUT/criterion-$SLURM_JOB_ID.txt" | grep -E "time:|^[a-z_]+/"
echo done
