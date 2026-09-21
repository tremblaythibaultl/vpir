#!/bin/bash
#SBATCH --job-name=pdr-vpir-r2
#SBATCH --cpus-per-task=48
#SBATCH --mem=250G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Round 2 sized by chunk length, the shapes of the paper's timing table: D^T is ell x m with
# ell = 512 coefficients (1,536-byte chunks at 24 bits per coefficient), m the padded chunk count,
# at d = 2^12. One block of the encrypted one-hot vector per 4,096 chunks.
#   sbatch --account=<account> scripts/bench_r2_chunks.sbatch
set -euo pipefail
module load StdEnv/2023 rust/1.85.0
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$SLURM_CPUS_PER_TASK}
SRC=${VPIR_SRC:-$SLURM_SUBMIT_DIR}
OUT=${VPIR_OUT:-$SRC/results}
mkdir -p "$OUT"
cp -r "$SRC" "$SLURM_TMPDIR/vpir" && cd "$SLURM_TMPDIR/vpir"
cargo build --release --offline --bin paper_bench --features d12 --target-dir target-d12 2>&1 | tail -1
run() { "target-d12/release/paper_bench" "$@" 2>>"$OUT/$SLURM_JOB_ID.log" >>"$OUT/$SLURM_JOB_ID.d12.jsonl"; }
REPS=${REPS:-5}
run 2 64 1 24 16777216 --onehot            # smoke
for t in 1 2 4 32; do run $t 512 $REPS 24 16777216 --onehot; done   # NFCorpus, SciFact, 1e4, 1e5 chunk counts
run 256 512 1 24 16777216 --onehot          # 1e6 chunks, one repetition
echo done
