#!/bin/bash
#SBATCH --job-name=pdr-vpir-batch
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Batched top-k Round 2 (paper appendix, "Batched Top-k Retrieval" and the elapsed-time table):
# k = 1 and k = 5 one-hot queries answered under one proof, at d = 2^12 with ell = 512, on corpora of
# 2^18 and 2^19 chunks (t = 64 and 128 blocks of 4,096 one-hot columns). Submit from the vpir checkout
# on the cluster after `bash scripts/stage_cluster.sh` (the build is offline):
#   sbatch --account=<account> scripts/bench_batch.sbatch
# The Round-1 shapes of the same table (2^18 and 2^19 rows at d = 2^11) run with bench.sbatch:
#   SHAPES="d11 1 262144 5 15 4;d11 1 524288 5 15 4" sbatch --account=<account> scripts/bench.sbatch
# (set --mem to the shape; see the header of bench.sbatch).
# Output: $VPIR_OUT/<jobid>.d12.jsonl (one JSON object per shape, field "k") and <jobid>.log.
set -euo pipefail
module load StdEnv/2023 rust/1.85.0
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$SLURM_CPUS_PER_TASK}
export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
SRC=${VPIR_SRC:-$SLURM_SUBMIT_DIR}
OUT=${VPIR_OUT:-$SRC/results}
mkdir -p "$OUT"
cp -r "$SRC" "$SLURM_TMPDIR/vpir" && cd "$SLURM_TMPDIR/vpir"
cargo build --release --offline --bin paper_bench --features d12 --target-dir target-d12 2>&1 | tail -2
run() { # t h reps log2p bound [--onehot] [--k n] [--tamper-check]
  echo "=== d12 $*" >>"$OUT/$SLURM_JOB_ID.log"
  "target-d12/release/paper_bench" "$@" 2>>"$OUT/$SLURM_JOB_ID.log" >>"$OUT/$SLURM_JOB_ID.d12.jsonl"
}
REPS=${REPS:-5}
# Smoke (small shape): k = 1, then k = 5 with both negative checks (each answer altered after the fact,
# and a cheating prover per answer); the binary asserts verification and exact decryption of all k.
run 2 64 1 24 16777216 --onehot
run 2 64 1 24 16777216 --onehot --k 5 --tamper-check
echo smoke ok
# Round 2, h = 512 rows, t blocks of 4,096 one-hot columns.
for t in 64 128; do
  run $t 512 $REPS 24 16777216 --onehot
  run $t 512 $REPS 24 16777216 --onehot --k 5
done
echo done
