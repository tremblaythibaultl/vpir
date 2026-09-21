#!/bin/bash
#SBATCH --job-name=pdr-vpir
#SBATCH --cpus-per-task=48
#SBATCH --mem=250G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# Timing table of the paper: all three parameter sets at every shape, on one 48-core slice of a
# dual-socket AMD EPYC 9654 node (the Zen 4 core of an hpc7a.24xlarge). Submit from the vpir
# checkout on the cluster after `bash scripts/stage_cluster.sh` (the build is offline):
#   sbatch --account=<account> scripts/bench.sbatch
# Variables: REPS (default 5), BIG=1 adds the 10^6-row shapes (one repetition, needs --mem=720G),
# ONLY_BIG=1 runs only those, SHAPES="d11 1 1048576 1 15 4;d12 2 512 1 24 16777216 --onehot" runs
# exactly those lines, PREFIX="numactl --interleave=all" spreads a working set larger than one
# socket over both (the 10^6 rows at d=2^11 need it: run whole-node with
# --nodes=1 --exclusive --cpus-per-task=192 --mem=0 RAYON_NUM_THREADS=48).
# Output: $VPIR_OUT/<jobid>.<feature>.jsonl (one JSON object per shape) and <jobid>.log.
set -euo pipefail
module load StdEnv/2023 rust/1.85.0
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-$SLURM_CPUS_PER_TASK}
export CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
SRC=${VPIR_SRC:-$SLURM_SUBMIT_DIR}
OUT=${VPIR_OUT:-$SRC/results}
mkdir -p "$OUT"
cp -r "$SRC" "$SLURM_TMPDIR/vpir" && cd "$SLURM_TMPDIR/vpir"
for f in d10 d11 d12; do
  cargo build --release --offline --bin paper_bench --features $f --target-dir "target-$f" 2>&1 | tail -2
done
PREFIX=${PREFIX:-}
run() { # feature t h reps log2p bound [--onehot]
  local f=$1; shift
  $PREFIX "target-$f/release/paper_bench" "$@" 2>>"$OUT/$SLURM_JOB_ID.log" >>"$OUT/$SLURM_JOB_ID.$f.jsonl"
}
REPS=${REPS:-5}
if [ -n "${SHAPES:-}" ]; then
  IFS=";" read -ra LINES <<< "$SHAPES"; for L in "${LINES[@]}"; do run $L; done; echo done; exit 0
fi
if [ "${ONLY_BIG:-0}" != 1 ]; then
# Smoke: tiny shapes first; the binary asserts verification and exact decryption, so a wrong noise level fails here.
run d10 1 64 1 13 2
run d11 1 64 1 15 4
run d12 2 64 1 24 16777216 --onehot
echo smoke ok
# Round 1 at b=2 (d=2^10, p=2^13, |entries|<=1 -> bound 2) and at b=3 (d=2^11, p=2^15, bound 4).
for h in 4096 8192 16384 131072; do          # NFCorpus, SciFact, 1e4, 1e5 (padded rows)
  run d10 1 $h $REPS 13 2
  run d11 1 $h $REPS 15 4
done
# Round 2 at d=2^12 sized by the abstract length: D^T is (padded document length) x m; the encrypted
# vector is one-hot over m. The chunk-length shapes of the paper's table are in bench_r2_chunks.sbatch.
run d12 1 4096 $REPS 24 16777216 --onehot     # NFCorpus  m=3633  -> 1 block
run d12 2 4096 $REPS 24 16777216 --onehot     # SciFact   m=5183  -> 2 blocks
run d12 4 4096 $REPS 24 16777216 --onehot     # 1e4
run d12 32 4096 $REPS 24 16777216 --onehot    # 1e5
fi
# 1e6 rows: one repetition each, ~2^30 entries per matrix.
if [ "${BIG:-0}" = 1 ] || [ "${ONLY_BIG:-0}" = 1 ]; then
  run d10 1 1048576 1 13 2
  run d11 1 1048576 1 15 4
  run d12 256 4096 1 24 16777216 --onehot
fi
echo done
