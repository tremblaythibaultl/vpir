#!/bin/bash
# Copy this checkout to the cluster and vendor the crate graph on the login node (internet access)
# so that the jobs can build offline. Run locally:
#   VPIR_HOST=<ssh host> VPIR_DEST=/path/to/project/vpir bash scripts/stage_cluster.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
HOST=${VPIR_HOST:?set VPIR_HOST to the ssh host of the cluster}
DEST=${VPIR_DEST:?set VPIR_DEST to the destination directory on the cluster}
ssh "$HOST" "mkdir -p $DEST"
rsync -a --delete --exclude target --exclude 'target-*' --exclude results "$HERE/" "$HOST:$DEST/"
ssh "$HOST" "cd $DEST && module load StdEnv/2023 rust/1.85.0 && cargo fetch 2>&1 | tail -3 && echo staged"
