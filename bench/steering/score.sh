#!/bin/bash
set -eu
docker run --rm --network none -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -v "$PWD:/work:ro" -v "${1:?private voice directory}:/clips:ro" -w /work \
  --entrypoint python voxcpm2-lab:gpu bench/steering/similarity.py >.lab/sim
.venv/bin/python bench/steering/analyze.py "${2:?output directory}"
