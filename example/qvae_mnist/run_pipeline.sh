#!/bin/bash
# Example script to run run_pipeline.py with arguments

# Locate the entry point next to this script. Data paths remain caller-relative.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
exec python "$script_dir/run_pipeline.py" \
  --model-type QVAE \
  --name mnist \
  --data-path ./data \
  --batch-size 256 \
  --epochs 10 \
  --lr 8e-4 \
  --bm-lr 8e-4 \
  --sampler-type sa \
  --loss-type bernoulli \
  --feature-type q \
  --mlp-hidden-dims 256 128 \
  --mlp-output-dim 10 \
  --mlp-lr 8e-5 \
  --mlp-epochs 100 \
  --compute_energy \
  "$@"