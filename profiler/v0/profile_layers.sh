#!/bin/bash

#####################  Profile non-attention layers  #####################

: "${HARDWARE:?Set HARDWARE to the output label under perf_models}"
python3 -m profiler.layers.main \
  --hardware "$HARDWARE" \
  --model "meta-llama/Llama-3.1-8B" \
  --num-layers 1 \
  --tp-size "1, 2" \
  --warmup 10 \
  --repeat 30 \
  --max-len 10 \
  --device cuda
