#!/bin/bash

#######################  Profile attention layers  #######################

: "${HARDWARE:?Set HARDWARE to the output label under perf_models}"
python -m profiler.attention.main \
  --model "meta-llama/Llama-3.1-8B" \
  --hardware "$HARDWARE" \
  --max-len 2048 \
  --tp-size "1, 2" \
  --warmup 10 \
  --repeat 50 \
  --device cuda
