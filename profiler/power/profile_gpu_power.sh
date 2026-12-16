#!/bin/bash

devices=()
if [[ -n ${GPU_IDS:-} ]]; then
  devices=(-i "$GPU_IDS")
fi
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw \
  --format=csv,noheader,nounits -lms 1000 "${devices[@]}" > gpu_power_log.txt
