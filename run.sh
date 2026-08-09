#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-config/scientific.yaml}"
if [[ $# -gt 0 ]]; then
  shift
fi

accelerate launch --config_file accelerate_config_ddp.yaml main.py \
  --config "${CONFIG}" "$@"
