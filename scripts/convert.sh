#!/usr/bin/env bash
# Convert a Hugging Face model (Hub id, or a directory holding a LoRA-merged model) to .litertlm with 4-bit weights.
#   scripts/convert.sh google/gemma-4-E2B-it out/gemma-4-e2b
# Measured on an M3 Max with 36 GB RAM (2026-12-06): Qwen3-0.6B 4 min / 26 GB peak; Gemma 4 E2B 20 min / 49 GB peak
# (swapping); Gemma 4 E4B was killed at an 88 GB peak.
set -euo pipefail
MODEL="$1"
OUT="$2"
# The converter defaults to 32771 (32768 + 3); 8195 follows the same convention for an 8192-token context and needs less RAM.
CACHE_LENGTH="${CACHE_LENGTH:-8195}"
litert-torch export_hf "$MODEL" --output_dir="$OUT" --quantization_recipe=dynamic_wi4b32_afp32 --cache_length="$CACHE_LENGTH"
