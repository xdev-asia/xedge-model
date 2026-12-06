#!/usr/bin/env bash
# Chuyển một model Hugging Face (tên trên Hub hoặc thư mục đã gộp LoRA) sang .litertlm, trọng số 4-bit.
#   scripts/convert.sh google/gemma-4-E2B-it out/gemma-4-e2b
# Đã đo trên M3 Max 36 GB (2026-12-06): Qwen3-0.6B 4 phút / đỉnh 26 GB; Gemma 4 E2B 20 phút / đỉnh 49 GB (dùng swap).
set -euo pipefail
MODEL="$1"
OUT="$2"
# Mặc định của bộ chuyển đổi là 32771 (32768 + 3); 8195 theo cùng quy ước cho ngữ cảnh 8192 token, để bớt RAM.
CACHE_LENGTH="${CACHE_LENGTH:-8195}"
litert-torch export_hf "$MODEL" --output_dir="$OUT" --quantization_recipe=dynamic_wi4b32_afp32 --cache_length="$CACHE_LENGTH"
