"""Merge a LoRA adapter into its base model and save a full model directory.

The merged directory is what eval/eval_tools.py scores and what scripts/convert.sh turns into a .litertlm file.

  python train/merge_lora.py --adapter runs/e2b-lora/adapter --out runs/e2b-lora/merged
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

EXTRA_FILES = ["tokenizer*", "chat_template*", "processor_config.json", "preprocessor_config.json", "special_tokens_map.json"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out)
    # The converter also needs the tokenizer, chat template and processor config. They are copied as files because
    # loading the processor class requires torchvision, which nothing else here uses.
    source = Path(args.model) if Path(args.model).is_dir() else Path(snapshot_download(args.model, allow_patterns=EXTRA_FILES))
    for pattern in EXTRA_FILES:
        for file in source.glob(pattern):
            shutil.copy(file, Path(args.out) / file.name)
    print(f"merged model saved to {args.out}")


if __name__ == "__main__":
    main()
