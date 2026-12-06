"""Merge a LoRA adapter into its base model and save a full model directory.

The merged directory is what eval/eval_tools.py scores and what scripts/convert.sh turns into a .litertlm file.

  python train/merge_lora.py --adapter runs/e2b-lora/adapter --out runs/e2b-lora/merged
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-E2B-it")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.out)
    # The processor carries the tokenizer, chat template and the image and audio preprocessing the converter needs.
    AutoProcessor.from_pretrained(args.model).save_pretrained(args.out)
    print(f"merged model saved to {args.out}")


if __name__ == "__main__":
    main()
