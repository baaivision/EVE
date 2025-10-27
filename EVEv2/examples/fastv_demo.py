#!/usr/bin/env python3
"""
FastV Demo Script for EVEv2

This script demonstrates how to use FastV token pruning for accelerated inference
with EVEv2 models.
"""

import argparse
import time
import torch
from PIL import Image

# Add EVE to path
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eve.model.builder import load_pretrained_model
from eve.mm_utils import process_images, tokenizer_image_token
from eve.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from eve.conversation import conv_templates


def run_inference(model, tokenizer, image_processor, image_path, query, use_fastv=False):
    """Run inference with or without FastV."""

    # Load and process image
    image = Image.open(image_path).convert('RGB')
    image_tensor = process_images([image], image_processor, None)[0]
    image_tensor = image_tensor.unsqueeze(0).half().cuda()

    # Prepare prompt
    prompt = DEFAULT_IMAGE_TOKEN + '\n' + query

    conv = conv_templates["qwen_2"].copy()
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    full_prompt = conv.get_prompt()

    # Tokenize
    input_ids = tokenizer_image_token(full_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
    input_ids = input_ids.unsqueeze(0).cuda()

    # Generate
    start_time = time.time()

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            max_new_tokens=512,
            use_cache=True
        )

    end_time = time.time()

    # Decode output
    output_text = tokenizer.batch_decode(
        output_ids[:, input_ids.shape[1]:],
        skip_special_tokens=True
    )[0].strip()

    inference_time = end_time - start_time

    return output_text, inference_time


def main():
    parser = argparse.ArgumentParser(description="FastV Demo for EVEv2")
    parser.add_argument("--model-path", type=str, required=True, help="Path to EVE model")
    parser.add_argument("--model-type", type=str, default="qwen2", choices=["qwen2", "llama3"])
    parser.add_argument("--image-file", type=str, required=True, help="Path to input image")
    parser.add_argument("--query", type=str, default="Describe this image in detail.", help="Query text")

    # FastV options
    parser.add_argument("--compare", action="store_true", help="Compare with and without FastV")
    parser.add_argument("--fastv-prune-start-layer", type=int, default=2, help="Layer to start pruning")
    parser.add_argument("--fastv-prune-ratio", type=float, default=0.5, help="Ratio of tokens to keep")

    args = parser.parse_args()

    print("=" * 80)
    print("FastV Demo for EVEv2")
    print("=" * 80)
    print(f"Model: {args.model_path}")
    print(f"Image: {args.image_file}")
    print(f"Query: {args.query}")
    print()

    if args.compare:
        # Run comparison
        print("Running comparison between standard inference and FastV...")
        print()

        # 1. Standard inference
        print("-" * 80)
        print("Standard Inference (without FastV)")
        print("-" * 80)

        tokenizer, model, image_processor, _ = load_pretrained_model(
            args.model_path,
            args.model_type,
            use_fastv=False
        )

        output_standard, time_standard = run_inference(
            model, tokenizer, image_processor, args.image_file, args.query
        )

        print(f"Output: {output_standard}")
        print(f"Time: {time_standard:.2f}s")
        print()

        # Clear GPU memory
        del model
        torch.cuda.empty_cache()

        # 2. FastV inference
        print("-" * 80)
        print(f"FastV Inference (K={args.fastv_prune_start_layer}, R={args.fastv_prune_ratio})")
        print("-" * 80)

        tokenizer, model, image_processor, _ = load_pretrained_model(
            args.model_path,
            args.model_type,
            use_fastv=True,
            fastv_prune_start_layer=args.fastv_prune_start_layer,
            fastv_prune_ratio=args.fastv_prune_ratio
        )

        output_fastv, time_fastv = run_inference(
            model, tokenizer, image_processor, args.image_file, args.query
        )

        print(f"Output: {output_fastv}")
        print(f"Time: {time_fastv:.2f}s")
        print()

        # Show comparison
        print("=" * 80)
        print("Comparison Results")
        print("=" * 80)
        print(f"Standard Time: {time_standard:.2f}s")
        print(f"FastV Time:    {time_fastv:.2f}s")
        print(f"Speedup:       {time_standard/time_fastv:.2f}x")
        print(f"Time Saved:    {time_standard - time_fastv:.2f}s ({(1 - time_fastv/time_standard)*100:.1f}%)")
        print()

    else:
        # Run with FastV only
        print("Loading model with FastV enabled...")

        tokenizer, model, image_processor, _ = load_pretrained_model(
            args.model_path,
            args.model_type,
            use_fastv=True,
            fastv_prune_start_layer=args.fastv_prune_start_layer,
            fastv_prune_ratio=args.fastv_prune_ratio
        )

        print()
        print("-" * 80)
        print("Running inference with FastV...")
        print("-" * 80)

        output, inference_time = run_inference(
            model, tokenizer, image_processor, args.image_file, args.query
        )

        print(f"Output: {output}")
        print(f"Time: {inference_time:.2f}s")
        print()


if __name__ == "__main__":
    main()
