#!/usr/bin/env python3
"""
Run vLLM offline inference smoke test with a given model.
Run INSIDE the container. Outputs JSON with result.

Usage:
    python3 run_offline_inference.py --model /data/models/Qwen3-0.6B [--tp 1] [--extra-args '...']
"""

import argparse
import json
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description="vLLM offline inference test")
    parser.add_argument("--model", required=True, help="Model path")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--max-batched-tokens", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    args = parser.parse_args()

    result = {
        "status": "FAIL",
        "model": args.model,
        "tensor_parallel_size": args.tp,
        "output_sample": None,
        "error": None,
        "traceback": None,
    }

    try:
        from vllm import LLM, SamplingParams

        prompts = ["Hello, my name is"]
        sampling_params = SamplingParams(max_tokens=10, temperature=0.0)

        llm_kwargs = dict(
            model=args.model,
            tensor_parallel_size=args.tp,
            max_num_batched_tokens=args.max_batched_tokens,
            max_num_seqs=args.max_num_seqs,
        )
        if args.trust_remote_code:
            llm_kwargs["trust_remote_code"] = True

        llm = LLM(**llm_kwargs)
        outputs = llm.generate(prompts, sampling_params)

        generated = outputs[0].outputs[0].text
        result["status"] = "PASS"
        result["output_sample"] = generated
        result["prompt"] = prompts[0]

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()

    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
