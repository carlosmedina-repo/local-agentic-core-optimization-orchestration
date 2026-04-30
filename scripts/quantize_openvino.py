"""
Offline INT4 weight compression flow (OpenVINO + NNCF).

Example:
  python scripts/quantize_openvino.py \
    --model-id Qwen/Qwen2.5-3B-Instruct \
    --output-dir ./models/qwen2.5-3b-instruct-int4
"""

from __future__ import annotations

import argparse


def main(model_id: str, output_dir: str):
    try:
        from optimum.intel.openvino import OVModelForCausalLM
        from transformers import AutoTokenizer
        import nncf
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Install extras for quantization: pip install optimum-intel transformers nncf"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = OVModelForCausalLM.from_pretrained(
        model_id,
        export=True,
        compile=False,
    )
    compressed = nncf.compress_weights(model.model, mode=nncf.CompressWeightsMode.INT4_SYM)
    model.model = compressed
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved INT4 model to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    main(args.model_id, args.output_dir)
