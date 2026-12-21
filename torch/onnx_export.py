"""Export a local three-input text classifier without downloading weights."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import onnx
import torch


INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
MAX_LENGTH = 128


class LogitsWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def export_text_classifier(model, example_inputs, output_path: Path) -> None:
    """Export a supplied model; refuse to replace an existing output file."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    if any(name not in example_inputs for name in INPUT_NAMES):
        raise ValueError("example inputs must include input_ids, attention_mask and token_type_ids")
    tensors = tuple(example_inputs[name] for name in INPUT_NAMES)
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.int64 or t.ndim != 2 for t in tensors):
        raise ValueError("example inputs must be two-dimensional int64 tensors")
    if len({tuple(t.shape) for t in tensors}) != 1:
        raise ValueError("example inputs must have matching shapes")
    dynamic_axes = {name: {0: "batch", 1: "sequence"} for name in INPUT_NAMES}
    dynamic_axes["logits"] = {0: "batch"}
    wrapper = LogitsWrapper(model.eval()).eval()
    fd, temporary = tempfile.mkstemp(prefix=".onnx-export-", suffix=".onnx", dir=output_path.parent)
    os.close(fd)
    try:
        torch.onnx.export(
            wrapper, tensors, temporary, input_names=list(INPUT_NAMES), output_names=["logits"],
            dynamic_axes=dynamic_axes, opset_version=17, do_constant_folding=True, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(temporary))
        # Atomic creation without overwriting a file that appeared during export.
        os.link(temporary, output_path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label0", required=True)
    parser.add_argument("--label1", required=True)
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error("model directory does not exist")
    if not args.label0.strip() or not args.label1.strip() or args.label0 == args.label1:
        parser.error("labels must be nonempty and distinct")
    if args.output_dir.exists():
        parser.error("output directory already exists")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    if model.config.num_labels != 2:
        parser.error("model must have exactly two output labels")
    example = tokenizer(["테스트 문장입니다"], return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_LENGTH)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    export_text_classifier(model, example, args.output_dir / "model.onnx")
    tokenizer.save_pretrained(str(args.output_dir))
    (args.output_dir / "labels.json").write_text(
        json.dumps({"0": args.label0, "1": args.label1}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
