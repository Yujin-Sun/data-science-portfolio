"""Local ONNX Runtime sentiment inference based on the recorded exercise."""

import argparse
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel, ConfigDict, Field


MAX_LENGTH = 128
MAX_TEXT_CHARS = 2000
SUPPORTED_INPUTS = {"input_ids", "attention_mask", "token_type_ids"}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS, strict=True)


class SentimentRunner:
    """Turn one text into a binary prediction using an injected local session."""

    def __init__(self, tokenizer, session, labels):
        if not isinstance(labels, dict) or set(labels) != {"0", "1"}:
            raise ValueError("labels must have exactly the keys 0 and 1")
        if any(not isinstance(labels[k], str) or not labels[k].strip() for k in ("0", "1")):
            raise ValueError("labels must be nonempty text")
        if labels["0"] == labels["1"]:
            raise ValueError("labels must be distinct")
        inputs = list(session.get_inputs())
        names = [item.name for item in inputs]
        if len(set(names)) != len(names) or not {"input_ids", "attention_mask"}.issubset(names):
            raise ValueError("model must accept input_ids and attention_mask")
        if not set(names).issubset(SUPPORTED_INPUTS):
            raise ValueError("model has unsupported inputs")
        if any(item.type != "tensor(int64)" for item in inputs):
            raise ValueError("model inputs must be int64 tensors")
        self.tokenizer = tokenizer
        self.session = session
        self.labels = {key: labels[key] for key in ("0", "1")}
        self.input_names = names

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
            raise ValueError("text must not be blank and must be at most 2000 characters")
        batch = self.tokenizer(
            [text.strip()], return_tensors="np", padding=True,
            truncation=True, max_length=MAX_LENGTH,
        )
        if any(name not in batch for name in self.input_names):
            raise ValueError("tokenizer did not provide every model input")
        feeds = {name: np.asarray(batch[name], dtype=np.int64) for name in self.input_names}
        shapes = {value.shape for value in feeds.values()}
        if len(shapes) != 1 or any(value.ndim != 2 or value.shape[0] != 1 for value in feeds.values()):
            raise ValueError("tokenizer inputs must have the same single-example shape")
        logits = np.asarray(self.session.run(["logits"], feeds)[0], dtype=np.float64)
        if logits.shape != (1, 2) or not np.isfinite(logits).all():
            raise ValueError("model must return two finite logits for one example")
        values = logits[0] - logits[0].max()
        probabilities = np.exp(values)
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        return {
            "label": self.labels[str(index)],
            "score": float(probabilities[index]),
            "probabilities": {self.labels[str(i)]: float(value) for i, value in enumerate(probabilities)},
        }


def load_local_runner(model_dir: Path) -> SentimentRunner:
    """Load files already present locally; do not fetch a model or tokenizer."""
    model_dir = Path(model_dir)
    model_file = model_dir / "model.onnx"
    labels_file = model_dir / "labels.json"
    if not model_file.is_file() or not labels_file.is_file():
        raise FileNotFoundError("model.onnx and labels.json are required in the model directory")
    import onnxruntime as ort
    from transformers import AutoTokenizer

    labels = json.loads(labels_file.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    return SentimentRunner(tokenizer, session, labels)


def create_app(runner: SentimentRunner) -> FastAPI:
    app = FastAPI(title="Local ONNX sentiment inference")

    @app.get("/health")
    def health():
        return {"status": "ok", "classes": [runner.labels["0"], runner.labels["1"]]}

    @app.post("/predict")
    def predict(request: PredictionRequest):
        try:
            return runner.predict(request.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(create_app(load_local_runner(args.model_dir)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
