from pathlib import Path
import json
import shutil
from types import SimpleNamespace
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np
import onnxruntime as ort
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch"))
from onnx_export import export_text_classifier
from onnx_sentiment import SentimentRunner, create_app, load_local_runner


class TinyClassifier(torch.nn.Module):
    """A synthetic classifier, not trained weights or a real dataset."""

    def forward(self, input_ids, attention_mask, token_type_ids):
        total = ((input_ids + token_type_ids) * attention_mask).float().sum(dim=1)
        return SimpleNamespace(logits=torch.stack((-total, total), dim=1))


class TinyTokenizer:
    def __call__(self, texts, **kwargs):
        return {
            "input_ids": np.asarray([[1, 2, 3]], dtype=np.int64),
            "attention_mask": np.asarray([[1, 1, 1]], dtype=np.int64),
            "token_type_ids": np.asarray([[0, 0, 0]], dtype=np.int64),
        }


class CountingSession:
    def __init__(self, session):
        self.session = session
        self.calls = 0

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, *args):
        self.calls += 1
        return self.session.run(*args)


class OnnxSentimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temporary.name) / "synthetic.onnx"
        cls.model = TinyClassifier().eval()
        cls.inputs = {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.int64),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.int64),
            "token_type_ids": torch.tensor([[0, 0, 0]], dtype=torch.int64),
        }
        export_text_classifier(cls.model, cls.inputs, cls.path)
        cls.session = ort.InferenceSession(str(cls.path), providers=["CPUExecutionProvider"])
        cls.runner = SentimentRunner(TinyTokenizer(), cls.session, {"0": "negative", "1": "positive"})
        cls.client = TestClient(create_app(cls.runner))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_synthetic_export_agrees_with_pytorch_for_multiple_shapes(self):
        for ids in [[[1, 2, 3]], [[1, 1], [2, 2]]]:
            inputs = {
                "input_ids": torch.tensor(ids, dtype=torch.int64),
                "attention_mask": torch.ones_like(torch.tensor(ids, dtype=torch.int64)),
                "token_type_ids": torch.zeros_like(torch.tensor(ids, dtype=torch.int64)),
            }
            expected = self.model(**inputs).logits.detach().numpy()
            actual = self.session.run(["logits"], {key: value.numpy() for key, value in inputs.items()})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_api_returns_consistent_binary_probabilities(self):
        self.assertEqual(self.client.get("/health").json()["classes"], ["negative", "positive"])
        response = self.client.post("/predict", json={"text": "example"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["label"], "positive")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)
        self.assertEqual(result["score"], result["probabilities"]["positive"])

    def test_invalid_requests_do_not_reach_model(self):
        session = CountingSession(self.session)
        client = TestClient(create_app(SentimentRunner(TinyTokenizer(), session, {"0": "negative", "1": "positive"})))
        for payload in [{"text": " "}, {"text": ""}, {"text": "a" * 2001}, {"text": 1}, {"text": "ok", "extra": 1}]:
            self.assertEqual(client.post("/predict", json=payload).status_code, 422)
        self.assertEqual(session.calls, 0)

    def test_bad_labels_and_missing_model_are_rejected(self):
        with self.assertRaises(ValueError):
            SentimentRunner(TinyTokenizer(), self.session, {"0": "same", "1": "same"})
        with self.assertRaises(FileNotFoundError):
            load_local_runner(Path(self.temporary.name) / "missing")

    def test_local_model_and_tokenizer_load_without_download(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copyfile(self.path, root / "model.onnx")
            (root / "labels.json").write_text(json.dumps({"0": "negative", "1": "positive"}), encoding="utf-8")
            core = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2}, unk_token="[UNK]"))
            core.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]",
                model_input_names=["input_ids", "attention_mask", "token_type_ids"],
            )
            tokenizer.save_pretrained(str(root))
            runner = load_local_runner(root)
            self.assertEqual(runner.predict("hello")["label"], "positive")

    def test_export_will_not_overwrite_existing_file(self):
        previous = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            export_text_classifier(self.model, self.inputs, self.path)
        self.assertEqual(self.path.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
