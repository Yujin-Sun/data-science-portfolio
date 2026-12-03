import base64
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch"))
from dataset import CSVDataset, split_indices
from models import CIFAR10_CLASSES, Cifar10CNN, Cifar10Transfer
from model_serving import MAX_IMAGE_BYTES, create_app
from train import train_model

torch.set_num_threads(2)


class ModelTests(unittest.TestCase):
    def test_split_is_repeatable_and_disjoint(self):
        split = split_indices(50000)
        self.assertEqual(split, split_indices(50000))
        self.assertEqual([len(part) for part in split], [35000, 5000, 10000])
        self.assertEqual(len(set().union(*map(set, split))), 50000)
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertTrue(set(split[i]).isdisjoint(split[j]))

    def test_cnn_updates_weights_and_restores_evaluation_mode(self):
        torch.manual_seed(42)
        model = Cifar10CNN()
        before = model.features[0].weight.detach().clone()
        loader = DataLoader(TensorDataset(torch.rand(12, 3, 32, 32), torch.arange(12) % 10), batch_size=4)
        trained, loss, accuracy, history = train_model(model, loader, loader, torch.optim.SGD(model.parameters(), lr=0.01), epochs=1)
        self.assertFalse(torch.equal(before, trained.features[0].weight))
        self.assertFalse(trained.training)
        self.assertEqual(trained(torch.rand(2, 3, 32, 32)).shape, (2, 10))
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertEqual(len(history), 1)

    def test_dataset_missing_images_and_duplicate_ids_fail_early(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"id": str(i + 1), "label": label} for i, label in enumerate(CIFAR10_CLASSES)]
            def write_labels(values):
                with (root / "trainLabels.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=["id", "label"])
                    writer.writeheader()
                    writer.writerows(values)
            write_labels(rows)
            with self.assertRaises(FileNotFoundError):
                CSVDataset(root, transforms.ToTensor())
            folder = root / "train/train"
            folder.mkdir(parents=True)
            for row in rows:
                Image.new("RGB", (32, 32)).save(folder / f"{row['id']}.png")
            data = CSVDataset(root, transforms.ToTensor())
            self.assertEqual(len(data), 10)
            self.assertEqual(data[0][0].shape, (3, 32, 32))
            write_labels(rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                CSVDataset(root, transforms.ToTensor())


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        path = Path(cls.temporary.name) / "model.pt"
        model = Cifar10Transfer(weights=None)
        cls.checkpoint = {
            "model_class": "Cifar10Transfer", "model_name": "resnet_head",
            "class_names": CIFAR10_CLASSES, "state_dict": model.state_dict(),
            "preprocessing": "ResNet18_Weights.IMAGENET1K_V1.transforms()",
        }
        torch.save(cls.checkpoint, path)
        cls.client = TestClient(create_app(path))
        cls.client.__enter__()
        buffer = io.BytesIO()
        Image.new("RGB", (32, 32), color="green").save(buffer, format="PNG")
        cls.image = buffer.getvalue()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.temporary.cleanup()

    def test_health_and_class_order(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(len(health.json()["model_sha256"]), 64)
        self.assertEqual(self.client.get("/classes").json()["classes"], CIFAR10_CLASSES)

    def test_upload_and_base64_predictions_agree(self):
        upload = self.client.post("/predict", files={"file": ("test.png", self.image, "image/png")})
        encoded = base64.b64encode(self.image).decode("ascii")
        encoded_response = self.client.post("/predict/base64", json={"image_base64": encoded})
        self.assertEqual(upload.status_code, 200)
        self.assertEqual(encoded_response.status_code, 200)
        result = upload.json()
        self.assertIn(result["class_name"], CIFAR10_CLASSES)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertEqual(result, encoded_response.json())

    def test_invalid_inputs_are_rejected(self):
        for content in [b"", b"not an image"]:
            response = self.client.post("/predict", files={"file": ("test.png", content)})
            self.assertEqual(response.status_code, 400)
        response = self.client.post("/predict/base64", json={"image_base64": "not base64!"})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/predict", files={"file": ("huge.png", b"x" * (MAX_IMAGE_BYTES + 1))})
        self.assertEqual(response.status_code, 413)

    def test_unsupported_format_is_rejected(self):
        image = io.BytesIO()
        Image.new("RGB", (10, 10)).save(image, format="GIF")
        response = self.client.post("/predict", files={"file": ("test.gif", image.getvalue())})
        self.assertEqual(response.status_code, 415)

    def test_missing_checkpoint_fails_at_startup(self):
        with self.assertRaises(FileNotFoundError):
            with TestClient(create_app(Path(self.temporary.name) / "missing.pt")):
                pass

    def test_reordered_classes_fail_at_startup(self):
        invalid = {**self.checkpoint, "class_names": list(reversed(CIFAR10_CLASSES))}
        path = Path(self.temporary.name) / "wrong.pt"
        torch.save(invalid, path)
        with self.assertRaisesRegex(ValueError, "class names/order"):
            with TestClient(create_app(path)):
                pass


if __name__ == "__main__":
    unittest.main()
