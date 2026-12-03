"""Run the CNN, tuning, augmentation, and ResNet18 head experiments.

The experiment design is adapted from 20261202.ipynb. Validation loss controls
selection; the internal test split is used only after all candidates are fixed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import ResNet18_Weights

from dataset import CSVDataset, split_indices
from models import Cifar10CNN, Cifar10Transfer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ExperimentConfig:
    data_root: Path = PROJECT_ROOT / "data" / "cifar10"
    output: Path | None = None
    seed: int = 42
    device: str = "auto"
    baseline_epochs: int = 100
    cnn_epochs: int = 20
    head_epochs: int = 3
    resnet_batch: int = 64
    quick: bool = False
    skip_transfer: bool = False


def choose_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def make_loaders(root, train_ids, valid_ids, train_transform, valid_transform, batch_size, seed, shuffle=True):
    train_data = Subset(CSVDataset(root, train_transform), train_ids)
    valid_data = Subset(CSVDataset(root, valid_transform), valid_ids)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, valid_loader


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        count += len(labels)
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return loss_sum / count, correct / count


def train_model(model, train_loader, valid_loader, optimizer, epochs, patience=8, stage="cnn", use_scheduler=True):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    best_loss, best_accuracy, wait = float("inf"), 0.0, 0
    best_state = None
    history = []
    for epoch in range(epochs):
        if stage == "cnn":
            model.train()
        else:
            model.eval()  # Keep frozen backbone BatchNorm statistics fixed.
            model.backbone.fc.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        valid_loss, valid_accuracy = evaluate(model, valid_loader)
        history.append({
            "epoch": epoch + 1, "val_loss": valid_loss, "val_accuracy": valid_accuracy,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
        })
        print(f"{epoch + 1:03d}/{epochs} val_loss={valid_loss:.4f} val_accuracy={valid_accuracy:.4f}", flush=True)
        if valid_loss < best_loss:
            best_loss, best_accuracy, wait = valid_loss, valid_accuracy, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            wait += 1
        if use_scheduler:
            scheduler.step(valid_loss)
        if wait >= patience:
            break
    if best_state is None:
        raise RuntimeError("No valid model state was produced")
    model.load_state_dict(best_state)
    return model.cpu().eval(), best_loss, best_accuracy, history


def run_experiments(config: ExperimentConfig):
    torch.set_num_threads(2)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = choose_device(config.device)
    plain = transforms.ToTensor()
    normalized = transforms.Compose([plain, transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    augmented = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), normalized,
    ])
    full_data = CSVDataset(config.data_root, plain)
    if len(full_data) != 50000:
        raise ValueError("The comparison protocol expects the 50,000 Kaggle training images")
    train_ids, valid_ids, test_ids = split_indices(len(full_data), config.seed, config.quick)
    baseline_epochs, cnn_epochs, head_epochs = (
        (2, 2, 1) if config.quick else (config.baseline_epochs, config.cnn_epochs, config.head_epochs)
    )
    output = config.output or PROJECT_ROOT / "torch" / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"device={device}; split={len(train_ids)}/{len(valid_ids)}/{len(test_ids)}; quick={config.quick}")

    torch.manual_seed(config.seed)
    baseline = Cifar10CNN().to(device)
    train_loader, valid_loader = make_loaders(
        config.data_root, train_ids, valid_ids, plain, plain, 256, config.seed, shuffle=False,
    )
    baseline, base_loss, _, base_history = train_model(
        baseline, train_loader, valid_loader, torch.optim.SGD(baseline.parameters(), lr=0.1),
        baseline_epochs, patience=3, use_scheduler=False,
    )
    candidates = [
        {"lr": 0.001, "weight_decay": 0.0001, "batch_size": 128},
        {"lr": 0.0003, "weight_decay": 0.0001, "batch_size": 128},
        {"lr": 0.001, "weight_decay": 0.0005, "batch_size": 256},
    ]
    tuning_rows = []
    best_tuning_loss = float("inf")
    for params in candidates:
        torch.manual_seed(config.seed)
        model = Cifar10CNN().to(device)
        train_loader, valid_loader = make_loaders(
            config.data_root, train_ids, valid_ids, normalized, normalized, params["batch_size"], config.seed,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
        model, valid_loss, valid_accuracy, history = train_model(
            model, train_loader, valid_loader, optimizer, cnn_epochs,
        )
        tuning_rows.append({**params, "val_loss": valid_loss, "val_accuracy": valid_accuracy})
        if valid_loss < best_tuning_loss:
            best_tuning_loss, best_params = valid_loss, params.copy()
            tuned_cnn, tuned_history = model, history

    torch.manual_seed(config.seed)
    augmented_cnn = Cifar10CNN().to(device)
    train_loader, valid_loader = make_loaders(
        config.data_root, train_ids, valid_ids, augmented, normalized, best_params["batch_size"], config.seed,
    )
    optimizer = torch.optim.AdamW(
        augmented_cnn.parameters(), lr=best_params["lr"], weight_decay=best_params["weight_decay"],
    )
    augmented_cnn, augmented_loss, _, augmented_history = train_model(
        augmented_cnn, train_loader, valid_loader, optimizer, cnn_epochs,
    )
    models = {"baseline": baseline, "tuned_cnn": tuned_cnn, "augmented_cnn": augmented_cnn}
    validation_losses = {"baseline": base_loss, "tuned_cnn": best_tuning_loss, "augmented_cnn": augmented_loss}
    histories = {"baseline": base_history, "tuned_cnn": tuned_history, "augmented_cnn": augmented_history}
    preprocessors = {"baseline": plain, "tuned_cnn": normalized, "augmented_cnn": normalized}
    preprocessing_names = {
        "baseline": "ToTensor",
        "tuned_cnn": "ToTensor + Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))",
        "augmented_cnn": "ToTensor + Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))",
    }
    if not config.skip_transfer:
        weights = ResNet18_Weights.IMAGENET1K_V1
        transfer_preprocessor = weights.transforms()
        train_loader, valid_loader = make_loaders(
            config.data_root, train_ids, valid_ids,
            transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transfer_preprocessor]),
            transfer_preprocessor, config.resnet_batch, config.seed,
        )
        torch.manual_seed(config.seed)
        model = Cifar10Transfer(weights=weights).to(device)
        optimizer = torch.optim.AdamW(model.backbone.fc.parameters(), lr=0.001, weight_decay=0.0001)
        model, head_loss, _, head_history = train_model(
            model, train_loader, valid_loader, optimizer, head_epochs, stage="head",
        )
        models["resnet_head"] = model
        validation_losses["resnet_head"] = head_loss
        histories["resnet_head"] = head_history
        preprocessors["resnet_head"] = transfer_preprocessor
        preprocessing_names["resnet_head"] = "ResNet18_Weights.IMAGENET1K_V1.transforms()"

    # Fix the winner before accessing test labels. Save the decision in metadata.
    selected = min(validation_losses, key=validation_losses.get)
    print(f"Selected using validation loss: {selected}")
    rows = []
    for name, model in models.items():
        loader = DataLoader(
            Subset(CSVDataset(config.data_root, preprocessors[name]), test_ids),
            batch_size=config.resnet_batch, shuffle=False, num_workers=0,
        )
        test_loss, test_accuracy = evaluate(model.to(device), loader)
        model.cpu()
        rows.append({
            "model": name, "validation_loss": validation_losses[name], "test_loss": test_loss,
            "test_accuracy": test_accuracy, "correct": round(test_accuracy * len(test_ids)),
        })
        torch.save({
            "model_name": name, "model_class": type(model).__name__, "state_dict": model.state_dict(),
            "class_names": full_data.classes, "preprocessing": preprocessing_names[name],
            "validation_loss": validation_losses[name], "seed": config.seed, "quick_run": config.quick,
        }, output / f"{name}.pt")
    result = pd.DataFrame(rows)
    result["difference_pp"] = (result["test_accuracy"] - result.loc[0, "test_accuracy"]) * 100
    result["test_count"] = len(test_ids)
    result.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(output / "tuning.csv", index=False)
    config_record = asdict(config)
    config_record.update({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "selected_model": selected,
        "torch_version": torch.__version__, "device_used": str(device),
        "split_counts": [len(train_ids), len(valid_ids), len(test_ids)],
        "split_sha256": {
            name: hashlib.sha256(json.dumps(indices).encode()).hexdigest()
            for name, indices in [("train", train_ids), ("validation", valid_ids), ("test", test_ids)]
        },
    })
    (output / "config.json").write_text(json.dumps(config_record, default=str, indent=2) + "\n")
    (output / "history.json").write_text(json.dumps(histories, indent=2) + "\n")
    print(result.to_string(index=False))
    print(f"Saved to {output}")
    return result, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ExperimentConfig.data_root)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--baseline-epochs", type=int, default=100)
    parser.add_argument("--cnn-epochs", type=int, default=20)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--resnet-batch", type=int, default=64)
    parser.add_argument("--quick", action="store_true", help="Reduced-data smoke check, not a reported full result")
    parser.add_argument("--skip-transfer", action="store_true", help="Skip ImageNet weight download and transfer learning")
    run_experiments(ExperimentConfig(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
