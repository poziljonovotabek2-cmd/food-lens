"""Fine-tune a Food-101 checkpoint using approved corrections, then compare it.

The official Food-101 test split is used only for the final baseline/candidate
comparison. Do not run this comparison if that split was used during training
or model selection in an earlier experiment.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class FoodFiles(Dataset):
    def __init__(self, records: list[tuple[Path, int]], transform: transforms.Compose):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.records[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            return self.transform(image), label


def difference_hash(path: Path) -> int:
    """Small perceptual hash used to exclude obvious test-image duplicates."""
    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((9, 8)).getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return value


def read_split(images_dir: Path, split_file: Path, class_to_index: dict[str, int]) -> list[tuple[Path, int]]:
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing official split file: {split_file}")
    records = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        relative = line.strip()
        if not relative:
            continue
        parts = Path(relative).parts
        if len(parts) < 2 or parts[0] not in class_to_index:
            raise ValueError(f"Unexpected Food-101 split entry: {relative}")
        image_path = images_dir / relative
        if not image_path.suffix:
            image_path = image_path.with_suffix(".jpg")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image listed in {split_file} is missing: {image_path}")
        records.append((image_path, class_to_index[parts[0]]))
    if not records:
        raise ValueError(f"No images listed in {split_file}")
    return records


def stratified_train_validation(
    records: list[tuple[Path, int]], validation_fraction: float, seed: int
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    grouped: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for record in records:
        grouped[record[1]].append(record)
    rng = random.Random(seed)
    train, validation = [], []
    for label in sorted(grouped):
        examples = grouped[label][:]
        rng.shuffle(examples)
        count = max(1, round(len(examples) * validation_fraction))
        validation.extend(examples[:count])
        train.extend(examples[count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def load_approved_feedback(folder: Path, class_to_index: dict[str, int]) -> tuple[list[tuple[Path, int]], int]:
    if not folder.is_dir():
        return [], 0
    records, skipped = [], 0
    for class_dir in sorted(path for path in folder.iterdir() if path.is_dir()):
        if class_dir.name not in class_to_index:
            skipped += sum(1 for path in class_dir.rglob("*") if path.is_file())
            continue
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                records.append((path, class_to_index[class_dir.name]))
    return records, skipped


def make_model(class_count: int, checkpoint: Path, device: torch.device) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, class_count)
    try:
        state: Any = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    return model.to(device)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, class_names: list[str], device: torch.device) -> dict[str, Any]:
    model.eval()
    correct_by_class = [0] * len(class_names)
    count_by_class = [0] * len(class_names)
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predictions = model(images).argmax(dim=1)
        matches = predictions.eq(labels)
        correct += int(matches.sum().item())
        total += labels.numel()
        for label, match in zip(labels.cpu().tolist(), matches.cpu().tolist()):
            count_by_class[label] += 1
            correct_by_class[label] += int(match)
    per_class = {
        name: (correct_by_class[index] / count_by_class[index] if count_by_class[index] else None)
        for index, name in enumerate(class_names)
    }
    observed = [value for value in per_class.values() if value is not None]
    return {
        "top1_accuracy": correct / total if total else 0.0,
        "macro_accuracy": sum(observed) / len(observed) if observed else 0.0,
        "per_class_accuracy": per_class,
        "examples": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--food101-root", type=Path, required=True,
                        help="Food-101 root containing images/ and meta/train.txt, meta/test.txt")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="current Food101_model.pt state_dict")
    parser.add_argument("--classes", type=Path, default=Path("food101_classes.json"))
    parser.add_argument("--feedback", type=Path, default=Path("training_data/feedback-approved"))
    parser.add_argument("--output", type=Path, default=Path("training_data/candidate_model.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.validation_fraction < 0.5:
        parser.error("epochs and batch-size must be positive; validation-fraction must be between 0 and 0.5")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = json.loads(args.classes.read_text(encoding="utf-8"))
    if len(class_names) != 101 or len(set(class_names)) != 101:
        raise ValueError("The current workflow expects exactly 101 unique Food-101 class names.")
    class_to_index = {name: index for index, name in enumerate(class_names)}

    original_train = read_split(args.food101_root / "images", args.food101_root / "meta/train.txt", class_to_index)
    test_records = read_split(args.food101_root / "images", args.food101_root / "meta/test.txt", class_to_index)
    original_train, validation_records = stratified_train_validation(
        original_train, args.validation_fraction, args.seed
    )
    export_metadata_path = args.feedback / "export_metadata.json"
    if not export_metadata_path.is_file():
        raise ValueError("Feedback folder is missing export_metadata.json; re-export approved rows first.")
    export_metadata = json.loads(export_metadata_path.read_text(encoding="utf-8"))
    if export_metadata.get("review_status") != "approved":
        raise ValueError("Feedback folder is not marked approved; pending corrections cannot be trained.")
    feedback_records, skipped = load_approved_feedback(args.feedback, class_to_index)
    if not feedback_records:
        raise ValueError("No approved feedback images found. Export approved rows before fine-tuning.")
    test_hashes = {difference_hash(path) for path, _ in test_records}
    feedback_before_dedup = len(feedback_records)
    feedback_records = [
        record for record in feedback_records
        if all((difference_hash(record[0]) ^ known).bit_count() > 3 for known in test_hashes)
    ]
    test_duplicates_removed = feedback_before_dedup - len(feedback_records)
    if not feedback_records:
        raise ValueError("All approved feedback images matched images in the held-out test split.")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    workers = 2 if device.type == "cuda" else 0
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        FoodFiles(original_train + feedback_records, train_transform),
        batch_size=args.batch_size, shuffle=True, num_workers=workers, pin_memory=pin_memory,
    )
    validation_loader = DataLoader(
        FoodFiles(validation_records, eval_transform),
        batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        FoodFiles(test_records, eval_transform),
        batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=pin_memory,
    )

    model = make_model(len(class_names), args.checkpoint, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_macro = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    patience, stale_epochs = 2, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = sample_total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * labels.size(0)
            sample_total += labels.size(0)
        metrics = evaluate(model, validation_loader, class_names, device)
        print(json.dumps({
            "epoch": epoch,
            "train_loss": loss_total / max(sample_total, 1),
            "validation_top1": metrics["top1_accuracy"],
            "validation_macro": metrics["macro_accuracy"],
        }))
        if metrics["macro_accuracy"] > best_macro:
            best_macro = metrics["macro_accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print("Stopping early: validation macro accuracy did not improve.")
                break

    if best_state is None:
        raise RuntimeError("No candidate checkpoint was produced.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.output)
    model.load_state_dict(best_state)
    baseline = make_model(len(class_names), args.checkpoint, device)
    baseline_test = evaluate(baseline, test_loader, class_names, device)
    candidate_test = evaluate(model, test_loader, class_names, device)
    report = {
        "candidate_checkpoint": str(args.output),
        "feedback_examples_added": len(feedback_records),
        "feedback_test_duplicates_removed": test_duplicates_removed,
        "feedback_labels_skipped_outside_food101": skipped,
        "baseline_test": baseline_test,
        "candidate_test": candidate_test,
        "deploy_candidate_automatically": False,
    }
    report_path = args.output.with_suffix(".metrics.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Review the per-class metrics before replacing the production checkpoint: {report_path}")


if __name__ == "__main__":
    main()
