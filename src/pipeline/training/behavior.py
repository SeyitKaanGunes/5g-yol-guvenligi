"""TSM tabanli davranis siniflandirici egitimi."""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.models import build_tsm_model
from pipeline.training.common import ensure_dependency, load_manifest, prepare_artifact_dir, write_metrics


def train_behavior(config_path: Path, manifest_paths: list[Path], include_restricted: bool = False) -> None:
    ensure_dependency("torch")
    ensure_dependency("torchvision")
    ensure_dependency("cv2")

    import cv2
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    class BehaviorClipDataset(Dataset):
        def __init__(self, records: list, image_size: int, classes: list[str], clip_length: int) -> None:
            allowed = set(classes)
            self.records = [record for record in records if record.behavior_label in allowed]
            self.image_size = image_size
            self.label_to_index = {label: idx for idx, label in enumerate(classes)}
            self.clip_length = clip_length

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> tuple:
            record = self.records[index]
            clip_manifest = json.loads(Path(record.file_path).read_text(encoding="utf-8"))
            frame_paths = list(clip_manifest["frames"])
            if not frame_paths:
                raise ValueError(record.file_path)
            if len(frame_paths) < self.clip_length:
                frame_paths.extend([frame_paths[-1]] * (self.clip_length - len(frame_paths)))
            frame_paths = frame_paths[: self.clip_length]
            frames = []
            for frame_path in frame_paths:
                image = cv2.imread(frame_path)
                if image is None:
                    raise FileNotFoundError(frame_path)
                image = cv2.resize(image, (self.image_size, self.image_size))
                tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
                frames.append(tensor)
            clip_tensor = torch.stack(frames, dim=0)
            label = self.label_to_index[str(record.behavior_label)]
            return clip_tensor, torch.tensor(label, dtype=torch.long)

    config, output_dir = prepare_artifact_dir(config_path)
    classes = list(config["classes"])
    records = load_manifest(manifest_paths, "behavior")
    if not include_restricted:
        records = [record for record in records if not record.restricted]
    train_records = [record for record in records if record.split == "train"]
    if not train_records:
        train_records = records
    clip_length = int(config["model"]["clip_length"])
    dataset = BehaviorClipDataset(train_records, int(config["model"]["image_size"]), classes, clip_length)
    dataloader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=True)

    device = torch.device("cuda" if str(config["training"]["device"]) == "cuda" and torch.cuda.is_available() else "cpu")
    model = build_tsm_model(
        len(classes),
        num_segments=clip_length,
        pretrained=bool(config["model"].get("pretrained", True)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))
    class_counts = {label: 1 for label in classes}
    for record in dataset.records:
        class_counts[str(record.behavior_label)] += 1
    class_weights = torch.tensor(
        [len(dataset.records) / class_counts[label] for label in classes],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    last_loss = 0.0
    for _ in range(int(config["training"]["epochs"])):
        model.train()
        for clips, labels in dataloader:
            clips = clips.to(device)
            labels = labels.to(device)
            logits = model(clips)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())

    checkpoint = {
        "state_dict": model.state_dict(),
        "label_to_index": {label: idx for idx, label in enumerate(classes)},
        "config": config,
        "model_type": "tsm",
    }
    torch.save(checkpoint, output_dir / "best.pth")
    write_metrics(output_dir, {"task": "behavior", "last_loss": last_loss, "samples": len(dataset), "model_type": "tsm"})
