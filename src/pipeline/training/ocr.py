"""CRNN tabanli OCR egitimi."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pipeline.models import build_crnn
from pipeline.training.common import ensure_dependency, load_manifest, prepare_artifact_dir, write_metrics


def _lazy_imports() -> tuple[object, object, object, object, object]:
    ensure_dependency("torch")
    ensure_dependency("cv2")
    import cv2
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    return cv2, torch, nn, Dataset, DataLoader


def train_ocr(config_path: Path, manifest_paths: list[Path]) -> None:
    cv2, torch, nn, Dataset, DataLoader = _lazy_imports()

    class OCRDataset(Dataset):
        def __init__(self, records: list, image_width: int, image_height: int, charset: str) -> None:
            self.records = [record for record in records if record.plate_text]
            self.image_width = image_width
            self.image_height = image_height
            self.charset = charset

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, index: int) -> tuple:
            record = self.records[index]
            image = cv2.imread(record.file_path)
            if image is None:
                raise FileNotFoundError(record.file_path)
            if record.plate_bbox is not None:
                bbox = record.plate_bbox
                image = image[bbox.y_min:bbox.y_max, bbox.x_min:bbox.x_max]
            image = cv2.resize(image, (self.image_width, self.image_height))
            tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            label = [self.charset.index(char) + 1 for char in record.plate_text if char in self.charset]
            return tensor, torch.tensor(label, dtype=torch.long), record.plate_text

    class OCRCollator:
        def __call__(self, batch: Iterable[tuple]) -> tuple:
            images, labels, texts = zip(*batch, strict=True)
            return torch.stack(list(images)), list(labels), list(texts)

    config, output_dir = prepare_artifact_dir(config_path)
    records = [record for record in load_manifest(manifest_paths, "plate_ocr") if not record.restricted]
    charset = str(config["charset"])

    dataset = OCRDataset(records, int(config["model"]["image_width"]), int(config["model"]["image_height"]), charset)
    dataloader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=True, collate_fn=OCRCollator())
    device = torch.device("cuda" if str(config["training"]["device"]) == "cuda" and torch.cuda.is_available() else "cpu")
    model = build_crnn(num_classes=len(charset) + 1, hidden_size=int(config["model"]["hidden_size"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    last_loss = 0.0
    for _ in range(int(config["training"]["epochs"])):
        model.train()
        for images, labels, _texts in dataloader:
            images = images.to(device)
            logits = model(images).log_softmax(2)
            input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long)
            targets = torch.cat(labels).to(device)
            target_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
            loss = criterion(logits.permute(1, 0, 2), targets, input_lengths, target_lengths)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())

    checkpoint = {
        "state_dict": model.state_dict(),
        "charset": charset,
        "config": config,
    }
    torch.save(checkpoint, output_dir / "best.pth")
    write_metrics(output_dir, {"task": "plate_ocr", "last_loss": last_loss, "samples": len(dataset)})
