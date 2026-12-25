"""Xuất logits và embedding để thử các cách fusion mà không cần chạy lại CNN."""

import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

# Thêm gốc repo khi chạy riêng inference.py bằng nút Run Python File.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.malsbslcnet import MalSBSLCNet
from src.training.dataset import load_config, make_loader, read_metadata


@torch.inference_mode()
def export_split(model, loader, device, path, checkpoint, checkpoint_id):
    """Lưu kết quả của một view trên một tập dữ liệu vào file .npz."""
    model.eval()
    rows = loader.dataset.rows
    classes = checkpoint["class_names"]

    # Mỗi hàng ứng với một SHA. Embedding lấy ngay trước lớp Dropout.
    num_samples = len(rows)
    num_classes = len(classes)
    embedding_dim = model.embedding_dim
    logits = np.empty((num_samples, num_classes), dtype=np.float32)
    embeddings = np.empty((num_samples, embedding_dim), dtype=np.float32)
    labels = np.empty(num_samples, dtype=np.int64)

    start = 0
    for images, targets in loader:
        images = images.to(device)
        output = model(images)

        # Batch cuối có thể ngắn hơn các batch trước.
        end = start + len(images)
        logits[start:end] = output.logits.cpu().numpy()
        embeddings[start:end] = output.embedding.cpu().numpy()
        labels[start:end] = targets.numpy()
        start = end

    if start != num_samples:
        raise ValueError(f"Expected {num_samples} predictions, got {start} for {path}")
    if not np.isfinite(logits).all() or not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite predictions for {path}")

    # Khi ghép các view, đối chiếu SHA của mẫu và thứ tự lớp trong class_names.
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        sha=[row["sha"] for row in rows],
        timestamp=[row["timestamp"] for row in rows],
        month=[row["timestamp"][:7] for row in rows],
        labels=labels,
        logits=logits,
        embeddings=embeddings,
        class_names=classes,
        view=checkpoint["view"],
        split=path.parent.name,
        checkpoint_id=checkpoint_id,
        epoch=checkpoint["epoch"],
        seed=checkpoint["seed"],
    )
    print(f"{path} | logits {logits.shape} | embeddings {embeddings.shape}")


def main():
    """Nạp checkpoint một lần cho mỗi view rồi lần lượt chạy các tập dữ liệu."""
    config = load_config()
    splits, classes = read_metadata(config["metadata"], include_test=config["include_test"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = config["output_dir"]

    for view in config["views"]:
        checkpoint_path = output_dir / "checkpoints" / f"{view}.pth"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["view"] != view or checkpoint["class_names"] != classes:
            raise ValueError(f"View or class mapping mismatch in {checkpoint_path}")

        model = MalSBSLCNet(num_classes=len(classes))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        # Hai lần train có thể tạo file cùng tên nhưng khác trọng số.
        checkpoint_id = sha256(checkpoint_path.read_bytes()).hexdigest()

        # Kể cả với tập train, phải giữ thứ tự CSV vì SHA được lấy từ loader.dataset.rows.
        for split, rows in splits.items():
            loader = make_loader(config, view, split, rows, classes, shuffle=False)
            destination = output_dir / "predictions" / split / f"{view}.npz"
            export_split(model, loader, device, destination, checkpoint, checkpoint_id)


if __name__ == "__main__":
    main()
