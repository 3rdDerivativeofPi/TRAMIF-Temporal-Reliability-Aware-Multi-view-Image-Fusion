"""Train một MalSBSLCNet cho mỗi view, chọn checkpoint theo Macro-F1 trên validation."""

import csv
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

# Thêm gốc repo khi chạy riêng train.py bằng nút Run Python File.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.malsbslcnet import MalSBSLCNet
from src.training.dataset import load_config, make_loader, read_metadata


def balanced_weights(train_rows, classes, device):
    """Mỗi họ có cùng tổng trọng số trên tập train, dù số mẫu khác nhau."""
    counts = Counter(row["family"] for row in train_rows)
    total_samples = len(train_rows)
    num_classes = len(classes)
    weights = []
    for family in classes:
        weight = total_samples / (num_classes * counts[family])
        weights.append(weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    """Train một epoch và trả về loss trung bình trên toàn bộ tập train."""
    model.train()
    total_loss = 0.0
    total_weight = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        # CrossEntropyLoss nhận trực tiếp logits [B, 10], không cần softmax.
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            logits = model(images).logits
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Khi bật class_weight, mẫu số của loss là tổng trọng số nhãn trong batch.
        # Dùng lại mẫu số đó để tính đúng loss của cả epoch, kể cả batch cuối.
        batch_weight = len(labels)
        if criterion.weight is not None:
            batch_weight = criterion.weight[labels].sum().item()
        total_loss += loss.item() * batch_weight
        total_weight += batch_weight

    return total_loss / total_weight


@torch.inference_mode()
def validate(model, loader, criterion, device):
    """Tính loss, accuracy và Macro-F1 trên tập validation."""
    model.eval()
    total_loss = 0.0
    targets, predictions = [], []
    for images, labels in loader:
        logits = model(images.to(device)).logits
        loss = criterion(logits, labels.to(device))
        total_loss += loss.item() * len(labels)
        targets.extend(labels.tolist())
        predicted_labels = logits.argmax(dim=1)
        predictions.extend(predicted_labels.tolist())

    # Tính F1 sau khi gom đủ dự đoán vì trung bình F1 từng batch có thể khác.
    macro_f1 = f1_score(targets, predictions, labels=range(10), average="macro", zero_division=0)
    accuracy = float(np.mean(np.array(targets) == predictions))
    return total_loss / len(targets), accuracy, macro_f1


def train_view(view, config, splits, classes, device, class_weights):
    # Đặt lại seed để thứ tự chạy các view không ảnh hưởng đến khởi tạo model.
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_loader = make_loader(config, view, "train", splits["train"], classes, shuffle=True)
    val_loader = make_loader(config, view, "validation", splits["validation"], classes)
    model = MalSBSLCNet(num_classes=len(classes)).to(device)

    # Giữ cách tính loss validation như nhau khi so sánh các lần bật/tắt class_weight.
    train_criterion = nn.CrossEntropyLoss(weight=class_weights)
    validation_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"],
    )

    use_amp = device.type == "cuda" and config["mixed_precision"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output = config["output_dir"]
    checkpoint = output / "checkpoints" / f"{view}.pth"
    log_path = output / "logs" / f"{view}.csv"
    best_f1 = -1.0  # Lưu cả epoch đầu nếu Macro-F1 bằng 0.
    best_epoch = 0
    print(f"\n{view} | train {len(train_loader.dataset)} | validation {len(val_loader.dataset)}")
    with log_path.open("w", newline="", encoding="utf-8") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "lr", "seconds"])

        for epoch in range(1, config["epochs"] + 1):
            start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(model, train_loader, optimizer, train_criterion, device, scaler)
            val_loss, accuracy, macro_f1 = validate(model, val_loader, validation_criterion, device)
            if not np.isfinite([train_loss, val_loss]).all():
                raise ValueError(f"Non-finite loss in {view}, epoch {epoch}")

            seconds = round(perf_counter() - start, 2)
            log.writerow([epoch, train_loss, val_loss, accuracy, macro_f1, lr, seconds])
            file.flush()
            print(f"Epoch {epoch:03d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                  f"accuracy {accuracy:.4f} | macro-F1 {macro_f1:.4f} | {seconds}s")

            # Nếu hai epoch bằng điểm, giữ checkpoint của epoch sớm hơn.
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                best_epoch = epoch
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "view": view,
                    "class_names": classes,
                    "class_weights": class_weights.tolist() if class_weights is not None else None,
                    "epoch": epoch,
                    "val_macro_f1": best_f1,
                    "seed": seed,
                }, checkpoint)

            # Scheduler và early stopping cùng theo dõi Macro-F1 trên validation.
            scheduler.step(macro_f1)
            if epoch - best_epoch >= config["early_stopping_patience"]:
                break

    print(f"Best epoch {best_epoch}, macro-F1 {best_f1:.4f} -> {checkpoint}")


def main():
    """Dùng chung cách chia dữ liệu và trọng số lớp cho các view."""
    config = load_config()
    splits, classes = read_metadata(config["metadata"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name() if device.type == "cuda" else "CPU")
    output = config["output_dir"]
    for folder in ("checkpoints", "logs"):
        (output / folder).mkdir(parents=True, exist_ok=True)

    # Kiểm tra hết trước khi chạy để tránh train xong một view mới phát hiện trùng file.
    for view in config["views"]:
        checkpoint = output / "checkpoints" / f"{view}.pth"
        if checkpoint.exists():
            raise FileExistsError(f"{view} already trained. Choose a new output_dir in config.yaml.")

    class_weights = None
    if config["class_weight"]:
        class_weights = balanced_weights(splits["train"], classes, device)
        print("Class weights:", dict(zip(classes, class_weights.tolist())))

    for view in config["views"]:
        train_view(view, config, splits, classes, device, class_weights)


if __name__ == "__main__":
    main()
