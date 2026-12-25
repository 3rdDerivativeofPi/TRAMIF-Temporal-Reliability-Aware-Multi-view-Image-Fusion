"""Ghép ảnh của từng view với nhãn trong CSV theo SHA của mẫu malware."""

import csv
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("rawbyte", "entropy", "sbsmi")


def load_config():
    """Đọc config.yaml và kiểm tra các view được chọn."""
    path = Path(__file__).with_name("config.yaml")
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config["views"]:
        raise ValueError("Cần chọn ít nhất một view.")
    for view in config["views"]:
        if view not in VIEWS:
            raise ValueError(f"View không hợp lệ: {view}. Chọn trong {VIEWS}")

    # Notebook của nhóm lưu ảnh trong data/, bản giải nén có thể nằm ở gốc repo.
    if config["dataset_root"] == "auto":
        for folder in ("data/dataset_3_views", "dataset_3_views"):
            if all((ROOT / folder / view).is_dir() for view in config["views"]):
                config["dataset_root"] = folder
                break
        else:
            raise FileNotFoundError("Set dataset_root in src/training/config.yaml to the extracted dataset_3_views folder.")

    for key in ("dataset_root", "metadata", "output_dir"):
        config[key] = ROOT / config[key]

    print("Dataset:", config["dataset_root"])
    return config


def read_metadata(path, include_test=False):
    """Chia các dòng theo cột set, giữ nguyên thứ tự trong từng tập."""
    splits = {"train": [], "validation": []}
    if include_test:
        splits["test"] = []

    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            split = row["set"]
            if split in splits:
                splits[split].append(row)

    # Chỉ những họ có trong tập train mới được gán nhãn.
    families = set()
    for row in splits["train"]:
        families.add(row["family"])

    # Cùng một chỉ số phải trỏ đến cùng một họ trong nhãn, trọng số và logits.
    classes = sorted(families)
    if len(classes) != 10 or "" in classes:
        raise ValueError("Tập train phải có đúng 10 họ malware có tên.")

    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Tập {split} không có mẫu.")
        for row in rows:
            if row["family"] not in classes:
                raise ValueError(f"Họ chưa có trong train: {row['family']} (tập {split})")
    return splits, classes


class MalwareDataset(Dataset):
    """Đọc từng ảnh khi cần để không phải giữ cả bộ dữ liệu trong RAM."""

    def __init__(self, root, view, split, rows, classes):
        self.folder = root / view / split
        self.is_sbsmi = view == "sbsmi"
        self.rows = rows

        self.class_to_id = {}
        for index, family in enumerate(classes):
            self.class_to_id[family] = index

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        extension = ".png" if self.is_sbsmi else ".npy"
        path = self.folder / (row["sha"] + extension)

        if self.is_sbsmi:
            # Chỉ SBSMI lưu dưới dạng PNG 8 bit. Hai view còn lại đã ở [0, 1].
            with Image.open(path) as image:
                pixels = np.array(image, dtype=np.float32) / 255.0
        else:
            pixels = np.load(path, allow_pickle=False).astype(np.float32)

        if pixels.shape != (64, 64):
            raise ValueError(f"Ảnh có kích thước {pixels.shape}, cần (64, 64): {path}")
        if not (pixels.min() >= 0 and pixels.max() <= 1):
            raise ValueError(f"Giá trị pixel phải nằm trong [0, 1]: {path}")

        image = torch.from_numpy(pixels)
        image = image.unsqueeze(0)  # Một kênh ảnh xám: [64, 64] -> [1, 64, 64]
        label = self.class_to_id[row["family"]]
        return image, label


def make_loader(config, view, split, rows, classes, shuffle=False):
    """Gom các mẫu thành batch. Chỉ bật shuffle khi huấn luyện."""
    dataset = MalwareDataset(config["dataset_root"], view, split, rows, classes)
    return DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=config["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )
