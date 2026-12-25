# Train MalSBSLCNet trên ba view của BODMAS

Nhóm train ba model MalSBSLCNet độc lập, mỗi model học từ một loại ảnh của cùng bộ mẫu BODMAS. Cả ba dùng chung thứ tự 10 họ malware để sau này có thể ghép dự đoán theo từng lớp.

Nếu đã có trọng số `.pth` cho các view cần dùng, bạn có thể chạy thẳng [inference](run_inference.bat). Khi thử cách tính Quality (Q) và Drift (D) từ logits hoặc embedding, chỉ cần đọc lại các file `.npz` đã xuất.

## Chạy trên Windows

Nếu vừa clone repo, [cài môi trường Python](#cài-môi-trường-trên-máy-mới) trước. Repo đã có model và file nhãn. Bạn cần lấy thêm bộ ảnh `dataset_3_views` đã giải nén của nhóm. Không cần tải BODMAS gốc.

Trong [config.yaml](config.yaml), đặt `dataset_root` trỏ đến thư mục **chứa cả ba thư mục con** `rawbyte`, `entropy` và `sbsmi`. Chọn một trong các cách sau tùy nơi bạn lưu ảnh.

| Vị trí | Dòng cần đặt trong `config.yaml` |
| --- | --- |
| Ngang hàng với `training/` ở gốc repo | `dataset_root: dataset_3_views` |
| Trong thư mục `data/` của repo | `dataset_root: data/dataset_3_views` |
| Ở ổ khác, kể cả đường dẫn có khoảng trắng | `dataset_root: 'D:/Du lieu/BODMAS/dataset_3_views'` |

Các đường dẫn tương đối tính từ gốc repo. Ví dụ, với cấu hình mặc định, hai ảnh của cùng một mẫu train sẽ có đường dẫn như sau.

```text
dataset_3_views/rawbyte/train/<sha>.npy
dataset_3_views/sbsmi/train/<sha>.png
```

1. Bấm đúp [run_training.bat](run_training.bat). Script train lần lượt từng view trong `views`. Sau mỗi epoch, nếu `val_macro_f1` cao hơn điểm tốt nhất trước đó, script cập nhật checkpoint của view đang train.
2. Khi train xong, giữ nguyên `output_dir` và bấm đúp **`run_inference.bat`**. Mỗi model đọc lại checkpoint tốt nhất và xuất kết quả cho train và validation.
3. Khi nhóm đã chốt thí nghiệm, đặt `include_test: true` rồi chạy lại inference. Lần này script xuất cả ba tập và ghi đè các file `.npz` cùng tên. Cờ này chỉ có tác dụng khi inference.

Nếu dùng PowerShell với `.venv`, chạy từng lệnh từ thư mục gốc của repo.

```powershell
.\.venv\Scripts\python.exe -B -m training.train
.\.venv\Scripts\python.exe -B -m training.inference
```

### Nếu đã có checkpoint

Trước khi train, script kiểm tra tất cả các view đã chọn. Chỉ cần một file `.pth` trùng tên là cả lần chạy sẽ dừng.

Ví dụ, nếu đã train xong Raw Byte, đặt `views: [entropy, sbsmi]` để chạy hai view còn lại. Trước khi xuất dự đoán cho cả ba, nhớ đổi lại thành `views: [rawbyte, entropy, sbsmi]`.

Nếu lần trước bị ngắt giữa chừng, file `.pth` chỉ lưu model tốt nhất tính đến lúc đó. Script chưa hỗ trợ tiếp tục từ epoch đang dở. Để train lại mà vẫn giữ kết quả cũ, đổi `output_dir` sang thư mục mới, chẳng hạn `training/run_02`.

## Kết quả lưu ở đâu?

Bảng dưới đây dùng Raw Byte làm ví dụ. Các đường dẫn tính từ `output_dir` (mặc định là `training/outputs`).

| File | Khi nào cần mở? |
| --- | --- |
| `logs/rawbyte.csv` | Xem loss, accuracy, Macro-F1, learning rate và thời gian từng epoch. |
| `checkpoints/rawbyte.pth` | Nạp lại trọng số của epoch có Macro-F1 cao nhất trên validation. |
| `predictions/validation/rawbyte.npz` | Lấy logits, embedding, nhãn và thời gian của từng mẫu để phân tích. |

Để xem model đoán đúng hay sai ở mẫu validation đầu tiên, chạy đoạn sau từ thư mục gốc của repo.

```python
import numpy as np

path = "training/outputs/predictions/validation/rawbyte.npz"
with np.load(path, allow_pickle=False) as data:
    names = data["class_names"]
    print(data["sha"][0], data["month"][0])
    print("Nhãn thật", names[data["labels"][0]])
    print("Dự đoán", names[data["logits"][0].argmax()])
    print(data["embeddings"][0].shape)  # (2048,)
```

Mỗi hàng có 10 logits trước softmax và 2.048 giá trị embedding trước dropout. Khi ghép ba view, kiểm tra `sha` để khớp từng mẫu và `class_names` để khớp từng cột logits. Trường `checkpoint_id` cho biết file trọng số nào đã sinh ra kết quả.

## Khi so sánh các view

- [dataset.py](dataset.py) lấy cách chia tập từ cột `set` trong CSV. Raw Byte và Entropy đã ở khoảng [0, 1]. Chỉ ảnh SBSMI cần chia 255.
- [train.py](train.py) mặc định bật `class_weight`. Họ nào có ít mẫu train hơn thì có trọng số lớn hơn. Cả ba view dùng chung bộ trọng số này. Khi tính loss trên validation, mỗi mẫu có trọng số như nhau.
- [inference.py](inference.py) giữ nguyên thứ tự CSV trong từng tập, kể cả khi xuất kết quả cho train. Chỉ dùng nhãn test để đánh giá sau khi đã chốt cách tính trọng số fusion.

## Cài môi trường trên máy mới

Mở PowerShell ở gốc repo. Nếu đã có [uv](https://docs.astral.sh/uv/getting-started/installation/), dùng hai lệnh sau để tạo môi trường Python 3.12 và cài các phiên bản trong [requirements.txt](requirements.txt). Ví dụ này dùng GPU NVIDIA với driver hỗ trợ CUDA 12.8.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend cu128 -r training\requirements.txt
```

Nếu chỉ dùng CPU, thay `cu128` bằng `cpu`. Nếu đã có Python 3.12 và muốn dùng pip, cài PyTorch trước để chọn đúng bản CUDA hoặc CPU.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r training\requirements.txt
```

**Dùng môi trường có sẵn.** Hai file `.bat` ưu tiên `.venv` ở gốc repo. Nếu không tìm thấy Python ở đó, chúng lần lượt tìm môi trường ảo đang kích hoạt, Conda đang kích hoạt và thư mục `venv` ở gốc repo. Để dùng môi trường đã kích hoạt trong terminal, chạy `.\training\run_training.bat` hoặc `.\training\run_inference.bat` ngay trong terminal đó. Bấm đúp từ Explorer sẽ không nhận môi trường bạn vừa kích hoạt trong PowerShell.

Nếu gặp `Missing modules`, xem dòng `Python` ở đầu cửa sổ để biết script đang dùng môi trường nào. Cài các gói vào đúng môi trường đó. Nếu dùng Conda, sau khi kích hoạt bạn có thể dùng `python -m pip` thay cho `.\.venv\Scripts\python.exe -m pip` trong hai lệnh cài gói trên.
