# Train MalSBSLCNet trên ba view của BODMAS

Mỗi view có một model riêng. Cả ba đọc nhãn từ `data/manifests/top10_bodmas_metadata.csv` và dùng chung thứ tự 10 họ malware.

## Chạy trong VS Code

1. Mở thư mục gốc TRAMIF bằng **File → Open Folder**. Cài extension **Python** của Microsoft nếu chưa có.
2. Nhấn `Ctrl+Shift+P` → **Python: Select Interpreter** và chọn môi trường đã cài các gói trong [requirements.txt](requirements.txt). Trên Windows, nếu dùng môi trường của dự án, chọn `.venv\Scripts\python.exe`.
3. Giải nén bộ ảnh vào `data/dataset_3_views/` hoặc `dataset_3_views/` ở gốc repo. Kiểm tra [config.yaml](config.yaml) trước khi chạy.
4. Mở [train.py](train.py) và bấm **▶ Run Python File** ở góc trên bên phải. Script train lần lượt các view. Dòng `Device` cho biết máy đang dùng GPU hay CPU.
5. Sau khi train xong, mở [inference.py](inference.py) và bấm **▶ Run Python File** để xuất logits và embedding. Nếu đã có đủ checkpoint trong `output_dir`, có thể chạy thẳng bước này.

### Cài thư viện lần đầu trên máy mới

Nếu chưa có môi trường, dùng **Python: Create Environment** trong VS Code, chọn **Venv** và Python 3.12. Mở terminal mới ở gốc repo với môi trường vừa chọn. Ví dụ cài PyTorch cho GPU NVIDIA hỗ trợ CUDA 12.8 và các thư viện còn lại

```text
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r src/training/requirements.txt
```

Nếu chỉ dùng CPU, thay `cu128` bằng `cpu`. Nếu gặp `ModuleNotFoundError`, kiểm tra lại interpreter ở thanh trạng thái VS Code.

## Đặt dữ liệu ở đâu?

Mặc định `dataset_root: auto` ưu tiên thư mục do notebook tạo trong `data/`, sau đó mới tìm ở gốc repo. Kiểm tra dòng `Dataset` lúc khởi động nếu máy có cả hai bản. Khi lưu ảnh ở ổ khác, đổi một dòng trong [config.yaml](config.yaml), ví dụ

```yaml
dataset_root: 'D:/Du lieu/BODMAS/dataset_3_views'
```

Thư mục này phải chứa trực tiếp `rawbyte/`, `entropy/` và `sbsmi/`. Mỗi view có các thư mục con `train/`, `validation/` và `test/`. Hai view đầu dùng file `.npy`, SBSMI dùng `.png`. Tên file là SHA của mẫu.

## Chọn view và chạy lại

Mỗi view chạy đủ số epoch đặt trong `config.yaml` (mặc định là 35). Script chỉ lưu trọng số một lần sau epoch cuối. Các chỉ số validation giúp theo dõi quá trình train và không ảnh hưởng đến việc chọn trọng số.

AdamW bắt đầu với learning rate 0,001. Sau mỗi epoch, `CosineAnnealingLR` giảm learning rate theo đường cosine và đưa về 0 sau epoch cuối. Cột `lr` trong log ghi giá trị đã dùng cho epoch đó.

- Muốn train riêng SBSMI, đặt `views: [sbsmi]`. Cả hai file Python đều dùng danh sách này.
- Nếu đã train xong Raw Byte, đặt `views: [entropy, sbsmi]` để chạy hai view còn lại. Đổi lại thành `views: [rawbyte, entropy, sbsmi]` trước khi xuất dự đoán cho cả ba.
- Nếu một trong các checkpoint đã tồn tại, script dừng trước khi train để tránh ghi đè. Muốn train lại từ đầu, đổi `output_dir` sang thư mục mới như `outputs/run_02`. Giữ nguyên đường dẫn đó khi inference. Script chưa hỗ trợ tiếp tục từ epoch đang dở.
- Chỉ bật `include_test: true` sau khi chốt thí nghiệm. Lần chạy inference tiếp theo sẽ xuất cả ba tập và ghi đè các file `.npz` cùng tên. Cờ này không thay đổi dữ liệu training.

## Đọc kết quả

Các đường dẫn dưới đây tính từ `output_dir`, mặc định là `outputs/training` ở gốc repo. Ví dụ với Raw Byte

| File | Nội dung |
| --- | --- |
| `logs/rawbyte.csv` | Loss train, loss validation, accuracy và Macro-F1 validation, learning rate và thời gian mỗi epoch |
| `checkpoints/rawbyte.pth` | Trọng số sau epoch cuối, dùng cho inference |
| `predictions/validation/rawbyte.npz` | Logits, embedding, nhãn và thời gian của từng mẫu validation |

Để xem dự đoán đầu tiên, chạy đoạn sau từ gốc repo.

```python
import numpy as np

path = "outputs/training/predictions/validation/rawbyte.npz"
with np.load(path, allow_pickle=False) as data:
    names = data["class_names"]
    print(data["sha"][0], data["month"][0])
    print("Nhãn thật", names[data["labels"][0]])
    print("Dự đoán", names[data["logits"][0].argmax()])
    print(data["embeddings"][0].shape)  # (2048,)
```

Khi thử công thức Q và D, bạn có thể đọc lại các file này. Mỗi hàng có 10 logits trước softmax và 2.048 giá trị embedding trước dropout. Đối chiếu `sha` và `class_names` giữa các view trước khi ghép. Dùng `checkpoint_id` để xác định bộ trọng số đã sinh kết quả.

## Chạy bằng Python đã cài sẵn

Nếu đã có môi trường đủ thư viện, có thể chạy trực tiếp từ gốc repo.

```text
python -m src.training.train
python -m src.training.inference
```
