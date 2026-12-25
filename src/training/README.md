# Train MalSBSLCNet trên ba view của BODMAS

Mỗi view có một model riêng. Cả ba đọc nhãn từ `data/manifests/top10_bodmas_metadata.csv` và dùng chung thứ tự 10 họ malware.

## Chạy trên Windows 10/11 x64

1. Giải nén bộ ảnh của nhóm vào `data/dataset_3_views/` hoặc `dataset_3_views/` ở gốc repo.
2. Trong `src/training/`, bấm đúp **[run_training.bat](run_training.bat)**. Chương trình train lần lượt Raw Byte, Entropy và SBSMI.
3. Khi train xong, bấm đúp **[run_inference.bat](run_inference.bat)** để xuất logits và embedding cho train và validation. Nếu đã có checkpoint của các view cần dùng, bạn có thể chạy ngay bước này.

Lần đầu cần Internet và vài GB trống cho PyTorch. Hai nút dùng chung [\_run.cmd](_run.cmd). File này tự chuẩn bị Python 3.12 và các gói trong [requirements.txt](requirements.txt) qua uv. Nếu máy chưa có uv trong PATH, script tải bản Windows x64 từ GitHub của Astral, kiểm tra SHA-256 rồi giải nén vào `%LOCALAPPDATA%\TRAMIF`. Không cần mở PowerShell hay tự tạo môi trường Python.

Dòng `Device` khi train cho biết model đang chạy trên thiết bị nào. Nếu không phát hiện driver NVIDIA phù hợp, script chọn bản PyTorch cho CPU. Train trên CPU sẽ chậm hơn.

## Đặt dữ liệu ở đâu?

Mặc định `dataset_root: auto` ưu tiên thư mục do notebook tạo trong `data/`, sau đó mới tìm ở gốc repo. Kiểm tra dòng `Dataset` lúc khởi động nếu máy có cả hai bản. Khi lưu ảnh ở ổ khác, đổi một dòng trong [config.yaml](config.yaml), ví dụ

```yaml
dataset_root: 'D:/Du lieu/BODMAS/dataset_3_views'
```

Thư mục này phải chứa trực tiếp `rawbyte/`, `entropy/` và `sbsmi/`. Mỗi view có các thư mục con `train/`, `validation/` và `test/`. Hai view đầu dùng file `.npy`, SBSMI dùng `.png`. Tên file là SHA của mẫu.

## Chọn view và chạy lại

- Muốn train riêng SBSMI, đặt `views: [sbsmi]`. Cả hai nút đều dùng danh sách này.
- Nếu đã train xong Raw Byte, đặt `views: [entropy, sbsmi]` để chạy hai view còn lại. Đổi lại thành `views: [rawbyte, entropy, sbsmi]` trước khi xuất dự đoán cho cả ba.
- Nếu một trong các checkpoint đã tồn tại, script dừng trước khi train để tránh ghi đè. Muốn train lại từ đầu, đổi `output_dir` sang thư mục mới như `outputs/run_02`. Giữ nguyên đường dẫn đó khi inference. Script chưa hỗ trợ tiếp tục từ epoch đang dở.
- Chỉ bật `include_test: true` sau khi chốt thí nghiệm. Lần chạy inference tiếp theo sẽ xuất cả ba tập và ghi đè các file `.npz` cùng tên. Cờ này không thay đổi dữ liệu training.

## Đọc kết quả

Các đường dẫn dưới đây tính từ `output_dir`, mặc định là `outputs/training` ở gốc repo. Ví dụ với Raw Byte

| File | Nội dung |
| --- | --- |
| `logs/rawbyte.csv` | Loss train, loss validation, accuracy và Macro-F1 validation, learning rate và thời gian mỗi epoch |
| `checkpoints/rawbyte.pth` | Trọng số của epoch có Macro-F1 cao nhất trên validation |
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
