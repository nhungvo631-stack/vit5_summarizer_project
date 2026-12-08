# Tóm tắt văn bản tiếng Việt với ViT5

Công cụ hỗ trợ tóm tắt văn bản tiếng Việt bằng mô hình `VietAI/vit5-base` đã được tinh chỉnh. Giao diện Gradio cho phép nhập văn bản và xem bản tóm tắt do mô hình sinh. [Mô hình ViT5 trên Hugging Face](https://huggingface.co/VietAI/vit5-base)

## Cài đặt

Chạy các lệnh sau từ thư mục gốc của dự án. Ví dụ này dùng Python 3.11 và PowerShell trên Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install jupyterlab torch "transformers==4.45.2" sentencepiece gradio pandas datasets accelerate evaluate rouge-score absl-py tqdm
.\.venv\Scripts\python -m jupyterlab
```

Notebook huấn luyện dùng tham số `evaluation_strategy`, được hỗ trợ trong phiên bản Transformers 4.45.2. [Tài liệu Transformers Trainer](https://huggingface.co/docs/transformers/v4.45.2/en/main_classes/trainer)

## Chạy ứng dụng Gradio

1. Mở [app_vit5_vi_summarizer.ipynb](app_vit5_vi_summarizer.ipynb) trong JupyterLab.
2. Ô nạp mô hình mặc định đọc `./vit5_finetuned`. Nếu thư mục này chưa có tệp trọng số và bạn đã có checkpoint đi kèm dự án, đặt `model_dir = "./vit5_finetuned/checkpoint-125"`. Nếu `model.safetensors` tại checkpoint chỉ là tệp con trỏ Git LFS, chạy `git lfs pull` trước. Nếu chưa có trọng số, thực hiện phần huấn luyện bên dưới.
3. Chạy các ô theo thứ tự, rồi mở địa chỉ Gradio hiển thị sau lệnh `demo.launch()`. Dán văn bản tiếng Việt vào ô nhập và gửi để nhận bản tóm tắt.

Ứng dụng đọc tối đa 512 token đầu vào và sinh tối đa 128 token bằng beam search với 4 beam. Văn bản vượt giới hạn đầu vào sẽ bị cắt bớt.

## Dữ liệu và huấn luyện

| Tệp | Vai trò | Số mẫu |
| --- | --- | ---: |
| `train.csv` | Huấn luyện | 45.000 |
| `valid.csv` | Kiểm định và đánh giá | 5.000 |
| `test.csv` | Kiểm thử riêng | 5.000 |

1. Dùng các tệp CSV có sẵn hoặc chạy [get_data.ipynb](get_data.ipynb) để tải lại dữ liệu. Notebook dành 10% tập huấn luyện cho kiểm định với `random_state=42` và ghi đè ba tệp CSV khi xuất dữ liệu.
2. Mở [train_vit5_vi_summarizer.ipynb](train_vit5_vi_summarizer.ipynb) và chạy đến ô lưu mô hình. Nếu đã cài thư viện theo hướng dẫn trên, có thể bỏ qua các ô `!pip install`. Notebook đọc các cột `input_ids`, `attention_mask` và `labels` từ CSV, rồi dùng 500 mẫu huấn luyện và 50 mẫu kiểm định theo mặc định.
3. Mô hình và tokenizer được lưu tại `./vit5_finetuned`. Cấu hình hiện tại huấn luyện 10 epoch, đánh giá sau mỗi epoch và chọn mô hình theo `eval_loss`.

## Đánh giá ROUGE-2

Ô đánh giá cuối notebook huấn luyện sinh bản tóm tắt từ cột `Content` trong `valid.csv` và so sánh với cột `Summary`. Trước khi chạy ô này, dùng cùng một số mẫu cho cả `texts` và `reference_summaries`, chẳng hạn đổi cả hai lát cắt thành `[:100]` và truyền `references=reference_summaries` vào `rouge.compute`. Mỗi bản tóm tắt sinh ra cần có đúng một bản tham chiếu tương ứng.
