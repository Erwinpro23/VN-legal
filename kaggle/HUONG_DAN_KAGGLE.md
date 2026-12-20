# Chạy bộ đánh giá 100 câu trên Kaggle

Bộ câu hỏi `eval_questions.csv` hiện có **100 dòng = 90 câu có đáp án + 10 câu ngoài dữ liệu**.
Notebook [`kaggle_eval.ipynb`](kaggle_eval.ipynb) chạy toàn bộ trên GPU Kaggle, không cần cài gì trên máy.

## Chuẩn bị (làm 1 lần)

1. Có tài khoản Kaggle và đã **xác minh số điện thoại** (không xác minh thì không bật được GPU và Internet).
2. Có `GEMINI_API_KEY` (hoặc `GROQ_API_KEY`) - chỉ bước 6 của notebook cần key; bước 4-5 không cần.

## Bước 1: Đóng gói dữ liệu trên máy

Chạy ở thư mục gốc project:

```powershell
powershell -ExecutionPolicy Bypass -File kaggle\make_dataset.ps1
```

Script tạo thư mục `kaggle/vn-legal-data/` (~2,3 MB) gồm code `.py`, `output/*.jsonl` (dữ liệu luật), `eval_questions.csv` (100 câu) và `eval_cache.jsonl` (kết quả LLM của các câu đã chấm, giúp **khỏi gọi lại API**).
File `.env` **không** được copy, key sẽ đưa vào Kaggle Secrets ở bước 3.

## Bước 2: Upload thành Kaggle Dataset

1. Vào <https://www.kaggle.com/datasets> -> **New Dataset**.
2. Kéo thả **toàn bộ nội dung** thư mục `kaggle/vn-legal-data/` (cả thư mục con `output/`) vào khung upload.
3. Đặt tên **`vn-legal-data`**, để chế độ **Private**, bấm **Create**.

**Đã có dataset `vn-legal-data` từ lần trước?** Chạy lại Bước 1, vào dataset -> **New Version**, upload đè toàn bộ; trong notebook bấm cập nhật input lên version mới.

## Bước 3: Tạo notebook

1. Kaggle -> **Create** -> **New Notebook** -> menu **File** -> **Import Notebook** -> chọn `kaggle/kaggle_eval.ipynb`.
2. Thanh bên phải **Notebook** -> **Session options**:
   - **Accelerator**: `GPU T4 x2` (hoặc `GPU P100`).
   - **Internet**: `On` (để tải model từ Hugging Face và gọi Gemini).
3. **Add Input** -> tab *Your Datasets* -> thêm `vn-legal-data`.
4. Menu **Add-ons** -> **Secrets** -> **Add Secret**: Label `GEMINI_API_KEY`, Value là key của bạn, bật dấu tick *attach to this notebook*.
   (Dùng Groq thì thêm `GROQ_API_KEY`; có `HF_TOKEN` cũng được, không bắt buộc.)

## Bước 4: Chạy

- Chạy thử từng ô từ trên xuống (Shift+Enter), hoặc **Run All**.
- Muốn chạy nền không cần giữ tab: **Save Version** -> **Save & Run All (Commit)**. Kết quả nằm ở tab *Output* của version đó.

| Ô | Việc | Ghi chú |
| :-- | :-- | :-- |
| Mục 4 | Recall@1/5, MRR@10 cho 4 cấu hình | Không cần key. Lần đầu tải ~7 GB model nên chậm |
| Mục 5 | `bench.py`: so sánh 3 model embedding | Không cần key |
| Mục 6 | `eval_full.py`: Faithfulness, Citation, Từ chối đúng | Cần key. **Chạy lại được**, tự tiếp tục từ cache |
| Mục 7 | Gom kết quả, tạo `vn_legal_results.zip` | |

### Lưu ý quota Gemini (bản free)

Cache hiện đã đủ 100/100 câu nên chạy lại **không tốn lệnh gọi nào**. Chỉ tốn khi thêm câu hỏi hoặc xóa cache: mỗi câu mới = 4 cấu hình × 2 lệnh gọi (sinh + chấm) = 8 lệnh gọi. Nếu vượt quota:

- Bị `429`: code tự đợi và thử lại. Các câu đã chấm nằm trong `eval_cache.jsonl` nên chạy lại không bị tính lại.
- Hết hẳn quota: chạy tiếp mục 7 để tải kết quả về, chép `eval_cache.jsonl` vào project, rồi **mai** làm lại Bước 1 và upload New Version. (Đóng phiên Kaggle là mất file trong `/kaggle/working`, trừ khi bật *Persistence: Files only*.) Nếu bảng điểm hiện `N/A` ở cột Faithfulness thì mục 6 chưa chạy xong.
- Muốn đỡ tốn, chạy trước 2 cấu hình chính (giảm còn một nửa số lệnh gọi), đổi lệnh ở mục 6 thành:

  ```
  !python -u eval_full.py --configs "baseline,baseline + rerank"
  ```

### Đổi prompt hoặc code truy xuất thì phải xóa cache

Cache chỉ nhận diện theo *cấu hình + câu hỏi*. Nếu sửa prompt (`truy_van.py`), dữ liệu luật hay cách tìm kiếm, câu trả lời cũ vẫn bị dùng lại mà không báo: xóa `eval_cache.jsonl` (hoặc chạy `eval_full.py --reset`). Phiên Kaggle có bật *Persistence* thì xóa cả thư mục `/kaggle/working/VN-legal` trước khi chạy.

## Bước 5: Lấy kết quả về máy

Tab **Output** -> tải `vn_legal_results.zip` -> giải nén đè các file sau vào thư mục project:
`eval_report.md`, `eval_details.csv`, `bench_result.csv`, `eval_cache.jsonl`.
Sau đó cập nhật các bảng điểm trong `README.md` nếu số liệu thay đổi.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
| :-- | :-- |
| `Chưa bật GPU` | Session options -> Accelerator -> GPU, rồi chạy lại từ ô đầu |
| `Không thấy embed_luat.py` | Chưa Add Input dataset `vn-legal-data`, hoặc upload thiếu file |
| Tải model Hugging Face báo lỗi mạng | Bật Internet = On (cần xác minh điện thoại) |
| `TypeError ... unexpected keyword 'dtype'` | `transformers` cũ: chạy lại ô cài thư viện (đã ghim `transformers>=4.56`), sau đó **Restart session** |
| `GEMINI_API_KEY` không có | Secret phải được *attach* vào notebook (tick ở bảng Secrets) |
