# ⚖️ VN-Legal RAG — Hệ thống Hỏi đáp Pháp luật Lao động Việt Nam

Hệ thống **Retrieval-Augmented Generation (RAG)** chuyên sâu cho lĩnh vực **Pháp luật Lao động & Bảo hiểm Việt Nam**, tích hợp trọn vẹn từ khâu bóc tách văn bản pháp luật (PDF scan OCR/VLM & Word giữ nguyên hyperlink/footnote), đánh chỉ mục vector vào Qdrant, truy xuất **Dense + Cross-Encoder Rerank**, tự động mở rộng **tham chiếu chéo giữa các Điều luật**, quản lý **bộ nhớ hội thoại nhiều lượt (multi-turn)**, giao diện Web FastAPI và bộ công cụ đánh giá định lượng đầy đủ (**Recall@k, MRR@10, Faithfulness, Citation Match & Grounded**).

---

## 🎯 Kết quả nổi bật

Đo trên **100 câu hỏi** (90 câu có đáp án + 10 câu ngoài dữ liệu), thêm Cross-Encoder Rerank vào Dense Search:

| Chỉ số | Dense | Dense + Rerank |
| :--- | :---: | :---: |
| Recall@1 | 0.733 | **0.889** |
| MRR@10 | 0.837 | **0.941** |
| Đúng trích dẫn | 0.944 | **0.989** |

*Bảng này đo với embedding `BAAI/bge-m3`. Cách đo, đủ 4 cấu hình và các lưu ý ở mục [Kết quả thực nghiệm](#kết-quả) bên dưới.*

---

## 🖥️ Giao diện Demo

![Giao diện Web Demo – Trợ Lý Pháp Luật Lao Động](Screenshot%202026-12-20%20205553.png)

---

## ✨ Điểm nổi bật

- **Bóc tách văn bản pháp luật chuẩn cấu trúc (`Chương` / `Điều`)**:
  - Hỗ trợ **PDF scan** bằng Tesseract OCR (`vie`) hoặc Vision-Language Model (`--engine vlm` qua Groq/HF API) và đọc trực tiếp **Word (`.docx` / `.doc`)** giữ nguyên bảng Markdown và footnote.
  - Tự động nhận diện **Văn bản hợp nhất (VBHN)**: đọc chú thích sửa đổi/bãi bỏ để xác định `ngay_hieu_luc` và `tinh_trang` của từng Điều.
  - Trích xuất **siêu liên kết tham chiếu (`tham_chieu`)** sang các Điều/văn bản khác.
- **Truy xuất tối ưu cho tiếng Việt pháp lý (Dense + Rerank)**:
  - Embedding: `AITeamVN/Vietnamese_Embedding` lưu trên **Qdrant** local (`qdrant_db_vn`), cắt chunk thông minh theo dòng (`MAX_CHARS = 3000`, `OVERLAP = 300`) kèm ngữ cảnh `văn bản | chương | điều`, chống trùng lặp bằng `uuid5` và kiểm tra thay đổi file bằng MD5.
  - Reranking: Cross-encoder `BAAI/bge-reranker-v2-m3` chấm điểm lại cặp `(câu hỏi, đoạn luật)` và gộp theo `chunk_id`.
- **Mở rộng tham chiếu chéo 1 tầng (`add_refs`)**:
  - Sau khi tìm được top Điều luật, hệ thống tự động đọc cả link `tham_chieu` lẫn cụm `"Điều N [của <Văn bản>]"` trong nội dung để kéo thêm tối đa `MAX_REF = 3` Điều liên quan; nếu văn bản được dẫn chưa có trong DB sẽ gắn mục `Xem thêm` để LLM nhắc người dùng mà không bịa nội dung.
- **Hội thoại nhiều lượt & chống lạc đề**:
  - **Query Rewriter**: viết lại câu hỏi nối tiếp (lược chủ ngữ) thành câu độc lập dựa trên lịch sử hội thoại.
  - **Topic Classifier**: lọc câu hỏi ngoài phạm vi pháp luật lao động/BHXH/việc làm trước khi gọi RAG.
  - **Conversation Memory**: giữ `6` lượt gần nhất và tự động tóm tắt các lượt cũ khi vượt ngưỡng.
  - **Trích dẫn bắt buộc & lọc trích dẫn (`cite`, `loc_trich_dan`)**: mỗi đoạn trong `<tai_lieu>` được gắn sẵn mẫu trích dẫn chuẩn `(Điều X, số hiệu văn bản)` / `(Phụ lục ..., số hiệu văn bản)`; `loc_trich_dan()` tự động loại bỏ các trích dẫn không có trong ngữ cảnh để tránh LLM trích nhầm Điều chỉ được nhắc gián tiếp.

---

## 🏗️ Kiến trúc hệ thống

```mermaid
flowchart LR
    A["PDF Scan / DOCX"] -->|"extract_luat.py / docx_to_jsonl.py"| B["JSONL theo từng Điều"]
    B -->|"embed_luat.py (Vietnamese_Embedding)"| C[("Qdrant DB")]
    U["Câu hỏi người dùng"] -->|"rewrite_query + memory.py"| R["Câu hỏi độc lập"]
    R -->|"is_legal_question"| F{"Liên quan pháp luật?"}
    F -- "Không" --> O["Từ chối lịch sự"]
    F -- "Có" --> S["search_luat.py: Dense Search"]
    C --> S
    S -->|"Top ứng viên"| RR["BAAI/bge-reranker-v2-m3"]
    RR -->|"truy_van.py: add_refs"| X["Top K Điều + Tham chiếu chéo"]
    X -->|"Gemini 2.5 Flash / Groq"| ANS["Câu trả lời + Trích dẫn Điều luật"]
```

---

## 📚 Kho dữ liệu văn bản đã xử lý (11 văn bản — 973 Điều/chunk)

| Văn bản | Số hiệu | Hiệu lực | Số Điều/chunk |
| :--- | :--- | :---: | :---: |
| Bộ luật Lao động *(VBHN 18/2026)* | `45/2019/QH14` | `2021-01-01` | 220 |
| Luật An toàn, vệ sinh lao động | `84/2015/QH13` | `2016-07-01` | 93 |
| Luật Bảo hiểm xã hội | `41/2024/QH15` | `2025-07-01` | 141 |
| Luật Hợp tác xã | `17/2023/QH15` | `2024-07-01` | 115 |
| Luật Người lao động VN đi làm việc ở nước ngoài theo HĐ | `69/2020/QH14` | `2022-01-01` | 74 |
| Luật Việc làm | `74/2025/QH15` | `2026-01-01` | 55 |
| Nghị định quy định tuổi nghỉ hưu | `135/2020/NĐ-CP` | `2021-01-01` | 42 |
| Nghị định hướng dẫn Bộ luật Lao động | `145/2020/NĐ-CP` | `2021-02-01` | 135 |
| Nghị định quy định mức lương tối thiểu | `293/2025/NĐ-CP` | `2026-01-01` | 5 |
| Nghị định về đăng ký lao động & thị trường lao động | `318/2025/NĐ-CP` | `2026-01-01` | 25 |
| Nghị định xử phạt VPHC lĩnh vực lao động, BHXH, XKLĐ | `283/2026/NĐ-CP` | `2026-09-10` | 68 |

---

<a id="kết-quả"></a>

## 📊 Kết quả thực nghiệm & So sánh

Bộ đánh giá gồm **100 câu hỏi** (90 câu có đáp án + 10 câu ngoài dữ liệu) trong [`eval_questions.csv`](eval_questions.csv), bao phủ tra cứu trực tiếp, tính toán, liên văn bản và câu hỏi ngoài phạm vi dữ liệu để kiểm tra khả năng không bịa nguồn.

### 1. So sánh Embedding Models (`bench.py` — [`bench_result.csv`](bench_result.csv))

*90 câu có đáp án.*

| Model & Chế độ tìm kiếm | Recall@1 | Recall@5 | MRR@10 |
| :--- | :---: | :---: | :---: |
| `BAAI/bge-m3` (Dense) | 0.733 | 0.956 | 0.837 |
| `BAAI/bge-m3` (Hybrid: Dense + Sparse RRF) | 0.778 | 0.978 | 0.867 |
| **`AITeamVN/Vietnamese_Embedding` (Dense)** | **0.811** | **0.989** | **0.889** |

> **Nhận xét**: `AITeamVN/Vietnamese_Embedding` (Dense) cao hơn cả hai chế độ của `BAAI/bge-m3` trên bộ câu hỏi này (`Recall@1` `0.733` → `0.811`, `MRR@10` `0.837` → `0.889` so với Dense).

### 2. Đánh giá tác động của Hybrid & Cross-Encoder Rerank (`eval_full.py` & `cham_lai.py`)

*Chạy trên cùng DB `BAAI/bge-m3` (`RETRIEVAL_K = 10`, `CONTEXT_K = 6`), Gen & Judge model: `gemini-2.5-flash`. **90 câu có đáp án** dùng để tính `Recall@1`, `Recall@5`, `MRR@10`, `Faithfulness`, `Match`, `Grounded`; **10 câu ngoài dữ liệu** chỉ tính `Từ chối đúng`. Trích dẫn được lọc bằng `loc_trich_dan()` trước khi chấm.*

| Cấu hình | Recall@1 | Recall@5 | MRR@10 | Faithfulness | Đúng trích dẫn (Match) | Không bịa nguồn (Grounded) | Từ chối đúng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **baseline** *(Dense)* | 0.733 | 0.956 | 0.837 | 0.992 | 0.944 | **0.986** | **1.000** |
| **baseline + hybrid** | 0.778 | 0.978 | 0.867 | **0.993** | 0.933 | 0.954 | 0.900 |
| **baseline + rerank** *(BAAI/bge-reranker-v2-m3)* | **0.889** | **0.989** | **0.941** | 0.990 | **0.989** | 0.967 | 0.800 |
| **baseline + hybrid + rerank** | 0.878 | 0.978 | 0.930 | 0.984 | 0.978 | 0.960 | 0.900 |

**Lưu ý khi đọc số liệu:**
- Câu trả lời của 32 câu đầu (cả 4 cấu hình) được sinh bằng **prompt cũ**, 68 câu còn lại bằng prompt hiện tại, nên `Faithfulness`, `Match`, `Grounded`, `Từ chối đúng` là số liệu trộn hai prompt. `Recall` và `MRR` không bị ảnh hưởng.
- `Từ chối đúng` đang chấm chặt: hễ câu trả lời có trích dẫn là tính không từ chối. Cả 4 lượt bị trừ điểm đều nói rõ là không tìm thấy quy định, rồi dẫn thêm một Điều liên quan.

> **Kết luận kiến trúc cho production (`app.py`)**:
> - **Cross-Encoder Rerank** giúp `Recall@1` tăng từ `0.733` → **`0.889`**, `MRR@10` từ `0.837` → **`0.941`**, tỷ lệ trích dẫn đúng (`Match`) từ `0.944` → **`0.989`**; đổi lại `Grounded` giảm nhẹ (`0.986` → `0.967`).
> - Khi đã có Rerank, thêm **Hybrid** không cải thiện `Recall`, `MRR` hay `Match`, nên [`app.py`](app.py) chạy **Dense (`AITeamVN/Vietnamese_Embedding`) + Rerank (`BAAI/bge-reranker-v2-m3`)**, tắt Hybrid (`embed_luat.DENSE_ONLY = True`). Tổ hợp embedding này với Rerank chưa được đo trong `eval_full.py`.

---

## 📁 Cấu trúc thư mục

```text
VN-legal/
├── extract_luat.py      # Bóc tách PDF scan (Tesseract OCR / VLM) & Word -> Markdown -> JSONL
├── docx_to_jsonl.py     # Chuyển .docx từ Thư viện Pháp luật -> JSONL kèm hyperlink tham chiếu
├── embed_luat.py        # Chunking, tạo vector (Vietnamese_Embedding / bge-m3) & index vào Qdrant
├── search_luat.py       # Tìm kiếm vector Qdrant + Cross-Encoder Rerank (bge-reranker-v2-m3)
├── truy_van.py          # Prompt hệ thống, Query Rewriter, tham chiếu chéo, format context & lọc trích dẫn
├── memory.py            # Quản lý lịch sử hội thoại multi-turn & tự tóm tắt lượt cũ
├── app.py               # Backend FastAPI (Dense + Rerank, Gemini/Groq) phục vụ Web UI
├── static/index.html    # Giao diện chat Web demo
├── hoi_dap.py           # CLI hỏi đáp streaming multi-turn (Gemini)
├── test_cli.py          # Bộ kiểm thử CLI (offline unit/integration tests + live smoke)
├── bench.py             # So sánh các mô hình embedding (Recall@1, Recall@5, MRR@10)
├── extract_links.py     # Trích hyperlink trỏ sang văn bản khác (docx_to_jsonl.py dùng)
├── eval_full.py         # Đánh giá end-to-end (Retrieval + Faithfulness + Citation Match/Grounded)
├── cham_lai.py          # Tổng hợp lại điểm từ eval_details.csv, tách riêng câu ngoài dữ liệu
├── eval_questions.csv   # Bộ 100 câu hỏi chuẩn (90 có đáp án + 10 ngoài dữ liệu) kèm đáp án & căn cứ pháp lý
├── bench_result.csv     # Chi tiết thứ hạng từng câu khi benchmark model
├── eval_details.csv     # Chi tiết điểm từng câu của eval_full.py
├── eval_report.md       # Bảng tổng hợp kết quả eval_full.py
├── Dockerfile           # Đóng gói FastAPI app + RAG pipeline
├── docker-compose.yml   # Chạy container kèm mount Qdrant DB, output & cache HuggingFace
├── .dockerignore        # Loại trừ dữ liệu thô, DB và .env khỏi Docker build context
└── requirements.txt     # Danh sách thư viện Python
```

---

## 🚀 Hướng dẫn cài đặt & Chạy

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```
*(Nếu dùng OCR PDF scan với `extract_luat.py`, cài thêm Tesseract OCR kèm gói ngôn ngữ tiếng Việt `vie`.)*

### 2. Cấu hình API Key
Chép `.env.example` thành `.env` ở thư mục gốc rồi điền key:
```env
GEMINI_API_KEY=your_gemini_api_key
# Hoặc dùng Groq thay cho Gemini (app.py, eval_full.py):
# GROQ_API_KEY=your_groq_api_key
```

### 3. Chuẩn bị dữ liệu & Đánh chỉ mục (Index)
```bash
# Bước 1 (tùy chọn): Bóc tách từ PDF hoặc DOCX ra thư mục output/
python extract_luat.py "duong_dan/file.pdf"
# hoặc với file Word:
python docx_to_jsonl.py input/*.docx

# Bước 2: Tạo vector & lưu vào Qdrant DB (qdrant_db_vn/)
python embed_luat.py
```

### 4. Chạy ứng dụng Web (FastAPI)
```bash
python -m uvicorn app:app --reload
```
Mở trình duyệt tại: **http://127.0.0.1:8000**

### 5. Chạy thử tìm kiếm / đánh giá qua CLI
```bash
# Tìm kiếm & rerank trực tiếp từ DB
python search_luat.py "thời gian thử việc tối đa"

# So sánh các mô hình embedding
python bench.py

# Đánh giá toàn diện RAG (Retrieval + Faithfulness + Citations + Từ chối đúng)
python eval_full.py

# Tính lại bảng điểm từ eval_details.csv (không gọi lại LLM API)
python eval_full.py --cham-lai eval_details.csv
# hoặc dùng script độc lập:
python cham_lai.py
```

### 6. Kiểm thử hệ thống qua CLI (`test_cli.py`)
```bash
# Chạy toàn bộ test offline (mock Qdrant/LLM/model, chạy nhanh không tốn API)
python test_cli.py -v

# Lọc test theo tên (ví dụ chỉ test FastAPI app)
python test_cli.py -v -k app

# Smoke test trực tiếp với Qdrant DB & model thật trên máy
python test_cli.py --live "thời gian thử việc tối đa"
python test_cli.py --live "thời gian thử việc tối đa" --with-llm
```

---

## 🐳 Deploy bằng Docker

### Yêu cầu trước khi chạy
1. Đã có file `.env` ở thư mục gốc (`GEMINI_API_KEY=...` hoặc `GROQ_API_KEY=...`).
2. Đã index sẵn Qdrant DB vào `qdrant_db_vn/` (hoặc có `output/*.jsonl` để chạy `embed_luat.py` trong container).

### Chạy nhanh với Docker Compose
```bash
# Build và khởi chạy ở chế độ nền
docker compose up -d --build

# Xem log khởi động (lần đầu sẽ tải Vietnamese_Embedding & bge-reranker-v2-m3 vào volume hf_cache)
docker compose logs -f

# Kiểm tra healthcheck
curl http://localhost:8000/api/health
```
Mở trình duyệt tại: **http://localhost:8000**

*(Nếu deploy trên server **chỉ có CPU** không có GPU NVIDIA, bạn có thể bỏ comment phần `USE_CPU_TORCH: "1"` trong [`docker-compose.yml`](docker-compose.yml) trước khi build để cài PyTorch bản CPU nhẹ hơn đáng kể.)*

### Chạy Docker thuần (không dùng Compose)
```bash
# Build image (thêm --build-arg USE_CPU_TORCH=1 nếu dùng CPU)
docker build -t vn-legal-rag .

# Chạy container và mount DB + cache HuggingFace
docker run -d --name vn-legal-rag \
  -p 8000:8000 \
  --env-file .env \
  -v "${PWD}/qdrant_db_vn:/app/qdrant_db_vn" \
  -v "${PWD}/output:/app/output" \
  -v vn_legal_hf_cache:/app/.cache/huggingface \
  vn-legal-rag
```

### Chạy test hoặc index lại bên trong container
```bash
# Chạy bộ test CLI trong container
docker compose exec vn-legal python test_cli.py -v

# Nếu mới thêm file .jsonl vào output/ và cần index lại vào qdrant_db_vn/
docker compose exec vn-legal python embed_luat.py
```
