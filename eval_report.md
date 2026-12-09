# Báo cáo đánh giá RAG Pháp luật

Gen model: `gemini-2.5-flash` | Judge model: `gemini-2.5-flash`

| Cấu hình | Recall@1 | Recall@5 | MRR@10 | Faithfulness | Đúng trích dẫn (Match) | Không bịa nguồn (Grounded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **baseline** | 0.633 | 0.833 | 0.728 | 0.978 | 0.833 | 0.839 |
| **baseline + hybrid** | 0.600 | 0.833 | 0.716 | 0.963 | 0.833 | 0.844 |
| **baseline + rerank** | 0.633 | 0.833 | 0.728 | 0.978 | 0.867 | 0.883 |
| **baseline + hybrid + rerank** | 0.600 | 0.833 | 0.716 | 0.981 | 0.833 | 0.872 |
