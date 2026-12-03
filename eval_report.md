# Báo cáo đánh giá RAG Pháp luật

Gen model: `gemini-2.5-flash` | Judge model: `gemini-2.5-flash`

| Cấu hình | Recall@1 | Recall@5 | MRR@10 | Faithfulness | Đúng trích dẫn (Match) | Không bịa nguồn (Grounded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **baseline** | 0.720 | 0.920 | 0.832 | 0.955 | 0.960 | 0.927 |
| **baseline + hybrid** | 0.760 | 0.960 | 0.849 | 0.985 | 0.920 | 0.923 |
| **baseline + rerank** | 0.720 | 1.000 | 0.847 | 1.000 | 1.000 | 0.957 |
| **baseline + hybrid + rerank** | 0.720 | 1.000 | 0.843 | 0.993 | 0.920 | 0.900 |
