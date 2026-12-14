# Báo cáo đánh giá RAG Pháp luật

Gen model: `gemini-2.5-flash` | Judge model: `gemini-2.5-flash`

| Cấu hình | Recall@1 | Recall@5 | MRR@10 | Faithfulness | Đúng trích dẫn (Match) | Không bịa nguồn (Grounded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **baseline** | 0.625 | 0.875 | 0.745 | 1.000 | 0.844 | 0.914 |
| **baseline + hybrid** | 0.625 | 0.906 | 0.741 | 0.992 | 0.812 | 0.818 |
| **baseline + rerank** | 0.719 | 0.906 | 0.818 | 0.994 | 0.906 | 0.880 |
| **baseline + hybrid + rerank** | 0.719 | 0.906 | 0.818 | 0.996 | 0.906 | 0.870 |
