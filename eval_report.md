# Báo cáo đánh giá RAG Pháp luật

Gen model: `gemini-2.5-flash` | Judge model: `gemini-2.5-flash`

| Cấu hình | Recall@1 | Recall@5 | MRR@10 | Faithfulness | Đúng trích dẫn (Match) | Không bịa nguồn (Grounded) | Từ chối đúng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **baseline** | 0.733 | 0.956 | 0.837 | 0.992 | 0.944 | 0.986 | 1.000 |
| **baseline + hybrid** | 0.778 | 0.978 | 0.867 | 0.993 | 0.933 | 0.954 | 0.900 |
| **baseline + rerank** | 0.889 | 0.989 | 0.941 | 0.990 | 0.989 | 0.967 | 0.800 |
| **baseline + hybrid + rerank** | 0.878 | 0.978 | 0.930 | 0.984 | 0.978 | 0.960 | 0.900 |

90 câu có đáp án (tính R@k, Faithfulness, Match, Grounded), 10 câu ngoài dữ liệu (chỉ tính Từ chối đúng).
