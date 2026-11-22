"""Giống embed_luat.py nhưng dùng model AITeamVN/Vietnamese_Embedding (bge-m3 fine-tune cho tiếng Việt).
Lưu vào thư mục riêng qdrant_db_vn/ để so sánh với bge-m3 gốc.

Index:   python embed_vn.py
Tìm thử: python embed_vn.py search "người lao động nghỉ hưu ở tuổi bao nhiêu"
"""
import embed_luat as E

E.MODEL = "AITeamVN/Vietnamese_Embedding"
E.DB_PATH = E.HERE / "qdrant_db_vn"

if __name__ == "__main__":
    E.main()
