"""So sánh các model trên bộ câu hỏi eval_questions.csv: Recall@1, Recall@5, MRR@10.

Chạy:  python bench.py                 (tự index thư mục output/ cho từng model nếu chưa có hoặc file đã đổi)
       python bench.py cau_hoi_khac.csv

File câu hỏi (CSV, mở bằng Excel được): question, so_hieu, dieu
  - dieu: số Điều ("25") hoặc "Phụ lục I"; nhiều đáp án đúng thì ngăn bằng "|", ví dụ "36|41"
  - đáp án nằm ở văn bản khác thì ghi "so_hieu:dieu", ví dụ "60|45/2019/QH14:107"
  - so_hieu để trống = khớp mọi văn bản
Kết quả từng câu ghi ra bench_result.csv.
"""
import csv
import sys

import embed_luat as E
import search_luat as S

MODELS = {  # tên: (model HuggingFace, thư mục DB, chỉ dùng dense?)
    "bge-m3 hybrid": ("BAAI/bge-m3", "qdrant_db", False),
    "bge-m3 dense": ("BAAI/bge-m3", "qdrant_db", True),  # so ngang hàng với Vietnamese_Embedding (không có sparse)
    "vietnamese-emb": ("AITeamVN/Vietnamese_Embedding", "qdrant_db_vn", True),
}
K = 10


def load_questions(path, ngoai=False):
    """ngoai=True giữ cả câu ngoài dữ liệu (dieu trống, answers rỗng) để eval_full.py chấm "Từ chối đúng"."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        # dieu trống = câu ngoài dữ liệu (để thử LLM từ chối), không tính vào R@k / MRR
        rows = [r for r in csv.DictReader(f)
                if r.get("question", "").strip() and (ngoai or (r.get("dieu") or "").strip())]
    for r in rows:
        r["so_hieu"] = r.get("so_hieu", "").strip()
        r["dieu"] = (r.get("dieu") or "").strip()
        r["answers"] = set()  # {(so_hieu hoặc "", dieu)}
        for d in filter(None, (x.strip() for x in r["dieu"].split("|"))):
            sh, _, dieu = d.rpartition(":")
            r["answers"].add((sh.strip() or r["so_hieu"], dieu.strip()))
    return rows


def is_hit(payload, q):
    return any(payload["dieu"] == d and (not sh or payload["so_hieu"] == sh) for sh, d in q["answers"])


def check_labels(questions):
    """Cảnh báo nếu đáp án trong file câu hỏi không có trong DB (sai số hiệu / số Điều)."""
    have = {(p.payload["so_hieu"], p.payload["dieu"]) for p in E.client().scroll(
        E.COLLECTION, limit=1_000_000, with_payload=["so_hieu", "dieu"])[0]}
    sohieu = {s for s, _ in have}
    for i, q in enumerate(questions, 2):
        for sh, d in q["answers"]:
            if not any(d == dd and (not sh or s == sh) for s, dd in have):
                hint = "" if not sh or sh in sohieu else f" (DB không có so_hieu này; đang có: {', '.join(sorted(sohieu))})"
                print(f"  ! dòng {i}: không tìm thấy {sh or '*'} / {d} trong DB{hint}")


def evaluate(questions):
    ranks = []
    for q in questions:
        hits = S.search(q["question"], k=K)
        ranks.append(next((i for i, h in enumerate(hits, 1) if is_hit(h.payload, q)), None))
    n = len(ranks)
    return ranks, {
        "R@1": sum(r == 1 for r in ranks if r) / n,
        "R@5": sum(r <= 5 for r in ranks if r) / n,
        "MRR@10": sum(1 / r for r in ranks if r) / n,
    }


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else E.HERE / "eval_questions.csv"
    questions = load_questions(path)
    print(f"{len(questions)} câu hỏi từ {path}")
    all_ranks, scores = {}, {}
    for name, (model, db, dense_only) in MODELS.items():
        print(f"\n=== {name} ({model}) ===")
        if model != E.MODEL or E._m is None:  # cùng model thì không load / index lại
            E.MODEL, E.DB_PATH, E._m = model, E.HERE / db, None
            E.index(E.HERE / "output")
            check_labels(questions)
        E.DENSE_ONLY = dense_only
        all_ranks[name], scores[name] = evaluate(questions)

    print(f"\n{'model':<16}{'R@1':>8}{'R@5':>8}{'MRR@10':>9}")
    for name, s in scores.items():
        print(f"{name:<16}{s['R@1']:>8.3f}{s['R@5']:>8.3f}{s['MRR@10']:>9.3f}")

    out = E.HERE / "bench_result.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "so_hieu", "dieu"] + [f"rank_{n}" for n in MODELS])
        for i, q in enumerate(questions):
            w.writerow([q["question"], q["so_hieu"], q["dieu"]] + [all_ranks[n][i] or f">{K}" for n in MODELS])
    print(f"\nChi tiết từng câu (rank của Điều đúng, >{K} = không tìm thấy): {out}")
    for c in E._clients.values():
        c.close()


if __name__ == "__main__":
    main()
