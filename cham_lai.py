"""Tổng hợp lại điểm từ eval_details.csv, tách riêng câu ngoài dữ liệu.

Chạy:  python cham_lai.py                    (đọc eval_details.csv cạnh script)
       python cham_lai.py duong/dan/eval_details.csv

Câu ngoài dữ liệu (gt trống hoặc ":") không có Điều đúng để so, nên:
  - không tính vào Match / Grounded / R@k (trước đây bị tính 0 điểm, kéo mọi cấu hình xuống ~6 điểm %)
  - chấm riêng cột "Từ chối đúng": đúng khi câu trả lời không trích dẫn Điều nào
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path


def ngoai_du_lieu(gt):
    return not gt.strip().strip(":").strip()


def tong_hop(rows):
    """{config: {cột: điểm trung bình}}"""
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        s = g[r["config"]]
        if ngoai_du_lieu(r["gt"]):
            s["tu_choi"].append(float(not r["citations"].strip()))
            continue
        rank = int(r["rank"]) if r["rank"].strip().isdigit() else None
        s["R@1"].append(float(rank == 1))
        s["R@5"].append(float(bool(rank) and rank <= 5))
        s["MRR"].append(1 / rank if rank else 0.0)
        for col in ("faithfulness", "citation_match", "citation_grounded"):
            s[col].append(float(r[col] or 0))
    return {c: {k: sum(v) / len(v) for k, v in s.items()} | {"n": len(s["R@1"]), "n_ngoai": len(s["tu_choi"])}
            for c, s in g.items()}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("eval_details.csv")
    with open(path, encoding="utf-8-sig", newline="") as f:
        kq = tong_hop(list(csv.DictReader(f)))
    cols = [("R@1", "R@1"), ("R@5", "R@5"), ("MRR", "MRR"), ("faithfulness", "Faith"),
            ("citation_match", "Match"), ("citation_grounded", "Grounded"), ("tu_choi", "Từ chối đúng")]
    w = max(map(len, kq)) + 2
    print(f"{'config':<{w}}" + "".join(f"{t:>14}" for _, t in cols))
    for c, s in kq.items():
        print(f"{c:<{w}}" + "".join(f"{s[k]:>14.3f}" if k in s else f"{'-':>14}" for k, _ in cols))
    n = next(iter(kq.values()))
    print(f"\n{n['n']} câu có đáp án (tính Match/Grounded), {n['n_ngoai']} câu ngoài dữ liệu (chỉ tính Từ chối đúng).")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows chuyển hướng output mặc định cp1252
    main()
