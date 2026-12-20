"""Tìm kiếm và rerank đoạn luật trong Qdrant DB đã index bằng embed_luat.py.

Dùng:
    python search_luat.py "thời gian thử việc tối đa"
    python search_luat.py
"""
import sys

from qdrant_client import models

import embed_luat as E

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

_reranker = None


def load_reranker():
    """Cross-encoder reranker (BAAI/bge-reranker-v2-m3) chấm điểm lại cặp (câu hỏi, đoạn luật)."""
    global _reranker
    if _reranker is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
        mod = AutoModelForSequenceClassification.from_pretrained(
            RERANK_MODEL, dtype=torch.float16 if dev == "cuda" else torch.float32
        ).to(dev).eval()
        _reranker = (torch, tok, mod, dev)
    return _reranker


def rerank_hits(query, points, top_k=5):
    """Chấm điểm lại danh sách Qdrant points bằng cross-encoder và gộp theo chunk_id."""
    if not points:
        return []
    torch, tok, mod, dev = load_reranker()
    pairs = []
    for p in points:
        pl = p.payload
        head = " | ".join(x for x in (pl.get("van_ban"), pl.get("tieu_de")) if x)
        text = f"{head}\n{pl.get('noi_dung', '')}" if head else pl.get("noi_dung", "")
        pairs.append((query, text))

    scores = []
    for i in range(0, len(pairs), E.BATCH):
        batch = tok(
            pairs[i:i + E.BATCH], padding=True, truncation=True, max_length=1024, return_tensors="pt"
        ).to(dev)
        with torch.no_grad():
            logits = mod(**batch, return_dict=True).logits.view(-1).float().cpu().tolist()
        scores.extend(logits)

    ranked = sorted(zip(scores, points), key=lambda x: x[0], reverse=True)
    seen, hits = set(), []
    for s, p in ranked:
        cid = p.payload["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            hits.append(models.ScoredPoint(id=p.id, version=0, score=float(s), payload=p.payload))
            if len(hits) >= top_k:
                break
    return hits


def search(query, k=5, rerank=False, rerank_candidates=10):
    c = E.client()
    dense, sparse = E.encode([query])
    use_rerank = rerank and "rerank_hits" in globals()
    fetch_k = max(k * 4, rerank_candidates) if use_rerank else k * 4
    if E.DENSE_ONLY or sparse[0] is None:
        res = c.query_points(E.COLLECTION, query=dense[0], using="dense", limit=fetch_k, with_payload=True).points
    else:
        res = c.query_points(
            E.COLLECTION,
            prefetch=[models.Prefetch(query=dense[0], using="dense", limit=fetch_k),
                      models.Prefetch(query=sparse[0], using="sparse", limit=fetch_k)],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_k, with_payload=True,
        ).points
    if use_rerank:
        return rerank_hits(query, res, top_k=k)
    seen, hits = set(), []
    for p in res:  # gộp các phần con của cùng một Điều
        if p.payload["chunk_id"] not in seen:
            seen.add(p.payload["chunk_id"])
            hits.append(p)
    return hits[:k]


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Tìm kiếm & rerank đoạn luật trong Qdrant DB")
    ap.add_argument("query", nargs="*", help="Câu hỏi cần tra cứu (để trống để nhập tương tác)")
    parsed = ap.parse_args()
    parts = parsed.query[1:] if parsed.query and parsed.query[0] == "search" else parsed.query
    q = " ".join(parts) or input("Câu hỏi: ")
    for i, p in enumerate(search(q, rerank=True), 1):
        pl = p.payload
        phan = f" (phần {pl['phan']}/{pl['so_phan']})" if pl["so_phan"] > 1 else ""
        print(f"\n#{i} [{p.score:.3f}] {pl['van_ban']} - {pl['tieu_de']}{phan} - trang {pl['trang']}")
        print(pl["noi_dung"][:400].replace("\n", " ") + ("..." if len(pl["noi_dung"]) > 400 else ""))
    for c in E._clients.values():
        c.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows chuyển hướng output mặc định cp1252
    main()
