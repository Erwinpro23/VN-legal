import atexit
from collections import Counter
import hashlib
import json
import math
import re
import sys
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "qdrant_db_vn"
COLLECTION = "luat_lao_dong"
MODEL = "AITeamVN/Vietnamese_Embedding"
MAX_CHARS = 3000   # ~1000 token tiếng Việt, xa giới hạn 8192 của bge-m3 và giữ vector "sắc" hơn
OVERLAP = 300
BATCH = 8
DENSE_ONLY = False  # True = bỏ sparse khi tìm (bench dùng để so công bằng với model chỉ có dense)
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

_m = None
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
    for i in range(0, len(pairs), BATCH):
        batch = tok(
            pairs[i:i + BATCH], padding=True, truncation=True, max_length=1024, return_tensors="pt"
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


def load_model():
    """bge-m3 qua transformers thuần: dense = vector [CLS], sparse = relu(sparse_linear) theo từng token."""
    global _m
    if _m is None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(MODEL)
        enc = AutoModel.from_pretrained(MODEL, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
        try:
            lin = torch.nn.Linear(enc.config.hidden_size, 1)
            lin.load_state_dict(torch.load(hf_hub_download(MODEL, "sparse_linear.pt"), map_location="cpu"))
            lin = lin.to(dev, enc.dtype).eval()
        except Exception:  # model fine-tune không có sparse head -> chỉ dùng dense
            print(f"({MODEL} không có sparse_linear.pt, chỉ dùng dense)")
            lin = None
        skip = {tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id}
        _m = (torch, tok, enc, lin, skip, dev)
    return _m


def encode(texts):
    torch, tok, enc, lin, skip, dev = load_model()
    dense, sparse = [], []
    for i in range(0, len(texts), BATCH):
        b = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=8192, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = enc(**b).last_hidden_state
            dense += torch.nn.functional.normalize(h[:, 0].float(), dim=-1).cpu().tolist()
            if lin is None:
                sparse += [None] * len(h)
                continue
            w = torch.relu(lin(h)).squeeze(-1).float().cpu()
        for ids, ws in zip(b["input_ids"].cpu().tolist(), w.tolist()):
            d = {}
            for t, x in zip(ids, ws):
                if t not in skip and x > 0:
                    d[t] = max(d.get(t, 0.0), x)
            sparse.append(models.SparseVector(indices=list(d), values=list(d.values())))
    return dense, sparse


def split_text(text, max_chars=MAX_CHARS, overlap=OVERLAP):
    """Cắt theo dòng; dòng nào quá dài thì cắt cứng. Mỗi đoạn sau lặp lại `overlap` ký tự cuối đoạn trước."""
    if len(text) <= max_chars:
        return [text]
    lines = []
    for line in text.split("\n"):
        while len(line) > max_chars:
            lines.append(line[:max_chars])
            line = line[max_chars:]
        lines.append(line)
    parts, cur = [], ""
    for line in lines:
        if cur and len(cur) + 1 + len(line) > max_chars:
            parts.append(cur)
            cur = cur[-overlap:]
        cur = f"{cur}\n{line}" if cur else line
    if cur.strip():
        parts.append(cur)
    return parts


def build_points(rows, fname, fhash):
    """Trả về list (point_id, text_để_embed, payload)."""
    items = []
    for r in rows:
        parts = split_text(r.get("noi_dung", ""))
        for i, part in enumerate(parts):
            head = " | ".join(x for x in (r.get("van_ban"), r.get("chuong"), r.get("tieu_de")) if x)
            if len(parts) > 1:
                head += f" (phần {i + 1}/{len(parts)})"
            payload = {**r, "noi_dung": part, "chunk_id": r["id"], "phan": i + 1,
                       "so_phan": len(parts), "file": fname, "file_hash": fhash}
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['id']}#{i}"))
            items.append((pid, f"{head}\n{part}", payload))
    return items


_clients = {}


def client():
    if DB_PATH in _clients:
        return _clients[DB_PATH]
    c = _clients[DB_PATH] = QdrantClient(path=str(DB_PATH))
    atexit.register(c.close)  # đóng DB gọn khi thoát, tránh lỗi in ra lúc Python tắt
    if not c.collection_exists(COLLECTION):
        c.create_collection(
            COLLECTION,
            vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )
    return c


def file_filter(fname):
    return models.Filter(must=[models.FieldCondition(key="file", match=models.MatchValue(value=fname))])


def index(folder):
    folder = Path(folder)
    files = sorted(folder.glob("*.jsonl"))
    if not files:
        sys.exit(f"Không thấy file .jsonl nào trong {folder}")
    c = client()
    for f in files:
        raw = f.read_bytes()
        fhash = hashlib.md5(raw).hexdigest()
        old, _ = c.scroll(COLLECTION, scroll_filter=file_filter(f.name), limit=1, with_payload=["file_hash"])
        if old and old[0].payload.get("file_hash") == fhash:
            print(f"= {f.name}: không đổi, bỏ qua")
            continue
        rows = []
        for n, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  ! {f.name} dòng {n} lỗi JSON, bỏ qua: {e}")
        items = build_points(rows, f.name, fhash)
        dense, sparse = encode([t for _, t, _ in items])
        c.delete(COLLECTION, points_selector=models.FilterSelector(filter=file_filter(f.name)))
        c.upsert(COLLECTION, points=[
            models.PointStruct(id=pid, vector={"dense": d, "sparse": s} if s else {"dense": d}, payload=p)
            for (pid, _, p), d, s in zip(items, dense, sparse)
        ])
        _bm25_cache.pop(DB_PATH, None)
        print(f"+ {f.name}: {len(rows)} chunk -> {len(items)} vector")
    print(f"Xong. Tổng {c.count(COLLECTION).count} vector trong {DB_PATH}")


_bm25_cache = {}
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def build_bm25():
    """Xây chỉ mục BM25 (lưu cache theo DB_PATH) từ toàn bộ chunk trong Qdrant."""
    if DB_PATH in _bm25_cache:
        return _bm25_cache[DB_PATH]
    c = client()
    points, offset = [], None
    while True:
        batch, offset = c.scroll(COLLECTION, limit=500, offset=offset, with_payload=True)
        points.extend(batch)
        if offset is None:
            break
    n = len(points)
    tfs, df, doc_lens = [], Counter(), []
    for p in points:
        pl = p.payload or {}
        text = " ".join(x for x in (pl.get("van_ban"), pl.get("tieu_de"), pl.get("noi_dung")) if x)
        toks = _tokenize(text)
        tf = Counter(toks)
        tfs.append(tf)
        doc_lens.append(len(toks))
        for w in tf:
            df[w] += 1
    avgdl = (sum(doc_lens) / n) if n else 1.0
    idf = {w: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for w, freq in df.items()}
    _bm25_cache[DB_PATH] = (points, tfs, idf, doc_lens, avgdl)
    return _bm25_cache[DB_PATH]


def bm25_search(query: str, limit: int = 20):
    """Tìm top `limit` chunk bằng BM25 Okapi."""
    points, tfs, idf, doc_lens, avgdl = build_bm25()
    if not points:
        return []
    q_toks = _tokenize(query)
    k1, b = 1.5, 0.75
    scored = []
    for idx, (p, tf, dl) in enumerate(zip(points, tfs, doc_lens)):
        s = 0.0
        for w in q_toks:
            if w not in tf:
                continue
            f = tf[w]
            s += idf.get(w, 0.0) * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        if s > 0:
            scored.append((s, idx, p))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, _, p in scored[:limit]]


def rrf_merge(dense_points, sparse_points, k_rrf: int = 60):
    """Gộp kết quả Dense và BM25 theo Reciprocal Rank Fusion (RRF)."""
    scores, by_id = {}, {}
    for lst in (dense_points, sparse_points):
        for rank, p in enumerate(lst, 1):
            pid = p.id
            by_id[pid] = p
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k_rrf + rank)
    return [
        models.ScoredPoint(id=pid, version=0, score=float(sc), payload=by_id[pid].payload)
        for pid, sc in sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ]


def search(query, k=5, rerank=False, rerank_candidates=20):
    c = client()
    dense, sparse = encode([query])
    fetch_k = max(k * 4, rerank_candidates) if rerank else k * 4
    if DENSE_ONLY:
        res = c.query_points(COLLECTION, query=dense[0], using="dense", limit=fetch_k, with_payload=True).points
    elif sparse[0] is not None:
        res = c.query_points(
            COLLECTION,
            prefetch=[models.Prefetch(query=dense[0], using="dense", limit=fetch_k),
                      models.Prefetch(query=sparse[0], using="sparse", limit=fetch_k)],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_k, with_payload=True,
        ).points
    else:
        # Model chỉ có dense (vd. Vietnamese_Embedding): kết hợp thêm BM25 rồi gộp RRF
        dense_res = c.query_points(COLLECTION, query=dense[0], using="dense", limit=fetch_k, with_payload=True).points
        bm25_res = bm25_search(query, limit=fetch_k)
        res = rrf_merge(dense_res, bm25_res)[:fetch_k]
    if rerank:
        return rerank_hits(query, res, top_k=k)
    seen, hits = set(), []
    for p in res:  # gộp các phần con của cùng một Điều
        if p.payload["chunk_id"] not in seen:
            seen.add(p.payload["chunk_id"])
            hits.append(p)
    return hits[:k]


def main():
    args = sys.argv[1:]
    if args and args[0] == "search":
        q = " ".join(args[1:]) or input("Câu hỏi: ")
        for i, p in enumerate(search(q), 1):
            pl = p.payload
            phan = f" (phần {pl['phan']}/{pl['so_phan']})" if pl["so_phan"] > 1 else ""
            print(f"\n#{i} [{p.score:.3f}] {pl['van_ban']} - {pl['tieu_de']}{phan} - trang {pl['trang']}")
            print(pl["noi_dung"][:400].replace("\n", " ") + ("..." if len(pl["noi_dung"]) > 400 else ""))
    else:
        rest = [a for a in args if a != "index"]
        index(rest[0] if rest else HERE / "output")
    for c in _clients.values():
        c.close()


if __name__ == "__main__":
    main()
