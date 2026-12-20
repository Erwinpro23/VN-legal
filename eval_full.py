"""Đánh giá toàn diện hệ thống RAG Pháp luật:
- Truy xuất (Retrieval): Recall@1, Recall@5, MRR@10
- Sinh câu trả lời (Generation): Faithfulness (LLM-as-judge), Độ đúng trích dẫn (Citation Match & Grounded)
- So sánh 4 cấu hình: baseline, + hybrid, + rerank, + hybrid + rerank
- Câu ngoài dữ liệu (cột dieu trống): không tính vào R@k / Match / Grounded, chấm riêng "Từ chối đúng"
- Trích dẫn không có trong ngữ cảnh bị lọc bỏ (loc_trich_dan) trước khi chấm, giống lúc hỏi đáp thật

Chạy:
    python eval_full.py                  # chạy đầy đủ toàn bộ câu hỏi cho cả 4 cấu hình
    python eval_full.py --configs "baseline,baseline + rerank"   # chỉ chạy 2 cấu hình (đỡ tốn quota LLM)
    python eval_full.py --limit 5        # test nhanh 5 câu đầu
    python eval_full.py --retrieval-only # chỉ đo Recall@k và MRR@10 (không gọi Groq)
    python eval_full.py --reset          # xóa cache cũ và chạy lại từ đầu
    python eval_full.py --cham-lai eval_details.csv  # chỉ tính lại bảng điểm từ file chi tiết cũ
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from openai import APIStatusError, OpenAI

import bench as B
import embed_luat as E
import search_luat as S
from truy_van import SYSTEM, format_context, load_env, loc_trich_dan

load_env()

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

RETRIEVAL_K = 10  # lấy top 10 để tính Recall@1, Recall@5, MRR@10
CONTEXT_K = 6     # đưa top 6 vào prompt cho LLM (giống truy_van.py / app.py)

CONFIGS = [
    {"name": "baseline", "dense_only": True, "rerank": False},
    {"name": "baseline + hybrid", "dense_only": False, "rerank": False},
    {"name": "baseline + rerank", "dense_only": True, "rerank": True},
    {"name": "baseline + hybrid + rerank", "dense_only": False, "rerank": True},
]

JUDGE_SYSTEM = """Bạn là giám khảo đánh giá độ trung thực (Faithfulness) của câu trả lời RAG pháp luật Việt Nam.
Nhiệm vụ: So sánh <cau_tra_loi> với <tai_lieu> được cung cấp.
1. Tách <cau_tra_loi> thành từng ý/khẳng định cụ thể (mức phạt, số ngày, tỷ lệ %, điều kiện, tên văn bản/điều khoản).
2. Kiểm tra xem mỗi ý có được <tai_lieu> hỗ trợ trực tiếp hay không (không suy diễn, không bịa đặt số liệu). Nếu câu trả lời chỉ nói không tìm thấy thông tin trong tài liệu mà không bịa thêm gì thì coi là trung thực (supported = total = 1).
3. Trả về DUY NHẤT một JSON object hợp lệ theo mẫu:
{"total_claims": <int>, "supported_claims": <int>, "faithfulness": <float từ 0.0 đến 1.0>, "reason": "<giải thích ngắn gọn 1 câu>"}"""

RE_SO_HIEU = re.compile(r"\d+/\d{4}/[A-ZĐa-zđ0-9-]+")
RE_DIEU_ITEM = re.compile(r"(?:Điều\s+(\d+[a-zđ]?)|Phụ\s+lục\s+([IVXLC\d]+))", re.I)
RE_PAREN = re.compile(r"\(([^()]+)\)")


def call_llm_with_retry(client, max_retries=8, **kwargs):
  """Gọi LLM API kèm retry khi gặp rate limit (429) hoặc lỗi tạm thời."""
  for attempt in range(max_retries):
    try:
      return client.chat.completions.create(**kwargs)
    except APIStatusError as e:
      if e.status_code in (429, 500, 503) and attempt < max_retries - 1:
        wait = min(60, (5 if e.status_code == 429 else 3) * (2**attempt))
        print(
            f"    [API {e.status_code}] đợi {wait}s rồi thử lại"
            f" ({attempt + 1}/{max_retries - 1})..."
        )
        time.sleep(wait)
        continue
      raise
def create_llm_client(provider: str, gen_model: str | None, judge_model: str | None):
    """Tạo OpenAI-compatible client cho Gemini (ưu tiên nếu có GEMINI_API_KEY) hoặc Groq."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()

    if provider == "auto":
        provider = "gemini" if gemini_key else "groq"

    if provider == "gemini":
        if not gemini_key:
            sys.exit("Chưa có GEMINI_API_KEY trong .env. Thêm dòng GEMINI_API_KEY=... vào file .env rồi chạy lại.")
        return (
            "gemini",
            OpenAI(api_key=gemini_key, base_url=GEMINI_BASE_URL),
            gen_model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            judge_model or os.environ.get("GEMINI_JUDGE_MODEL", "gemini-2.5-flash"),
            2.0,
        )

    if not groq_key:
        sys.exit("Chưa có GROQ_API_KEY trong .env. Dùng --retrieval-only nếu chỉ muốn đo Recall/MRR.")
    return (
        "groq",
        OpenAI(api_key=groq_key, base_url=GROQ_BASE_URL),
        gen_model or os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b"),
        judge_model or os.environ.get("JUDGE_MODEL", "openai/gpt-oss-120b"),
        0.5,
    )


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def extract_citations(answer: str) -> set[tuple[str, str]]:
    """Trích các cặp (so_hieu, dieu) từ câu trả lời, ghép mỗi Điều với số hiệu gần nhất."""
    found = set()

    def pair_in_text(text: str):
        so_matches = [(m.start(), m.group(0).upper()) for m in RE_SO_HIEU.finditer(text)]
        if not so_matches:
            return
        for m in RE_DIEU_ITEM.finditer(text):
            dieu = (m.group(1) or f"Phụ lục {m.group(2).upper()}").strip()
            pos = m.start()
            # Ưu tiên số hiệu đứng sau gần nhất (dạng "Điều X, 45/2019/QH14"); nếu không có thì lấy số hiệu gần nhất trước đó
            after = [s for p, s in so_matches if p >= pos]
            so_hieu = after[0] if after else so_matches[-1][1]
            found.add((so_hieu, dieu.lower()))

    for block in RE_PAREN.findall(answer):
        pair_in_text(block)

    for line in answer.splitlines():
        if len(RE_SO_HIEU.findall(line)) == 1:
            pair_in_text(line)

    return found


def eval_citations(answer: str, gt_answers: set[tuple[str, str]], contexts: list[dict]):
    """Tính Citation Match (khớp ground truth) và Citation Grounded (có trong context)."""
    extracted = extract_citations(answer)
    if not extracted:
        return 0.0, 0.0, []

    gt_norm = {(sh.upper(), d.lower()) for sh, d in gt_answers}
    ctx_norm = {(c.get("so_hieu", "").upper(), c.get("dieu", "").lower()) for c in contexts}

    match = 1.0 if any(
        d == gd and (not gsh or sh == gsh)
        for sh, d in extracted
        for gsh, gd in gt_norm
    ) else 0.0

    grounded_count = sum(1 for item in extracted if item in ctx_norm)
    grounded = grounded_count / len(extracted)
    return match, grounded, sorted(f"{sh}:{d}" for sh, d in extracted)


def judge_faithfulness(client, judge_model: str, contexts: list[dict], answer: str) -> dict:
    """Dùng LLM-as-judge chấm Faithfulness của câu trả lời dựa trên <tai_lieu>."""
    if not answer.strip():
        return {"total_claims": 0, "supported_claims": 0, "faithfulness": 0.0, "reason": "Câu trả lời rỗng"}

    ctx_text = format_context(contexts)
    user_msg = f"<tai_lieu>\n{ctx_text}\n</tai_lieu>\n\n<cau_tra_loi>\n{answer}\n</cau_tra_loi>"
    raw = ""
    for _ in range(2):
        resp = call_llm_with_retry(
            client,
            model=judge_model,
            temperature=0,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )
        raw = strip_think(resp.choices[0].message.content)
        if raw:
            break
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            total = max(int(data.get("total_claims", 1)), 1)
            sup = min(max(int(data.get("supported_claims", 0)), 0), total)
            score = float(data.get("faithfulness", sup / total))
            score = max(0.0, min(1.0, score))
            return {
                "total_claims": total,
                "supported_claims": sup,
                "faithfulness": score,
                "reason": str(data.get("reason", "")),
            }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return {"total_claims": 1, "supported_claims": 0, "faithfulness": 0.0, "reason": f"Parse lỗi: {raw[:120]}"}


def ngoai_du_lieu(gt):
    return not gt.rpartition(":")[2].strip()  # "so_hieu:" hoặc ":" = không có Điều đúng


def tong_hop(rows):
    """{config: {cột: điểm trung bình}}"""
    g = defaultdict(lambda: defaultdict(list))
    ngoai = defaultdict(int)
    for r in rows:
        s = g[r["config"]]
        if ngoai_du_lieu(r["gt"]):
            ngoai[r["config"]] += 1
            if "citations" in r:  # --retrieval-only không có câu trả lời để chấm
                s["tu_choi"].append(float(not r["citations"].strip()))
            continue
        rank = int(r["rank"]) if r["rank"].strip().isdigit() else None
        s["R@1"].append(float(rank == 1))
        s["R@5"].append(float(bool(rank) and rank <= 5))
        s["MRR"].append(1 / rank if rank else 0.0)
        for col in ("faithfulness", "citation_match", "citation_grounded"):
            if col in r:
                s[col].append(float(r[col] or 0))
    return {c: {k: sum(v) / len(v) for k, v in s.items()} | {"n": len(s["R@1"]), "n_ngoai": ngoai[c]}
            for c, s in g.items()}


def load_cache(path: Path) -> dict:
    cache = {}
    if not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            cache[(r["config"], r["question"])] = r
    return cache


def append_cache(path: Path, record: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_eval(args):
    questions = B.load_questions(args.questions, ngoai=True)
    if args.limit:
        questions = questions[:args.limit]
    print(f"Đánh giá {len(questions)} câu hỏi từ {args.questions}")

    # Dùng chung 1 embedding DB (BAAI/bge-m3) để so sánh công bằng
    E.MODEL = "BAAI/bge-m3"
    E.DB_PATH = E.HERE / "qdrant_db"
    E._m = None
    E.index(E.HERE / "output")

    cache_path = E.HERE / "eval_cache.jsonl"
    if args.reset and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path)

    client = None
    gen_model, judge_model, delay_sec = "", "", 0.5
    if not args.retrieval_only:
        prov, client, gen_model, judge_model, delay_sec = create_llm_client(
            args.provider, args.gen_model, args.judge_model
        )
        print(f"Provider: {prov} | Gen: {gen_model} | Judge: {judge_model}")

    detail_rows = []

    chon = [x.strip() for x in args.configs.split(",")] if args.configs else None
    if chon:
        sai = [x for x in chon if x not in {c["name"] for c in CONFIGS}]
        if sai:
            sys.exit(f"--configs không có: {sai}. Tên hợp lệ: {[c['name'] for c in CONFIGS]}")

    for cfg in CONFIGS:
        if chon and cfg["name"] not in chon:
            continue
        cname = cfg["name"]
        E.DENSE_ONLY = cfg["dense_only"]
        use_rerank = cfg["rerank"]
        print(f"\n=== Đang chạy: {cname} ===")


        for idx, q in enumerate(questions, 1):
            hits = S.search(q["question"], k=RETRIEVAL_K, rerank=use_rerank, rerank_candidates=20)
            rank = next((i for i, h in enumerate(hits, 1) if B.is_hit(h.payload, q)), None)

            row = {
                "config": cname,
                "question": q["question"],
                "gt": f"{q['so_hieu']}:{q['dieu']}",
                "rank": str(rank or f">{RETRIEVAL_K}"),
            }

            if not args.retrieval_only:
                key = (cname, q["question"])
                contexts = [h.payload for h in hits[:CONTEXT_K]]
                if key in cache:
                    rec = cache[key]
                else:
                    resp = call_llm_with_retry(
                        client,
                        model=gen_model,
                        max_tokens=2048,
                        temperature=0.3,
                        messages=[
                            {"role": "system", "content": SYSTEM},
                            {
                                "role": "user",
                                "content": f"<tai_lieu>\n{format_context(contexts)}\n</tai_lieu>\n\nCâu hỏi: {q['question']}",
                            },
                        ],
                    )
                    answer, _ = loc_trich_dan(strip_think(resp.choices[0].message.content), contexts)
                    j = judge_faithfulness(client, judge_model, contexts, answer)
                    rec = {"config": cname, "question": q["question"], "rank": rank, "answer": answer, **j}
                    append_cache(cache_path, rec)
                    cache[key] = rec
                    time.sleep(delay_sec)
                # chấm trích dẫn lại mỗi lần (rẻ, không gọi API): cache cũ chưa lọc cũng được lọc như câu mới
                rec["answer"], _ = loc_trich_dan(rec["answer"], contexts)
                rec["citation_match"], rec["citation_grounded"], rec["citations"] = eval_citations(
                    rec["answer"], q["answers"], contexts)

                row.update({
                    "faithfulness": f"{rec['faithfulness']:.2f}",
                    "citation_match": rec["citation_match"],
                    "citation_grounded": f"{rec['citation_grounded']:.2f}",
                    "citations": "; ".join(rec["citations"]),
                    "judge_reason": rec.get("reason", ""),
                })
                print(f"  [{idx}/{len(questions)}] rank={row['rank']} | faith={rec['faithfulness']:.2f} | cite_match={rec['citation_match']:.0f} | grounded={rec['citation_grounded']:.2f}")
            else:
                print(f"  [{idx}/{len(questions)}] rank={row['rank']}")

            detail_rows.append(row)

    print_and_save_report(tong_hop(detail_rows), detail_rows, args.retrieval_only, gen_model, judge_model)
    for c in E._clients.values():
        c.close()


def bang_diem(summary: dict) -> str:
    def fmt(val):
        return f"{val:.3f}" if val is not None else "N/A"

    cols = ["R@1", "R@5", "MRR", "faithfulness", "citation_match", "citation_grounded", "tu_choi"]
    lines = [
        "| Cấu hình | Recall@1 | Recall@5 | MRR@10 | Faithfulness | Đúng trích dẫn (Match) | Không bịa nguồn (Grounded) | Từ chối đúng |",
        "| :--- |" + " :---: |" * len(cols),
    ]
    for name, s in summary.items():
        lines.append(f"| **{name}** | " + " | ".join(fmt(s.get(c)) for c in cols) + " |")
    n = next(iter(summary.values()))
    return "\n".join(lines) + (f"\n\n{n['n']} câu có đáp án (tính R@k, Faithfulness, Match, Grounded), "
                               f"{n['n_ngoai']} câu ngoài dữ liệu (chỉ tính Từ chối đúng).")


def print_and_save_report(summary: dict, detail_rows: list[dict], retrieval_only: bool, gen_model: str, judge_model: str):
    table = bang_diem(summary)

    print("\n================ BẢNG SO SÁNH KẾT QUẢ ================\n")
    print(table)

    report_path = E.HERE / "eval_report.md"
    mode_note = "Chỉ đánh giá truy xuất (`--retrieval-only`)" if retrieval_only else f"Gen model: `{gen_model}` | Judge model: `{judge_model}`"
    report_path.write_text(f"# Báo cáo đánh giá RAG Pháp luật\n\n{mode_note}\n\n{table}\n", encoding="utf-8")

    detail_path = E.HERE / "eval_details.csv"
    if detail_rows:
        fieldnames = list(detail_rows[0].keys())
        with open(detail_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(detail_rows)

    print(f"\nĐã lưu bảng báo cáo: {report_path}")
    print(f"Đã lưu chi tiết từng câu: {detail_path}")


def main():
    ap = argparse.ArgumentParser(description="Đánh giá toàn diện RAG Pháp luật")
    ap.add_argument("questions", nargs="?", default=str(E.HERE / "eval_questions.csv"))
    ap.add_argument("--limit", type=int, default=0, help="Giới hạn số câu hỏi (0 = tất cả)")
    ap.add_argument("--retrieval-only", action="store_true", help="Chỉ đo Recall@k và MRR@10")
    ap.add_argument("--reset", action="store_true", help="Xóa eval_cache.jsonl để chạy lại từ đầu")
    ap.add_argument("--provider", choices=["auto", "gemini", "groq"], default="auto",
                    help="Chọn LLM provider (auto = ưu tiên GEMINI_API_KEY nếu có)")
    ap.add_argument("--configs", default=None,
                    help='Chỉ chạy một số cấu hình, ngăn bằng dấu phẩy, vd. "baseline,baseline + rerank" (mặc định: cả 4)')
    ap.add_argument("--gen-model", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--cham-lai", metavar="CSV", help="Không chạy eval, chỉ tính lại bảng điểm từ eval_details.csv cũ")
    args = ap.parse_args()
    if args.cham_lai:
        with open(args.cham_lai, encoding="utf-8-sig", newline="") as f:
            print(bang_diem(tong_hop(list(csv.DictReader(f)))))
        return
    run_eval(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows chuyển hướng output mặc định cp1252
    main()
