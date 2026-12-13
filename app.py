"""
Demo RAG Pháp Luật Lao Động – FastAPI
Chạy:
    python -m uvicorn app:app --reload
Mở trình duyệt: http://127.0.0.1:8000
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import APIStatusError, OpenAI
from memory import ConversationMemory
from truy_van import build_messages, load_env, make_summarizer, retrieve, rewrite_query, strip_think
import embed_luat
import search_luat

embed_luat.DENSE_ONLY = True  # Chỉ dùng Dense + Rerank, không dùng Hybrid

# ── Load .env & khởi tạo Groq client ──────────────────────────────
load_env()

# MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
# groq = OpenAI(
#     api_key=os.environ.get("GROQ_API_KEY"),
#     base_url="https://api.groq.com/openai/v1",
# )
MODEL = "gemini-2.5-flash"
groq = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai",
)
memory = ConversationMemory(
    max_turns=int(os.environ.get("MEMORY_TURNS", "6")),
    summarizer=make_summarizer(groq, MODEL),
)


# ── Preload model embedding + Qdrant khi server khởi động ─────────
@asynccontextmanager
async def lifespan(app):
    print("⏳ Đang load model embedding & kết nối Qdrant...")
    embed_luat.load_model()
    if hasattr(search_luat, "load_reranker"):
        search_luat.load_reranker()
    embed_luat.client()
    print("✅ Sẵn sàng!")
    yield

app = FastAPI(title="RAG Pháp Luật Lao Động", lifespan=lifespan)


# ── Prompt phân loại câu hỏi ───────────────────────────────────────
CLASSIFY_PROMPT = """Bạn là bộ lọc câu hỏi. Hãy phân loại câu sau là "LUAT" (liên quan pháp luật lao động Việt Nam) hay "KHAC" (vô nghĩa, spam, hoặc không liên quan pháp luật lao động).
Chỉ trả lời đúng 1 từ: LUAT hoặc KHAC.

Câu: {q}"""


# ── Schema ─────────────────────────────────────────────────────────
class Question(BaseModel):
    q: str
    session_id: str = "default"


class ResetReq(BaseModel):
    session_id: str = "default"


@app.post("/api/reset")
async def reset_session(body: ResetReq):
    memory.clear(body.session_id)
    return {"status": "ok"}


# ── API hỏi đáp ───────────────────────────────────────────────────
@app.post("/api/ask")
async def ask(body: Question):
    question = body.q.strip()
    if not question:
        return {"answer": "", "sources": []}
    if question.lower() == "/reset":
        memory.clear(body.session_id)
        return {"answer": "Đã xóa lịch sử hội thoại.", "sources": []}

    history_text = memory.format_history(body.session_id)
    rewritten = rewrite_query(question, history_text, groq, MODEL)

    # ── Bước 1: Phân loại câu hỏi (dùng câu đã viết lại để nhận diện đúng câu nối tiếp) ──
    try:
        cls_resp = groq.chat.completions.create(
            model=MODEL,
            max_tokens=20,
            temperature=0,
            messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(q=rewritten)}],
        )
        cls_raw = strip_think(cls_resp.choices[0].message.content or "")
        is_legal = "LUAT" in cls_raw.upper()
    except Exception:
        is_legal = True  # Nếu lỗi phân loại thì cứ tra cứu bình thường

    # ── Bước 2a: Không liên quan → trả lời trực tiếp, không tham chiếu ──
    if not is_legal:
        return {
            "answer": "Xin lỗi, câu hỏi của bạn không liên quan đến pháp luật lao động Việt Nam. "
                      "Vui lòng đặt câu hỏi về luật lao động, hợp đồng, nghỉ phép, lương, bảo hiểm… để tôi hỗ trợ.",
            "sources": [],
            "rewritten": rewritten,
        }

    # ── Bước 2b: Liên quan → RAG (Dense + Rerank) với câu hỏi đã viết lại ──
    hits = retrieve(rewritten)

    try:
        resp = groq.chat.completions.create(
            model=MODEL,
            max_tokens=4096,
            temperature=0.6,
            messages=build_messages(question, hits, history_text),
        )
        answer = strip_think(resp.choices[0].message.content or "")
    except APIStatusError as e:
        answer = f"⚠️ Lỗi Groq API ({e.status_code}): {e.message}"

    sources = []
    for p in hits:
        phan = f" (phần {p['phan']}/{p['so_phan']})" if p.get("so_phan", 1) > 1 else ""
        sources.append({
            "van_ban": p.get("van_ban", ""),
            "so_hieu": p.get("so_hieu", ""),
            "tieu_de": p.get("tieu_de", ""),
            "phan": phan,
        })

    if answer and not answer.startswith("⚠️"):
        memory.add_turn(question, answer, citations=sources, session_id=body.session_id)

    return {"answer": answer, "sources": sources, "rewritten": rewritten}





app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent / "static", html=True), name="static")
