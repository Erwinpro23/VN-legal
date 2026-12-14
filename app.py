"""
Demo RAG Pháp Luật Lao Động – FastAPI
Chạy:
    python -m uvicorn app:app --reload
Mở trình duyệt: http://127.0.0.1:8000
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from openai import APIStatusError, OpenAI
from pydantic import BaseModel

import embed_luat
from memory import ConversationMemory
import search_luat
from truy_van import (
    build_messages,
    load_env,
    make_summarizer,
    retrieve,
    rewrite_query,
    strip_think,
    van_ban_trong_db,
)

embed_luat.DENSE_ONLY = True

load_env()

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def create_llm_client() -> tuple[str, OpenAI, str]:
    """Khởi tạo OpenAI-compatible client (ưu tiên Gemini nếu có GEMINI_API_KEY, fallback Groq)."""
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()

    if provider == "auto":
        provider = "gemini" if gemini_key else "groq"

    if provider == "gemini" and gemini_key:
        return (
            "Gemini",
            OpenAI(api_key=gemini_key, base_url=GEMINI_BASE_URL),
            os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    if groq_key:
        return (
            "Groq",
            OpenAI(api_key=groq_key, base_url=GROQ_BASE_URL),
            os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b"),
        )
    raise RuntimeError(
        "Chưa cấu hình GEMINI_API_KEY hoặc GROQ_API_KEY trong file .env."
    )


PROVIDER_NAME: str = ""
llm: OpenAI | None = None
MODEL: str = ""
memory = ConversationMemory(max_turns=int(os.environ.get("MEMORY_TURNS", "6")))


def get_llm() -> tuple[str, OpenAI, str]:
    """Khởi tạo (1 lần) và trả về (provider_name, client, model)."""
    global PROVIDER_NAME, llm, MODEL
    if llm is None:
        PROVIDER_NAME, llm, MODEL = create_llm_client()
        memory.summarizer = make_summarizer(llm, MODEL)
    return PROVIDER_NAME, llm, MODEL

CLASSIFY_PROMPT = """Bạn là bộ lọc câu hỏi. Hãy phân loại câu sau là "LUAT" (liên quan pháp luật lao động Việt Nam, bảo hiểm xã hội, việc làm, an toàn vệ sinh lao động, hợp đồng, tiền lương, nghỉ phép, hưu trí, người lao động đi làm việc ở nước ngoài, hợp tác xã) hay "KHAC" (vô nghĩa, spam, hoặc không liên quan các lĩnh vực trên).
Chỉ trả lời đúng 1 từ: LUAT hoặc KHAC.

Câu: {q}"""

OFF_TOPIC_MSG = (
    "Xin lỗi, câu hỏi của bạn không liên quan đến pháp luật lao động Việt Nam. "
    "Vui lòng đặt câu hỏi về luật lao động, hợp đồng, nghỉ phép, lương, bảo hiểm… để tôi hỗ trợ."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("⏳ Đang load model embedding, reranker & kết nối Qdrant...")
    provider, _, model = get_llm()
    embed_luat.load_model()
    if hasattr(search_luat, "load_reranker"):
        search_luat.load_reranker()
    embed_luat.client()
    van_ban_trong_db()
    print(f"✅ Sẵn sàng! ({provider}: {model} | Dense + Rerank)")
    yield
    for c in embed_luat._clients.values():
        c.close()


app = FastAPI(title="RAG Pháp Luật Lao Động", lifespan=lifespan)


class Question(BaseModel):
    q: str
    session_id: str = "default"


class ResetReq(BaseModel):
    session_id: str = "default"


def is_legal_question(question: str) -> bool:
    """Phân loại câu hỏi có liên quan đến phạm vi pháp luật của hệ thống hay không."""
    _, client, model = get_llm()
    try:
        resp = client.chat.completions.create(
            model=model,
            max_tokens=20,
            temperature=0,
            messages=[{"role": "user", "content": CLASSIFY_PROMPT.format(q=question)}],
        )
        raw = strip_think(resp.choices[0].message.content or "")
        return "LUAT" in raw.upper()
    except Exception:
        return True


def generate_answer(question: str, hits: list[dict], history_text: str) -> str:
    """Sinh câu trả lời từ các điều luật đã truy xuất."""
    provider, client, model = get_llm()
    try:
        resp = client.chat.completions.create(
            model=model,
            max_tokens=4096,
            temperature=0.6,
            messages=build_messages(question, hits, history_text),
        )
        return strip_think(resp.choices[0].message.content or "")
    except APIStatusError as e:
        return f"⚠️ Lỗi {provider} API ({e.status_code}): {e.message}"
    except Exception as e:
        return f"⚠️ Lỗi kết nối {provider}: {e}"


def format_sources(hits: list[dict]) -> list[dict]:
    """Chuẩn hóa danh sách nguồn trả về cho frontend."""
    sources = []
    for p in hits:
        phan = f" (phần {p['phan']}/{p['so_phan']})" if p.get("so_phan", 1) > 1 else ""
        sources.append({
            "van_ban": p.get("van_ban", ""),
            "so_hieu": p.get("so_hieu", ""),
            "tieu_de": p.get("tieu_de", ""),
            "phan": phan,
        })
    return sources


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "dense_only": embed_luat.DENSE_ONLY,
        "provider": PROVIDER_NAME or "uninitialized",
        "model": MODEL or "uninitialized",
    }


@app.post("/api/reset")
def reset_session(body: ResetReq):
    memory.clear(body.session_id)
    return {"status": "ok"}


@app.post("/api/ask")
def ask(body: Question):
    question = body.q.strip()
    if not question:
        return {"answer": "", "sources": []}
    if question.lower() == "/reset":
        memory.clear(body.session_id)
        return {"answer": "Đã xóa lịch sử hội thoại.", "sources": []}

    _, client, model = get_llm()
    history_text = memory.format_history(body.session_id)
    rewritten = rewrite_query(question, history_text, client, model)

    if not is_legal_question(rewritten):
        return {
            "answer": OFF_TOPIC_MSG,
            "sources": [],
            "rewritten": rewritten,
        }

    hits = retrieve(rewritten)
    answer = generate_answer(question, hits, history_text)
    sources = format_sources(hits)

    if answer and not answer.startswith("⚠️"):
        memory.add_turn(question, answer, citations=sources, session_id=body.session_id)

    return {"answer": answer, "sources": sources, "rewritten": rewritten}


app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parent / "static", html=True),
    name="static",
)
