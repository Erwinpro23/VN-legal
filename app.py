"""
Demo RAG Pháp Luật Lao Động – FastAPI
Chạy:
    python -m uvicorn app:app --reload
Mở trình duyệt: http://127.0.0.1:8000
"""

import os, re
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from openai import APIStatusError, OpenAI
from memory import ConversationMemory
from truy_van import build_messages, load_env, make_summarizer, retrieve, rewrite_query, strip_think
import embed_luat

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
    print("⏳ Đang load model embedding, reranker & kết nối Qdrant...")
    embed_luat.load_model()
    embed_luat.load_reranker()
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

    # ── Bước 2b: Liên quan → RAG (Hybrid + Rerank) với câu hỏi đã viết lại ──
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


# ── Trang chủ (HTML + CSS + JS inline) ────────────────────────────
PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>RAG Pháp Luật Lao Động</title>
<style>
/* ── Reset & font ─────────────────────────────── */
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',Roboto,sans-serif;background:#f0f2f5;color:#1a1a2e;min-height:100vh;display:flex;flex-direction:column}

/* ── Header ───────────────────────────────────── */
header{background:linear-gradient(135deg,#0f3460,#16213e);color:#fff;text-align:center;padding:1.8rem 1rem .8rem}
header h1{font-size:1.6rem;font-weight:700;letter-spacing:.5px}
header p{font-size:.85rem;opacity:.75;margin-top:.35rem}

/* ── Main ─────────────────────────────────────── */
main{flex:1;max-width:820px;width:100%;margin:0 auto;padding:1.5rem 1rem 3rem}

/* ── Chat area ────────────────────────────────── */
#chat{display:flex;flex-direction:column;gap:.9rem;margin-bottom:1.2rem}
.bubble{max-width:88%;padding:.85rem 1.1rem;border-radius:14px;line-height:1.6;font-size:.93rem;word-wrap:break-word;white-space:pre-wrap;animation:fadeUp .25s ease}
.user-bubble{align-self:flex-end;background:#0f3460;color:#fff;border-bottom-right-radius:4px}
.bot-bubble{align-self:flex-start;background:#fff;border:1px solid #dde;border-bottom-left-radius:4px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.bot-bubble .sources{margin-top:.6rem;font-size:.8rem;color:#555;border-top:1px solid #eee;padding-top:.5rem}
.bot-bubble .sources span{display:block;margin-top:.15rem}

/* loading dots */
.loading span{display:inline-block;width:7px;height:7px;margin:0 2px;background:#0f3460;border-radius:50%;animation:dot 1.2s infinite}
.loading span:nth-child(2){animation-delay:.2s}
.loading span:nth-child(3){animation-delay:.4s}
@keyframes dot{0%,80%,100%{opacity:.25;transform:scale(.8)}40%{opacity:1;transform:scale(1.1)}}
@keyframes fadeUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}

/* ── Input bar ────────────────────────────────── */
form{display:flex;gap:.5rem;position:sticky;bottom:0;background:#f0f2f5;padding:.6rem 0}
input[type=text]{flex:1;padding:.7rem 1rem;border:1.5px solid #ccd;border-radius:10px;font-size:.95rem;outline:none;transition:border .2s}
input[type=text]:focus{border-color:#0f3460}
button{padding:.7rem 1.4rem;background:#0f3460;color:#fff;border:none;border-radius:10px;font-size:.95rem;cursor:pointer;transition:background .2s}
button:hover{background:#e94560}
button:disabled{opacity:.5;cursor:default}

/* ── Suggested questions ──────────────────────── */
.suggestions{display:flex;flex-wrap:wrap;gap:.5rem;margin-bottom:1rem}
.suggestions button{padding:.45rem .9rem;background:#fff;color:#0f3460;border:1.5px solid #0f3460;border-radius:18px;font-size:.82rem;cursor:pointer;transition:all .2s}
.suggestions button:hover{background:#0f3460;color:#fff}

/* ── Footer ───────────────────────────────────── */
footer{text-align:center;padding:.8rem;font-size:.75rem;color:#888;background:#e8eaed}
</style>
</head>
<body>
<header>
  <h1>⚖️ Trợ Lý Pháp Luật Lao Động</h1>
  <p>Hệ thống RAG – Truy vấn & Hỏi đáp dựa trên văn bản pháp luật Việt Nam</p>
</header>

<main>
  <!-- Gợi ý câu hỏi -->
  <div class="suggestions">
    <button type="button" onclick="fillQ(this)">Thời gian thử việc tối đa?</button>
    <button type="button" onclick="fillQ(this)">Nghỉ phép năm được bao nhiêu ngày?</button>
    <button type="button" onclick="fillQ(this)">Làm thêm giờ tối đa trong tháng?</button>
    <button type="button" onclick="fillQ(this)">Mức xử phạt khi không ký hợp đồng lao động?</button>
  </div>

  <div id="chat"></div>

  <form id="form" autocomplete="off">
    <input id="inp" type="text" placeholder="Nhập câu hỏi về luật lao động…" required autofocus/>
    <button id="btn" type="submit">Gửi</button>
    <button type="button" onclick="resetChat()" title="Xóa lịch sử hội thoại" style="background:#6c757d">🔄 Mới</button>
  </form>
</main>

<footer>Demo RAG – FastAPI &middot; Dữ liệu: Bộ luật Lao động, Nghị định 145/2020, 135/2020, 12/2022</footer>

<script>
const chat=document.getElementById('chat'),form=document.getElementById('form'),inp=document.getElementById('inp'),btn=document.getElementById('btn');
const sessionId=crypto.randomUUID?crypto.randomUUID():String(Date.now());

function fillQ(el){inp.value=el.textContent;inp.focus()}

async function resetChat(){
  await fetch('/api/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_id:sessionId})});
  chat.innerHTML='';inp.focus();
}

function addBubble(cls,html){
  const d=document.createElement('div');
  d.className='bubble '+cls;
  d.innerHTML=html;
  chat.appendChild(d);
  d.scrollIntoView({behavior:'smooth',block:'end'});
  return d;
}

form.addEventListener('submit',async e=>{
  e.preventDefault();
  const q=inp.value.trim();if(!q)return;
  addBubble('user-bubble',q);
  inp.value='';btn.disabled=true;

  const loader=addBubble('bot-bubble loading','<span></span><span></span><span></span>');

  try{
    const res=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q,session_id:sessionId})});
    const data=await res.json();
    let html=data.answer.replace(/</g,'&lt;').replace(/>/g,'&gt;');
    if(data.sources&&data.sources.length){
      html+='<div class="sources"><b>📚 Nguồn tham chiếu:</b>';
      data.sources.forEach((s,i)=>{
        html+=`<span>[${i+1}] ${s.van_ban} (${s.so_hieu}) – ${s.tieu_de}${s.phan}</span>`;
      });
      html+='</div>';
    }
    loader.className='bubble bot-bubble';
    loader.innerHTML=html;
  }catch(err){
    loader.className='bubble bot-bubble';
    loader.innerHTML='❌ Lỗi kết nối: '+err.message;
  }
  btn.disabled=false;inp.focus();
});
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return PAGE
