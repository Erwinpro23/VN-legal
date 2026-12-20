"""
Chạy:  python hoi_dap.py                   -> hỏi liên tục (có memory multi-turn), Enter trống để thoát
       python hoi_dap.py --debug           -> in thêm câu hỏi đã viết lại trước khi truy xuất
       python hoi_dap.py "nghỉ phép năm được mấy ngày?"

Lệnh trong lúc chat:
       /reset  -> xóa memory hội thoại hiện tại
       /debug  -> bật/tắt in câu hỏi đã viết lại
"""
import argparse
import os
import sys
from openai import APIStatusError, OpenAI

from memory import ConversationMemory
from truy_van import build_messages, make_summarizer, retrieve, rewrite_query

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

client = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY") or "chua-co-key",  # thiếu key thì main() báo lỗi dễ hiểu
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

memory = ConversationMemory(
    max_turns=int(os.environ.get("MEMORY_TURNS", "6")),
    summarizer=make_summarizer(client, MODEL),
)


def answer(question, session_id="cli", debug=False):
    history_text = memory.format_history(session_id)
    rewritten = rewrite_query(question, history_text, client, MODEL)
    if debug:
        print(f"[debug] Câu hỏi viết lại: {rewritten}")

    hits = retrieve(rewritten)
    stream = client.chat.completions.create(
        model=MODEL,
        max_tokens=4096,
        temperature=0.6,
        stream=True,
        messages=build_messages(question, hits, history_text),
    )

    in_think = False  # Hữu ích nếu model trả về thẻ <think>...</think>
    chunks_out = []
    for chunk in stream:
        if not chunk.choices:
            continue
        text = chunk.choices[0].delta.content or ""
        if "<think>" in text:
            in_think, text = True, text.split("<think>", 1)[0]
        if in_think and "</think>" in text:
            in_think, text = False, text.split("</think>", 1)[1].lstrip()
        if not in_think and text:
            print(text, end="", flush=True)
            chunks_out.append(text)

    citations = [
        {"so_hieu": p.get("so_hieu", ""), "dieu": p.get("dieu", ""), "tieu_de": p.get("tieu_de", "")}
        for p in hits
    ]
    print("\n\nNguồn đã tra:")
    for i, c in enumerate(citations, 1):
        print(f"  [{i}] {c['so_hieu']} - {c['tieu_de']}")

    full_answer = "".join(chunks_out).strip()
    memory.add_turn(question, full_answer, citations=citations, session_id=session_id)


def ask(question, session_id="cli", debug=False):
    try:
        answer(question, session_id=session_id, debug=debug)
    except APIStatusError as e:
        code = e.status_code
        hint = {
            400: "Request không hợp lệ (kiểm tra GEMINI_API_KEY) hoặc vượt quá giới hạn token của model.",
            401: "Sai hoặc chưa đặt GEMINI_API_KEY.",
            403: "API key bị từ chối hoặc tài khoản bị hạn chế quyền truy cập.",
            404: f"Không tìm thấy model '{MODEL}', hãy kiểm tra lại GEMINI_MODEL.",
            413: "Ngữ cảnh <tai_lieu> gửi lên quá dài.",
            429: "Hết quota hoặc vượt rate limit của Gemini, đợi một lúc rồi thử lại.",
            500: "Lỗi phía máy chủ Gemini, thử lại sau ít giây.",
            503: "Máy chủ Gemini đang quá tải tạm thời, thử lại sau ít giây.",
        }.get(code, "")
        print(f"\nLỗi Gemini API ({code}). {hint}\n{e.message}")


def main():
    ap = argparse.ArgumentParser(description="Hỏi đáp pháp luật lao động (multi-turn RAG)")
    ap.add_argument("question", nargs="*", help="Câu hỏi đơn lẻ (tùy chọn)")
    ap.add_argument("--debug", action="store_true", help="In câu hỏi đã viết lại trước khi truy xuất")
    ap.add_argument("--max-turns", type=int, default=memory.max_turns, help="Số lượt gần nhất giữ trong memory (mặc định 6)")
    args = ap.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("Chưa có GEMINI_API_KEY. Tạo file .env cạnh hoi_dap.py với dòng: GEMINI_API_KEY=...")

    memory.max_turns = max(1, args.max_turns)
    debug = args.debug
    session_id = "cli"

    print(f"Model: {MODEL} | Memory: {memory.max_turns} lượt | Debug: {'BẬT' if debug else 'TẮT'}")
    print("Lệnh nhanh: /reset (xóa memory), /debug (bật/tắt debug), Enter trống để thoát.")

    if args.question:
        ask(" ".join(args.question), session_id=session_id, debug=debug)
        return

    while q := input("\nCâu hỏi: ").strip():
        cmd = q.lower()
        if cmd == "/reset":
            memory.clear(session_id)
            print("Đã xóa lịch sử hội thoại.")
            continue
        if cmd == "/debug":
            debug = not debug
            print(f"Debug: {'BẬT' if debug else 'TẮT'}")
            continue
        ask(q, session_id=session_id, debug=debug)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows chuyển hướng output mặc định cp1252
    main()
