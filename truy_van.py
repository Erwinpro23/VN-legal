"""Truy vấn DB Qdrant đã index bằng embed_luat.py (bge-m3, dense + sparse).

Chạy:  python truy_van.py                      -> gõ câu hỏi liên tục, Enter trống để thoát
       python truy_van.py "thời gian thử việc tối đa"
Model chỉ load 1 lần khi chạy kiểu hỏi liên tục, nên từ câu thứ 2 trở đi sẽ nhanh.
"""
import os
import re
import sys

import embed_luat as E

ENV_FILE = E.HERE / ".env"
ENV_KEYS = []  # tên các biến đọc được từ .env (để báo lỗi, không in giá trị)


def load_env():
    """Nạp .env cạnh script (vd. HF_TOKEN=hf_...). Giá trị trong .env thắng biến đặt bằng setx, để sửa key chỉ cần sửa .env."""
    if not ENV_FILE.is_file():
        return
    raw = ENV_FILE.read_bytes()
    # Notepad / PowerShell "echo > .env" hay lưu UTF-16, các editor khác lưu UTF-8 (có thể kèm BOM)
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", errors="replace")
    for line in text.splitlines():
        k, sep, v = line.strip().removeprefix("export ").partition("=")
        k = k.strip().lstrip("\ufeff")
        if sep and k and not k.startswith("#"):
            os.environ[k] = v.strip().strip("\"'")
            ENV_KEYS.append(k)


def env_help(name):
    """Giải thích vì sao không thấy biến `name`."""
    if not ENV_FILE.is_file():
        return f"Không thấy file {ENV_FILE}. Tạo file này với dòng: {name}=..."
    return (f"Đã đọc {ENV_FILE} nhưng không có {name}. Các biến đọc được: {', '.join(ENV_KEYS) or '(không có)'}.\n"
            f"Kiểm tra lại file có dòng {name}=... (viết đúng hoa/thường, đã bấm Ctrl+S lưu).")


load_env()

K = 6  # số Điều lấy ra cho mỗi câu hỏi

SYSTEM = """Bạn là trợ lý tư vấn pháp luật lao động Việt Nam.
Quy tắc bắt buộc để đảm bảo tính trung thực:
1. CHỈ trả lời dựa trên các đoạn văn bản pháp luật được cung cấp trong <tai_lieu>. Tuyệt đối KHÔNG sử dụng kiến thức bên ngoài, KHÔNG tự suy diễn, KHÔNG tự bổ sung số liệu, điều kiện hay ngoại lệ không có trong <tai_lieu>.
2. Nếu có <lich_su> hội thoại, CHỈ dùng nó để hiểu ngữ cảnh câu hỏi hiện tại (ví dụ đối tượng đang nhắc tới); tuyệt đối KHÔNG dùng <lich_su> làm nguồn trích dẫn hay căn cứ pháp lý.
3. Mỗi ý trả lời phải gắn trích dẫn riêng ngay sau nó theo đúng định dạng (Điều X, số hiệu văn bản), ví dụ (Điều 25, 45/2019/QH14). Nếu dẫn nhiều điều từ các văn bản khác nhau, tách thành từng cặp ngoặc riêng như (Điều 46, 45/2019/QH14) và (Điều 8, 145/2020/NĐ-CP).
4. Chỉ trích dẫn đúng Điều và số hiệu văn bản có xuất hiện trong <tai_lieu>. Nếu <tai_lieu> không đủ thông tin để trả lời (hoặc thiếu phần nào), nói rõ là không tìm thấy quy định trong tài liệu được cung cấp.
5. Trả lời bằng tiếng Việt, ngắn gọn, rõ ràng, giữ nguyên các con số cụ thể (ngày, tháng, %, mức phạt) đúng như trong <tai_lieu>."""

REWRITE_PROMPT = """Bạn là bộ viết lại câu hỏi (Query Rewriter) cho hệ thống tra cứu pháp luật lao động Việt Nam.
Nhiệm vụ: Dựa vào <lich_su> hội thoại (nếu cần), hãy viết lại <cau_hoi_moi> thành một câu hỏi ĐỘC LẬP, đầy đủ chủ ngữ và ngữ cảnh để tìm kiếm văn bản luật chính xác.
Quy tắc:
- Nếu <cau_hoi_moi> là câu hỏi nối tiếp (dùng đại từ, lược bỏ chủ ngữ như "còn trường hợp...", "thế thì sao?", "mức phạt thì thế nào?"), hãy ghép đúng ngữ cảnh từ <lich_su>.
- Nếu <cau_hoi_moi> đã độc lập hoặc KHÔNG liên quan đến <lich_su>, KHÔNG ép ngữ cảnh cũ vào — hãy trả về NGUYÊN VĂN <cau_hoi_moi>.
- Chỉ trả về DUY NHẤT câu hỏi sau khi viết lại, không giải thích, không thêm dấu ngoặc kép."""

SUMMARIZE_PROMPT = """Hãy tóm tắt ngắn gọn phần hội thoại pháp luật lao động cũ dưới đây thành 1 đoạn văn ngắn (tối đa 3-4 câu) bằng tiếng Việt, giữ lại các chủ đề chính, đối tượng và số hiệu/điều luật đã nhắc tới để làm ngữ cảnh cho các lượt sau."""


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def rewrite_query(question: str, history_text: str, client, model: str) -> str:
    """Viết lại câu hỏi nối tiếp thành câu hỏi độc lập; trả về nguyên câu nếu đã độc lập."""
    q = question.strip()
    if not q or not history_text.strip():
        return q
    try:
        resp = client.chat.completions.create(
            model=model,
            max_tokens=256,
            temperature=0,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"<lich_su>\n{history_text}\n</lich_su>\n\n<cau_hoi_moi>\n{q}\n</cau_hoi_moi>"},
            ],
        )
        rewritten = strip_think(resp.choices[0].message.content).strip().strip('"').strip("'")
        return rewritten or q
    except Exception:
        return q


def make_summarizer(client, model: str):
    """Tạo hàm tóm tắt các lượt hội thoại cũ khi vượt quá N lượt."""
    def summarize(old_summary: str, evicted: list[dict]) -> str:
        lines = [f"[Tóm tắt trước đó]\n{old_summary}"] if old_summary else []
        for m in evicted:
            role = "Người dùng" if m["role"] == "user" else "Trợ lý"
            lines.append(f"{role}: {m['content']}")
        resp = client.chat.completions.create(
            model=model,
            max_tokens=400,
            temperature=0,
            messages=[
                {"role": "system", "content": SUMMARIZE_PROMPT},
                {"role": "user", "content": "\n".join(lines)},
            ],
        )
        return strip_think(resp.choices[0].message.content)
    return summarize


def build_messages(question: str, hits: list[dict], history_text: str = "") -> list[dict]:
    """Ghép prompt gồm (a) lịch sử rút gọn (nếu có) và (b) các điều luật vừa truy xuất."""
    parts = []
    if history_text.strip():
        parts.append(f"<lich_su>\n{history_text}\n</lich_su>")
    parts.append(f"<tai_lieu>\n{format_context(hits)}\n</tai_lieu>")
    parts.append(f"Câu hỏi: {question}")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def retrieve(question, k=K):
    return [h.payload for h in E.search(question, k=k, rerank=True)]


def label(p):
    phan = f", phần {p['phan']}/{p['so_phan']}" if p.get("so_phan", 1) > 1 else ""
    return f"{p['van_ban']} ({p['so_hieu']}) - {p['tieu_de']}{phan}"


def format_context(hits):
    """Ghép các đoạn luật thành khối ngữ cảnh đánh số [1], [2]... để LLM trích dẫn."""
    return "\n\n".join(
        f"[{i}] {label(p)} | hiệu lực từ {p.get('ngay_hieu_luc') or '?'} | {p.get('tinh_trang') or ''}\n{p['noi_dung']}"
        for i, p in enumerate(hits, 1)
    )


def show(question):
    for i, p in enumerate(retrieve(question), 1):
        print(f"\n[{i}] {label(p)} - trang {p.get('trang')}")
        print(p["noi_dung"][:300].replace("\n", " ") + ("..." if len(p["noi_dung"]) > 300 else ""))


def main():
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return
    while q := input("\nCâu hỏi (Enter để thoát): ").strip():
        show(q)


if __name__ == "__main__":
    main()
