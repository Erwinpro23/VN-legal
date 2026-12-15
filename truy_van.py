"""Truy vấn DB Qdrant đã index bằng embed_luat.py (bge-m3, dense + sparse).

Chạy:  python truy_van.py                      -> gõ câu hỏi liên tục, Enter trống để thoát
       python truy_van.py "thời gian thử việc tối đa"
Model chỉ load 1 lần khi chạy kiểu hỏi liên tục, nên từ câu thứ 2 trở đi sẽ nhanh.

Sau khi tìm, lấy thêm tối đa MAX_REF Điều mà các Điều tìm được dẫn chiếu tới (chỉ 1 tầng):
  - link trong tham_chieu có số Điều đích (dieu_dich)
  - chữ trong nội dung: "Điều 25", "Điều 25 của Luật này", "khoản 2 Điều 169 của Bộ luật Lao động"
Văn bản được dẫn mà DB không có thì chỉ ghi tên ở dòng "Xem thêm" để LLM nhắc người dùng.
"""
import os
import re
import sys

import embed_luat as E
import search_luat as S  # embed_luat.search không có rerank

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
        k = k.strip().lstrip("﻿")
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
MAX_REF = 3  # số Điều được dẫn chiếu lấy thêm tối đa (0 = tắt)

SYSTEM = """Bạn là trợ lý tư vấn pháp luật lao động Việt Nam.
Quy tắc bắt buộc để đảm bảo tính trung thực:
1. CHỈ trả lời dựa trên các đoạn văn bản pháp luật được cung cấp trong <tai_lieu>. Tuyệt đối KHÔNG sử dụng kiến thức bên ngoài, KHÔNG tự suy diễn, KHÔNG tự bổ sung số liệu, điều kiện hay ngoại lệ không có trong <tai_lieu>.
2. Nếu có <lich_su> hội thoại, CHỈ dùng nó để hiểu ngữ cảnh câu hỏi hiện tại (ví dụ đối tượng đang nhắc tới); tuyệt đối KHÔNG dùng <lich_su> làm nguồn trích dẫn hay căn cứ pháp lý.
3. Mỗi ý trả lời phải gắn trích dẫn riêng ngay sau nó, chép đúng dòng "Trích dẫn:" của đoạn làm căn cứ, dạng (Điều X, số hiệu văn bản) hoặc (Phụ lục, số hiệu văn bản), ví dụ (Điều 25, 45/2019/QH14), (Phụ lục, 293/2025/NĐ-CP). Thông tin lấy từ phụ lục (danh mục địa bàn, bảng, biểu) thì trích Phụ lục, không trích Điều. Nếu dẫn nhiều điều từ các văn bản khác nhau, tách thành từng cặp ngoặc riêng như (Điều 46, 45/2019/QH14) và (Điều 8, 145/2020/NĐ-CP).
4. Chỉ trích dẫn các Điều/Phụ lục có dòng "Trích dẫn:" trong <tai_lieu>. Điều chỉ được NHẮC TỚI bên trong nội dung một đoạn (vd. "theo Điều 2 của Luật này") mà không có đoạn riêng thì KHÔNG được trích; hãy trích đoạn đang nhắc tới nó. Nếu <tai_lieu> không đủ thông tin để trả lời (hoặc thiếu phần nào), nói rõ là không tìm thấy quy định trong tài liệu được cung cấp.
5. Trả lời bằng tiếng Việt, ngắn gọn, rõ ràng, giữ nguyên các con số cụ thể (ngày, tháng, %, mức phạt) đúng như trong <tai_lieu>.
6. Đoạn ghi "THAM CHIẾU" là Điều mà đoạn khác dẫn chiếu tới, dùng để làm rõ đoạn đó và được trích dẫn như đoạn thường. Dòng "Xem thêm" chỉ nêu tên văn bản KHÔNG có nội dung trong <tai_lieu>: chỉ được khuyên người dùng xem thêm văn bản đó, KHÔNG được nêu nội dung hay dùng nó làm căn cứ."""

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


# ---------- Tham chiếu chéo ----------

LOAI = r"(?:Bộ luật|Luật|Nghị định|Thông tư|Nghị quyết|Pháp lệnh)"
DIEU_REF = re.compile(r"Điều\s+(\d+[a-zđ]?)\b")
SAU_DIEU = re.compile(r"\s*(?:của\s+)?(" + LOAI + r"\b[^,;.:()\n]*)")  # tên văn bản viết ngay sau "Điều N"
SO_HIEU = re.compile(r"\b(\d+/\d{4}/[A-ZĐ][A-ZĐ0-9-]*)")
_van_ban = None


def van_ban_trong_db():
    """{tên văn bản viết thường: số hiệu} của các văn bản đã index (đọc DB 1 lần)."""
    global _van_ban
    if _van_ban is None:
        pts = E.client().scroll(E.COLLECTION, limit=1_000_000, with_payload=["van_ban", "so_hieu"])[0]
        _van_ban = {p.payload["van_ban"].lower(): p.payload["so_hieu"] for p in pts}
    return _van_ban


def refs_in_links(p):
    """(so_hieu hoặc None nếu DB không có, dieu, tên) từ các link có số Điều đích."""
    db = set(van_ban_trong_db().values())
    return [(t.get("so_hieu_dich") if t.get("so_hieu_dich") in db else None, t["dieu_dich"], t.get("anchor"))
            for t in p.get("tham_chieu") or [] if t.get("dieu_dich")]


def refs_in_text(p):
    """(so_hieu hoặc None nếu DB không có, dieu, tên) từ chữ "Điều N [của <văn bản>]" trong nội dung."""
    db = van_ban_trong_db()
    text = p["noi_dung"].replace("\xa0", " ")
    out = []
    for m in DIEU_REF.finditer(text):
        sau = SAU_DIEU.match(text, m.end())
        ten = re.split(r"\s+(?:và\s+(?:Điều|khoản|điểm)|về|được|thì|khi|nếu|để|đối với|theo|như sau|ngày)\b", sau.group(1))[0].strip() if sau else ""
        if not ten or re.match(LOAI + r"\s+này\b", ten):  # "Điều 25", "Điều 25 của Luật này" = cùng văn bản
            out.append((p["so_hieu"], m.group(1), None))
            continue
        so = SO_HIEU.search(ten)
        # shortcut: chỉ ghi tên (vd "Luật Bảo hiểm xã hội") thì lấy bản đang có trong DB; khi index nhiều phiên bản cùng tên thì cần xét năm
        sh = so.group(1) if so else next((s for t, s in sorted(db.items(), key=lambda x: -len(x[0]))
                                          if ten.lower().startswith(t)), None)
        out.append((sh if sh in db.values() else None, m.group(1), ten[:80]))
    return out


def fetch_dieu(so_hieu, dieu):
    """Payload phần đầu của Điều (so_hieu, dieu) trong DB, hoặc None."""
    f = E.models.Filter(must=[E.models.FieldCondition(key="so_hieu", match=E.models.MatchValue(value=so_hieu)),
                              E.models.FieldCondition(key="dieu", match=E.models.MatchValue(value=dieu))])
    pts = E.client().scroll(E.COLLECTION, scroll_filter=f, limit=50, with_payload=True)[0]
    return min((p.payload for p in pts), key=lambda x: x.get("phan", 1), default=None)


def add_refs(hits, max_ref=MAX_REF):
    """Thêm tối đa max_ref Điều được các hit dẫn chiếu (ưu tiên hit xếp trên, link trước chữ); 1 tầng."""
    if max_ref <= 0:
        return hits
    have = {(p["so_hieu"], p["dieu"]) for p in hits}
    out, refs = list(hits), []
    for i, p in enumerate(hits):
        xem_them = []
        for sh, dieu, ten in refs_in_links(p) + refs_in_text(p):
            if sh is None:
                if f"Điều {dieu} {ten}" not in xem_them:
                    xem_them.append(f"Điều {dieu} {ten}")
            elif len(refs) < max_ref and (sh, dieu) not in have:
                have.add((sh, dieu))
                if r := fetch_dieu(sh, dieu):
                    refs.append({**r, "tham_chieu_tu": i + 1})
        if xem_them:
            out[i] = {**p, "xem_them": xem_them}
    return out + refs


def retrieve(question, k=K, max_ref=MAX_REF):
    return add_refs([h.payload for h in S.search(question, k=k, rerank=True)], max_ref)


def label(p):
    phan = f", phần {p['phan']}/{p['so_phan']}" if p.get("so_phan", 1) > 1 else ""
    return f"{p['van_ban']} ({p['so_hieu']}) - {p['tieu_de']}{phan}"


def cite(p):
    """Chuỗi trích dẫn chuẩn của một đoạn: (Điều 25, 45/2019/QH14) hoặc (Phụ lục I, 145/2020/NĐ-CP)."""
    d = p["dieu"]
    return f"({d if d.startswith('Phụ lục') else 'Điều ' + d}, {p['so_hieu']})"


CITE = re.compile(r"\(([^()]*?\b(\d+/\d{4}/[A-ZĐ][A-ZĐ0-9-]*))\s*\)")  # cặp ngoặc có số hiệu
CITE_DIEU = re.compile(r"Phụ lục(?:\s+[IVX]+\b)?|Điều\s+(\d+[a-zđ]?)")


def parse_citations(answer):
    """[(so_hieu, dieu)] theo thứ tự xuất hiện; dieu là "25" hoặc "Phụ lục"/"Phụ lục I" như payload."""
    return [(m[2], d[1] or d[0]) for m in CITE.finditer(answer) for d in CITE_DIEU.finditer(m[1])]


def loc_trich_dan(answer, hits):
    """Bỏ các trích dẫn không có trong ngữ cảnh (LLM hay trích Điều chỉ được nhắc tới trong nội dung đoạn).
    Trả về (câu trả lời đã lọc, [trích dẫn đã bỏ])."""
    have = {(p["so_hieu"], p["dieu"]) for p in hits}
    bo = []

    def sua(m):
        refs = [(m[2], d[1] or d[0]) for d in CITE_DIEU.finditer(m[1])]
        giu = [r for r in refs if r in have]
        bo.extend(r for r in refs if r not in have)
        if len(giu) == len(refs):
            return m[0]
        return " ".join(cite({"so_hieu": sh, "dieu": d}) for sh, d in giu)

    out = CITE.sub(sua, answer)
    return re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", out)), bo


def format_context(hits):
    """Ghép các đoạn luật thành khối ngữ cảnh đánh số [1], [2]... để LLM trích dẫn."""
    def one(i, p):
        tc = f"THAM CHIẾU (được dẫn từ [{p['tham_chieu_tu']}]) " if p.get("tham_chieu_tu") else ""
        xt = f"\nXem thêm (văn bản không có trong tài liệu): {'; '.join(p['xem_them'])}" if p.get("xem_them") else ""
        return (f"[{i}] {tc}{label(p)} | hiệu lực từ {p.get('ngay_hieu_luc') or '?'} | {p.get('tinh_trang') or ''}\n"
                f"Trích dẫn: {cite(p)}\n{p['noi_dung']}{xt}")
    return "\n\n".join(one(i, p) for i, p in enumerate(hits, 1))


def show(question):
    for i, p in enumerate(retrieve(question), 1):
        tc = f"  <- tham chiếu từ [{p['tham_chieu_tu']}]" if p.get("tham_chieu_tu") else ""
        print(f"\n[{i}] {label(p)} - trang {p.get('trang')}{tc}")
        print(p["noi_dung"][:300].replace("\n", " ") + ("..." if len(p["noi_dung"]) > 300 else ""))
        if p.get("xem_them"):
            print("    Xem thêm: " + "; ".join(p["xem_them"]))


def main():
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return
    while q := input("\nCâu hỏi (Enter để thoát): ").strip():
        show(q)


if __name__ == "__main__":
    main()
