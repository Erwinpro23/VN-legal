"""Trích xuất hyperlink trong văn bản luật trỏ sang văn bản khác (bước 1 của việc "theo tham chiếu").

Dùng:
    python extract_links.py "D:/luat/luat-bhxh-2024.docx"     # file Word tải từ luatvietnam (giữ link)
    python extract_links.py "D:/luat/trang-da-luu.html"       # trang web đã lưu (Ctrl+S)
    python extract_links.py "https://luatvietnam.vn/...-d1.html"   # đọc thẳng URL (trang cần đăng nhập thì chỉ ra phần công khai)
    python extract_links.py --test                             # tự kiểm tra hàm phân tích

Ra 2 file cạnh file đầu vào (URL thì ở thư mục hiện tại): <tên>_links.jsonl và <tên>_links.csv (mở được bằng Excel).
Mỗi link: Điều/Khoản/Điểm chứa link, chữ được gắn link, URL đích, số hiệu + tên văn bản đích, Điều/Khoản đích nếu có.
Cuối cùng in bảng: văn bản nào được tham chiếu nhiều nhất -> biết nên tải văn bản nào tiếp.
Cần: pip install python-docx (đã có nếu chạy được extract_luat.py). Không cần thư viện thêm cho HTML.
"""
import csv
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

DIEU = re.compile(r"^Điều\s+(\d+[a-zđ]?)\s*\.")
KHOAN = re.compile(r"^(\d+)\.\s")
DIEM = re.compile(r"^([a-zđ])\)\s")
SO_HIEU = re.compile(r"\b(\d+/\d{4}/[A-ZĐ][A-ZĐ0-9-]*)")
LOAI_VB = r"(?:Bộ luật|Luật|Nghị định|Thông tư liên tịch|Thông tư|Nghị quyết|Quyết định|Pháp lệnh|Hiến pháp|Văn bản hợp nhất)"
TEN_VB = re.compile(LOAI_VB + r"\b[^,;:()\n]*?(?=\s+(?:số|ngày|năm\s+\d{4}\s+số)\b|[,;:()\n]|$)")
# Vị trí đích viết trong chữ link hoặc ngay trước link: "điểm a khoản 2 Điều 3 của <Luật ...>"
VI_TRI = re.compile(r"(?:điểm\s+([a-zđ])\s*,?\s*)?(?:khoản\s+(\d+)\s*,?\s*)?Điều\s+(\d+[a-zđ]?)", re.I)
# URL luatvietnam: .../luat-bao-hiem-xa-hoi-2024-so-41-2024-qh15-360809-d1.html
# ký hiệu: "qh15" (Luật) hoặc 2 phần "nd-cp", "tt-bldtbxh", "nq-ubtvqh15", "vbhn-vpqh"
SLUG_SO = re.compile(r"(?:^|-)(\d+)-(\d{4})-(qh\d+|[a-z]{1,6}-[a-z]{1,10}\d*)(?=-|\.|$)")
FRAG_DIEU = re.compile(r"dieu[_-]?(\d+[a-z]?)", re.I)
# Link trông như văn bản pháp luật (lọc menu, quảng cáo khi đọc trang HTML)
LAW_URL = re.compile(r"-d\d+\.html|/van-ban/|vbpl\.vn|ItemID=|congbao", re.I)


def so_hieu_from_slug(path):
    m = SLUG_SO.search(path.rstrip("/").rsplit("/", 1)[-1].lower())
    if not m:
        return None
    # shortcut: URL không dấu nên đoán lại chữ Đ cho vài ký hiệu hay gặp; ký hiệu lạ thì xem cột url
    ky_hieu = "-".join({"nd": "NĐ", "bldtbxh": "BLĐTBXH", "tldld": "TLĐLĐ"}.get(p, p.upper())
                       for p in m.group(3).split("-"))
    return f"{m.group(1)}/{m.group(2)}/{ky_hieu}"


def parse_target(anchor, url, before=""):
    """Từ chữ link (+ đoạn chữ ngay trước link) và URL -> số hiệu, tên, Điều/Khoản/Điểm đích."""
    u = urlparse(url)
    so = SO_HIEU.search(anchor)
    ten = TEN_VB.search(anchor)
    # Vị trí đích: ưu tiên trong chữ link, không có thì xem cuối đoạn chữ ngay trước link ("... khoản 2 Điều 3 của ")
    vt = VI_TRI.search(anchor) or next(
        (m for m in VI_TRI.finditer(before[-80:]) if re.fullmatch(r"\s*(?:của|tại|theo)?\s*", before[-80:][m.end():])), None)
    fd = FRAG_DIEU.search(unquote(u.fragment))
    return {
        "so_hieu_dich": so.group(1) if so else so_hieu_from_slug(u.path),
        "van_ban_dich": ten.group(0).strip() if ten else None,
        "dieu_dich": vt.group(3) if vt else (fd.group(1) if fd else None),
        "khoan_dich": vt.group(2) if vt else None,
        "diem_dich": vt.group(1) if vt else None,
    }


# ---------- Đọc file ra danh sách dòng; mỗi dòng là list (chữ, url hoặc None) ----------

def docx_lines(path):
    import docx  # pip install python-docx

    d = docx.Document(str(path))
    rels = d.part.rels
    lines = []
    fields = []  # trường HYPERLINK kiểu cũ (Word đổi từ .doc/HTML): [pha, mã lệnh, url]

    def field_url(instr):
        # HYPERLINK "url" [\l "neo"]  hoặc  HYPERLINK \l "neo" (link nội bộ)
        m = re.search(r'HYPERLINK\s+(\\l\s+)?"([^"]*)"(?:.*?\\l\s+"([^"]+)")?', instr)
        if not m:
            return None
        return "#" + m.group(2) if m.group(1) else m.group(2) + ("#" + m.group(3) if m.group(3) else "")

    def walk(el, link, out):
        for c in el:
            tag = c.tag[len(W):] if c.tag.startswith(W) else ""
            if tag == "hyperlink":
                rid, anchor = c.get(R_ID), c.get(W + "anchor")
                url = rels[rid].target_ref if rid in rels else ""
                walk(c, (url + ("#" + anchor if anchor else "")) or None, out)
            elif tag == "fldSimple":
                walk(c, field_url(c.get(W + "instr", "")) or link, out)
            elif tag == "fldChar":
                t = c.get(W + "fldCharType")
                if t == "begin":
                    fields.append(["instr", "", None])
                elif t == "separate" and fields:
                    fields[-1][0], fields[-1][2] = "result", field_url(fields[-1][1])
                elif t == "end" and fields:
                    fields.pop()
            elif tag == "instrText" and fields and fields[-1][0] == "instr":
                fields[-1][1] += c.text or ""
            elif tag == "t":
                if not (fields and fields[-1][0] == "instr"):
                    out.append((c.text or "", link or next((f[2] for f in reversed(fields) if f[2]), None)))
            elif tag == "tab":
                out.append(("\t", None))
            elif tag in ("br", "cr"):
                out.append(("\n", None))
            elif tag not in ("footnoteReference", "del", "rPr", "pPr"):
                walk(c, link, out)

    for p in d.element.body.iter(W + "p"):  # cả đoạn trong bảng
        segs = []
        walk(p, None, segs)
        line = []
        for text, url in segs:
            parts = text.split("\n")
            for k, part in enumerate(parts):
                if k:
                    lines.append(line)
                    line = []
                if part:
                    line.append((part, url))
        lines.append(line)
    return lines


class _Html(HTMLParser):
    BLOCK = {"p", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6", "br", "table", "section", "article"}

    def __init__(self, base):
        super().__init__(convert_charrefs=True)
        self.base, self.lines, self.line, self.href, self.skip = base, [], [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.lines.append(self.line)
            self.line = []
        if tag == "a":
            h = dict(attrs).get("href")
            self.href.append(urljoin(self.base, h) if h and not h.startswith(("javascript:", "mailto:")) else None)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self.skip = max(0, self.skip - 1)
        elif tag == "a" and self.href:
            self.href.pop()
        elif tag in self.BLOCK:
            self.lines.append(self.line)
            self.line = []

    def handle_data(self, data):
        if not self.skip and data:
            self.line.append((data, self.href[-1] if self.href else None))


def html_lines(html, base=""):
    p = _Html(base)
    p.feed(html)
    p.close()
    return p.lines + [p.line]


# ---------- Gắn mỗi link với Điều/Khoản/Điểm chứa nó ----------

def extract(lines, is_html=False, source_url=""):
    rows, dieu, khoan, diem, started = [], None, None, None, not is_html
    for line in lines:
        # gộp các mảnh chữ liền nhau cùng url thành 1 link
        merged = []
        for text, url in line:
            if merged and merged[-1][1] == url:
                merged[-1][0] += text
            else:
                merged.append([text, url])
        full = " ".join("".join(t for t, _ in merged).split())
        if not full:
            continue
        if m := DIEU.match(full):
            dieu, khoan, diem, started = m.group(1), None, None, True
        elif dieu and (m := KHOAN.match(full)):
            khoan, diem = m.group(1), None
        elif dieu and (m := DIEM.match(full)):
            diem = m.group(1)
        if full.startswith("Căn cứ"):
            started = True
        before = ""
        for text, url in merged:
            anchor = " ".join(text.split())
            if url and anchor:
                # HTML: bỏ menu/quảng cáo: chỉ lấy link trong thân văn bản, trông như văn bản luật, không chiếm trọn dòng
                if not is_html or (started and anchor != full
                                   and (LAW_URL.search(url) or re.search(LOAI_VB + r"|Điều\s+\d", anchor))):
                    t = parse_target(anchor, url, before)
                    rows.append({
                        "dieu": dieu, "khoan": khoan, "diem": diem,
                        "anchor": anchor, "url": url,
                        **t,
                        "noi_bo": url.startswith("#") or (bool(source_url) and url.split("#")[0] == source_url.split("#")[0]),
                        "ngu_canh": (before[-100:] + anchor)[-160:].strip(),
                    })
            before += text
    # cùng URL đích thì cùng văn bản: link chỉ ghi "Luật Việc làm" lấy số hiệu từ link khác ghi "Luật Việc làm số 38/2013/QH13"
    so = {r["url"].split("#")[0]: r["so_hieu_dich"] for r in rows if r["so_hieu_dich"]}
    for r in rows:
        r["so_hieu_dich"] = r["so_hieu_dich"] or so.get(r["url"].split("#")[0])
    return rows


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        if not r["noi_bo"]:
            groups[r["url"].split("#")[0]].append(r)
    print(f"\n{len(rows)} link, {sum(r['noi_bo'] for r in rows)} link nội bộ (trỏ trong chính văn bản), "
          f"{len(groups)} văn bản đích khác nhau.\n")
    print(f"{'Số lần':>6}  {'Số Điều':>7}  {'Số hiệu':<16} Tên văn bản / URL")
    for url, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ten = max((r["anchor"] for r in rs if re.match(LOAI_VB, r["anchor"])), key=len, default=rs[0]["anchor"])
        print(f"{len(rs):>6}  {len({r['dieu'] for r in rs}):>7}  {rs[0]['so_hieu_dich'] or '?':<16} {ten[:70]}")
        print(f"{'':>34}{url}")


def main():
    if len(sys.argv) < 2:
        src = input("Đường dẫn file .docx/.html hoặc URL: ").strip().strip('"')
    else:
        src = sys.argv[1]
    if src == "--test":
        return _selftest()
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            html = resp.read().decode(resp.headers.get_content_charset() or "utf-8", "replace")
        rows = extract(html_lines(html, src), is_html=True, source_url=src)
        out = Path.cwd() / (urlparse(src).path.rstrip("/").rsplit("/", 1)[-1].replace(".html", "") or "trang")
    else:
        path = Path(src)
        if not path.exists():
            raise SystemExit(f"Không thấy file: {path}")
        if path.suffix.lower() == ".docx":
            rows = extract(docx_lines(path))
        elif path.suffix.lower() in (".html", ".htm"):
            html = path.read_bytes().decode("utf-8", "replace")
            # trang lưu bằng Ctrl+S thường giữ URL gốc trong <link rel="canonical"> hoặc comment "saved from url"
            m = re.search(r'rel="canonical"\s+href="([^"]+)"|saved from url=\(\d+\)(\S+)', html)
            base = (m.group(1) or m.group(2)) if m else ""
            rows = extract(html_lines(html, base), is_html=True, source_url=base)
        else:
            raise SystemExit("Chỉ đọc .docx, .html/.htm hoặc URL. File .doc: mở Word -> Save As .docx; PDF thường mất link.")
        out = path.with_name(path.stem)
    if not rows:
        raise SystemExit("Không tìm thấy hyperlink nào. File Word tải về có thể đã bị bỏ link; thử lưu trang web (Ctrl+S) rồi chạy với file .html.")
    jl, cv = Path(f"{out}_links.jsonl"), Path(f"{out}_links.csv")
    jl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with cv.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel đọc đúng tiếng Việt
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary(rows)
    print(f"\nĐã ghi: {jl}\n        {cv}")


def _selftest():
    t = parse_target("Luật Việc làm số 74/2025/QH15", "https://luatvietnam.vn/lao-dong/luat-viec-lam-2025-x-1-d1.html",
                     "theo quy định tại khoản 2 Điều 3 của ")
    assert (t["so_hieu_dich"], t["van_ban_dich"], t["dieu_dich"], t["khoan_dich"]) == \
        ("74/2025/QH15", "Luật Việc làm", "3", "2"), t
    t = parse_target("Bộ luật Lao động", "https://luatvietnam.vn/lao-dong/bo-luat-lao-dong-2019-so-45-2019-qh14-179015-d1.html")
    assert (t["so_hieu_dich"], t["van_ban_dich"], t["dieu_dich"]) == ("45/2019/QH14", "Bộ luật Lao động", None), t
    assert so_hieu_from_slug("/x/nghi-dinh-135-2020-nd-cp-quy-dinh-ve-tuoi-nghi-huu-192483-d1.html") == "135/2020/NĐ-CP"
    assert so_hieu_from_slug("/x/luat-bao-hiem-xa-hoi-2024-so-41-2024-qh15-360809-d1.html") == "41/2024/QH15"
    html = ('<p>Điều 5. Đối tượng</p><p>1. Người lao động theo <a href="/lao-dong/bo-luat-lao-dong-2019-so-45-2019-qh14-179015-d1.html">'
            'Bộ luật Lao động</a> và Điều 2 của <a href="https://luatvietnam.vn/a-so-1-2020-qh14-999-d1.html#dieu_7">Luật A</a>.</p>'
            '<ul><li><a href="/lao-dong/menu-1-d1.html">Luật menu</a></li></ul>')
    rows = extract(html_lines(html, "https://luatvietnam.vn/"), is_html=True)
    assert [(r["dieu"], r["khoan"], r["so_hieu_dich"], r["dieu_dich"]) for r in rows] == \
        [("5", "1", "45/2019/QH14", None), ("5", "1", "1/2020/QH14", "2")], rows
    print("OK")


if __name__ == "__main__":
    main()
