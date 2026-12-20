"""OCR văn bản luật (PDF scan) -> Markdown để soát lỗi -> JSONL mỗi dòng một Điều.

Cài đặt:
    pip install pymupdf pytesseract
    Tesseract + gói tiếng Việt (Windows: https://github.com/UB-Mannheim/tesseract/wiki, tick "Vietnamese")

Dùng: `python extract_luat.py "D:/luat/file.pdf"` (hoặc chạy không tham số rồi dán đường dẫn).
    Chọn cách đọc PDF: `--engine ocr` (mặc định, Tesseract trên máy) hoặc `--engine vlm` (gửi ảnh từng trang
    lên API model đọc ảnh, ra Markdown giữ Chương/Điều/Khoản và bảng). Có thể đổi mặc định bằng ENGINE bên dưới.
    File Word (.docx, hoặc .doc nếu máy có LibreOffice) được đọc thẳng chữ, không OCR/VLM: nhanh và không sai chữ.
    Chú thích (footnote) của Word thành [^n], bảng thành bảng Markdown. Cần: pip install python-docx
    Script hỏi tên văn bản, số hiệu, ngày hiệu lực: Enter = giữ giá trị gợi ý trong [ ].
    Bước 1: INPUT là file .pdf -> OCR ra .md + .jsonl cùng thư mục
    Bước 2: sửa lỗi OCR trong file .md, đổi INPUT sang file .md rồi chạy lại (không OCR lại)

Văn bản hợp nhất (VBHN): script tự đọc ngày hiệu lực ở phần đầu văn bản và ở chú thích cuối trang.
Trong file .md, số mũ chú thích được viết thành [^3], dòng chú thích thành "[^3]: Khoản này được sửa đổi...".
Khi soát .md: số mũ OCR đọc sai ("thời hạn 3", "hạn?") thì sửa tay thành [^3].

VLM qua API (--engine vlm), cần thêm: pip install huggingface_hub   (đã có nếu chạy được hoi_dap_groq.py)
    Key ghi trong file .env cạnh script (như hoi_dap_groq.py / hoi_dap_hf.py):
        VLM_PROVIDER=groq      (mặc định) dùng GROQ_API_KEY, model mặc định qwen/qwen3.8-27b
        VLM_PROVIDER=hf        dùng HF_TOKEN, model mặc định Qwen/Qwen3-VL-235B-A22B-Instruct
        VLM_MODEL=...          đổi model (phải là model đọc được ảnh)
    Vẫn nên mở file .md soát lại trước khi chạy bước 2: model có thể đọc sai hoặc bỏ sót chữ.
"""
import argparse
import base64
import io
import json
import os
import sys
import re
import time
import unicodedata
from pathlib import Path

# ===== CẤU HÌNH =====
INPUT =r""# .pdf để OCR, hoặc .md đã sửa lỗi
TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # để "" nếu tesseract đã có trong PATH
META = {
    "van_ban": "Nghị định quy định xử phạt vi phạm hành chính trong lĩnh vực lao động, bảo hiểm xã hội, người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng",
    "so_hieu": "283/2026/NĐ-CP",
    "ngay_hieu_luc": "2026-09-10",  # VBHN: tự lấy từ phần đầu văn bản, giá trị này chỉ dùng khi không đọc được
}
# Văn bản sửa đổi, bổ sung (tên có "sửa đổi"/"bổ sung"): tự tách theo từng mục "1. Sửa đổi..." thay vì theo Điều
LANG = "vie"
DPI = 300
ENGINE = "ocr"  # "ocr" = Tesseract trên máy, "vlm" = gửi ảnh trang lên API model đọc ảnh (xem đầu file)
VLM_DPI = 200  # ảnh gửi API: 200 dpi đủ nét cho model, file nhỏ hơn 300 dpi
# ====================

# OCR hay đọc sai số La Mã của Chương ("III" -> "THHI", "Il") và "Chương" -> "Chuong"
CHUONG = re.compile(r"^Ch[ưu]ơng\s+([IVXLCTHl1]+|\d+)\b\.?\s*(.*)$")
ROMAN = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")


def roman(n):
    out = ""
    for v, r in [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                 (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        while n >= v:
            out, n = out + r, n - v
    return out


def from_roman(s):
    if s.isdigit():
        return int(s)
    if not s or not ROMAN.fullmatch(s):
        return None
    vals, n = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}, 0
    for a, b in zip(s, s[1:] + " "):
        n += -vals[a] if b != " " and vals[a] < vals[b] else vals[a]
    return n
# shortcut: chỉ nhận "Điều N." ở đầu dòng; dòng bị ngắt giữa câu mà vô tình bắt đầu bằng "Điều 5." sẽ bị lọc nhờ kiểm tra số tăng dần.
# OCR hay đọc "Điều" thành "Diều"/"Điêu"/"Điểu", số 1 thành l/I, 0 thành O, và làm mất dấu "." sau số
DIEU = re.compile(r"^[ĐD]\s?i[ềêeếệểễèé]u\s+([\dlIO]*\d[\dlIO]*)([a-zđ]?)\s*(\.?)\s*(.*)$")
NUM_FIX = str.maketrans("lIO", "110")
KHOAN_DIEM = re.compile(r"^(\d+\.|[a-zđ]\))\s")
PAGE = re.compile(r"^<!-- page (\d+) -->$")
# Mục sửa đổi trong luật sửa đổi: "1. Sửa đổi, bổ sung khoản 2 Điều 5 như sau:", "3. Bãi bỏ Điều 7."
MUC_SUA = re.compile(r"^(\d+)\.\s*(Sửa đổi|Bổ sung|Bãi bỏ|Thay thế|Thay cụm từ|Thay từ|Đổi tên)\b")
VI_TRI = re.compile(r"(?:(?:điểm\s+\w+|khoản\s+\d+)[\s,]+(?:của\s+)?)*Điều\s+\d+[a-z]?", re.I)
VB_GOC = re.compile(r"(?:của|tại)\s+((?:Bộ luật|Luật|Nghị định|Thông tư)\b.*)")
# Văn bản hợp nhất (VBHN): ngày hiệu lực nằm ở phần đầu văn bản và ở chú thích cuối trang
SO_HIEU = re.compile(r"số\s+(\d+/\d{4}/[A-ZĐ0-9-]+)")
NGAY_HL = re.compile(r"có hiệu lực\D{0,25}?ngày (\d{1,2}) tháng (\d{1,2}) năm (\d{4})")  # \D{0,25}: OCR hay đọc "kể" thành "kề"
HL_DAU = re.compile(SO_HIEU.pattern + r".{0,250}?" + NGAY_HL.pattern, re.S)
LOAI = re.compile(r"được\s+(sửa đổi|bổ sung|bãi bỏ|thay thế|thay|đổi tên)")
# Dòng chú thích do OCR: "3 Khoản này được sửa đổi ... theo quy định tại ... số 71/2025/QH15", hoặc
# chú thích 1 "Luật ... có căn cứ ban hành như sau". Số chú thích OCR hay đọc sai ("*", "?") nên chấp nhận mọi ký tự
FN_LINE = re.compile(
    r"^(\S{0,3}?)\s*((?:(?:(?:Điều|Khoản|Điểm|Chương|Mục|Tên)\b.{0,20}?này|Cụm từ|Từ)\b.{0,150}?" + LOAI.pattern
    + r"|(?:Bộ luật|Luật|Nghị định)\b.{0,120}?căn cứ ban hành).*)$"
)
# Số mũ dính sau chữ: OCR ra chữ số ("hạn3") hoặc ký tự rác ("động!", "số?", "tử”")
FN_MARK = re.compile(r"(?:(?<=[a-zà-ỹđ.)])\d{1,3}|(?<=\w)[?!*°”`’^]|(?<=[\w.;:,])\s[*°”`’^])(?=[\s.,;:]|$)")
FN_REF = re.compile(r"\[\^(\d+)\]")
FN_DEF = re.compile(r"^\[\^(\d+)\]:\s*(.*)$")
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def clean(line):
    line = unicodedata.normalize("NFC", line).strip().translate(SUP)
    return line.replace("Ð", "Đ")  # OCR hay nhầm Ð (eth) với Đ


def iso(m):
    return f"{m[-1]}-{int(m[-2]):02d}-{int(m[-3]):02d}"  # (ngày, tháng, năm) -> YYYY-MM-DD


def ocr_to_md(pdf_path, lang, dpi, tesseract_cmd):
    import fitz
    import pytesseract
    from PIL import Image

    for cand in (tesseract_cmd, Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Tesseract-OCR/tesseract.exe"):
        if cand and Path(cand).is_file():  # không có file này thì dùng tesseract trong PATH
            pytesseract.pytesseract.tesseract_cmd = str(cand)
            break
    out, fn_no, chap = [], 0, 0
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            text = pytesseract.image_to_string(img, lang=lang)
            lines = [clean(l) for l in text.splitlines()]
            lines = [l for l in lines if l and not l.isdigit()]  # bỏ số trang
            # Chú thích nằm cuối trang: từ dòng chú thích đầu tiên trở xuống đều là chú thích
            k = next((n for n, l in enumerate(lines) if FN_LINE.match(l)), len(lines))
            notes = []
            for l in lines[k:]:
                if m := FN_LINE.match(l):
                    # chú thích đánh số liên tục cả văn bản: dùng số OCR nếu hợp lý, không thì lấy số trước + 1
                    d = m.group(1)
                    fn_no = int(d) if d.isdigit() and int(d) > fn_no else fn_no + 1
                    notes.append([fn_no, m.group(2)])
                else:
                    notes[-1][1] += " " + l
            lines = lines[:k]
            # Số mũ ghép theo thứ tự với chú thích của trang, chỉ khi số lượng khớp (bỏ qua ” đóng ngoặc kép thật)
            found = [(n, m) for n, l in enumerate(lines) for m in FN_MARK.finditer(l)
                     if not (m.group() == "”" and l[:m.start()].count("“") > l[:m.start()].count("”"))]
            if len(found) == len(notes):
                for (n, m), (no, _) in reversed(list(zip(found, notes))):
                    lines[n] = lines[n][: m.start()] + f"[^{no}]" + lines[n][m.end():]
            elif notes:
                print(f"  Trang {i}: {len(notes)} chú thích nhưng thấy {len(found)} số mũ -> tự thêm [^n] trong file .md")
            out.append(f"<!-- page {i} -->")
            j = 0
            while j < len(lines):
                l = lines[j]
                if c := CHUONG.match(l):
                    n = from_roman(c.group(1))
                    if n != chap + 1:
                        print(f"  Trang {i}: '{l}' -> sửa thành Chương {roman(chap + 1)} (kiểm tra lại trong .md)")
                        n = chap + 1
                    chap = n
                    l = f"Chương {roman(n)}" + (f". {c.group(2)}" if c.group(2) else "")
                    # Tên chương thường nằm ở dòng IN HOA ngay sau "Chương I"
                    if not c.group(2) and j + 1 < len(lines) and lines[j + 1].isupper():
                        l += ". " + lines[j + 1]
                        j += 1
                    out.append(f"\n## {l}\n")
                elif (d := DIEU.match(l)) and d.group(3):
                    out.append(f"\n### {l}\n")
                else:
                    out.append(l)
                j += 1
            out += [""] + [f"[^{n}]: {t}" for n, t in notes]
            print(f"OCR trang {i}/{len(doc)}")
    return "\n".join(out) + "\n"


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx_text(el, num={}):
    """Chữ của một đoạn/ô bảng Word, giữ chỗ số mũ chú thích thành [^id]."""
    out = []
    for n in el.iter(W + "t", W + "tab", W + "br", W + "footnoteReference"):
        tag = n.tag[len(W):]
        if tag == "t":
            out.append(n.text or "")
        elif tag == "footnoteReference":
            out.append(f"[^{num.get(n.get(W + 'id'), n.get(W + 'id'))}]")
        else:
            out.append("\t" if tag == "tab" else "\n")
    return "".join(out)


def docx_to_md(path):
    import docx  # pip install python-docx (chunk_luat.py cũng dùng)
    from lxml import etree  # đi kèm python-docx

    if path.suffix.lower() == ".doc":
        # .doc đời cũ: nhờ LibreOffice đổi sang .docx (cùng thư mục), không có thì mở Word -> Save As .docx
        import shutil
        import subprocess
        soffice = shutil.which("soffice") or next(
            (p for p in [r"C:\Program Files\LibreOffice\program\soffice.exe"] if Path(p).exists()), None)
        if not soffice:
            raise SystemExit("File .doc cần LibreOffice để đọc. Hoặc mở bằng Word -> Save As -> .docx rồi chạy lại với file .docx")
        import tempfile
        tmp = Path(tempfile.mkdtemp())  # đổi vào thư mục tạm để không ghi đè .docx cùng tên của bạn
        subprocess.run([soffice, "--headless", "--convert-to", "docx", "--outdir", str(tmp), str(path)], check=True)
        path = tmp / (path.stem + ".docx")
        if not path.exists():
            raise SystemExit("LibreOffice không đổi được file .doc. Mở bằng Word -> Save As -> .docx rồi chạy lại")
    d = docx.Document(str(path))
    # Chú thích Word đánh số theo thứ tự xuất hiện, còn id trong file có thể khác (vd. sau khi đổi từ .doc)
    notes, num = [], {}
    fn = next((p for p in d.part.package.iter_parts() if p.partname.endswith("/footnotes.xml")), None)
    if fn is not None:
        for f in etree.fromstring(fn.blob).iter(W + "footnote"):
            if f.get(W + "type") in (None, "normal"):  # bỏ separator/continuationSeparator (đường kẻ phân cách)
                num[f.get(W + "id")] = str(len(num) + 1)
                t = " ".join(" ".join(docx_text(p).split()) for p in f.iter(W + "p")).strip()
                notes.append(f"[^{num[f.get(W + 'id')]}]: {t}")
    lines = []
    for el in d.element.body:
        if el.tag == W + "p":
            lines += docx_text(el, num).split("\n")
        elif el.tag == W + "tbl":
            # shortcut: bảng lồng trong bảng bị dàn phẳng vào ô cha; gặp thì soát tay trong .md
            for r, tr in enumerate(el.iter(W + "tr")):
                cells = [" ".join(docx_text(tc, num).split()) for tc in tr.iter(W + "tc")]
                lines.append("| " + " | ".join(cells) + " |")
                if r == 0:
                    lines.append("|" + "---|" * len(cells))
    lines = [l for l in map(clean, lines) if l]
    out, j = ["<!-- page 1 -->"], 0  # Word không có số trang cố định: mọi Điều ghi trang 1
    while j < len(lines):
        l = lines[j]
        if CHUONG.match(l):
            # Tên chương thường nằm ở dòng IN HOA ngay sau "Chương I"
            if j + 1 < len(lines) and lines[j + 1].isupper() and not l.rstrip(".").split(maxsplit=2)[2:]:
                l, j = f"{l.rstrip('.')}. {lines[j + 1]}", j + 1
            out.append(f"\n## {l}\n")
        elif (m := DIEU.match(l)) and m.group(3):
            out.append(f"\n### {l}\n")
        else:
            out.append(l)
        j += 1
    return "\n".join(out + [""] + notes) + "\n"


VLM_PROMPT = """Đây là ảnh một trang văn bản pháp luật Việt Nam. Chép lại CHÍNH XÁC toàn bộ chữ trên trang thành Markdown, \
không tóm tắt, không sửa câu chữ, không thêm lời bình. Quy tắc:
- Dòng "Chương ..." viết thành "## Chương <số La Mã>. <TÊN CHƯƠNG>" (gộp tên chương ở dòng dưới vào cùng dòng).
- Dòng "Mục ..." viết thành "## Mục <số>. <tên>".
- Tiêu đề Điều viết thành "### Điều <số>. <tên điều>" (luôn có dấu chấm sau số).
- Mỗi khoản ("1.", "2.") và mỗi điểm ("a)", "b)") bắt đầu một dòng mới; một đoạn văn viết liền trên một dòng.
- Bảng chép thành bảng Markdown (| ... |), giữ đủ hàng, cột.
- Số mũ chú thích viết thành [^số] đúng số in trên trang; chú thích cuối trang viết ở cuối thành "[^số]: <nội dung>".
- Bỏ số trang, tiêu đề lặp đầu/cuối trang, con dấu, chữ ký.
Chỉ trả về Markdown, không bọc trong ```."""


def vlm_client():
    from huggingface_hub import InferenceClient  # cùng thư viện hoi_dap_groq.py / hoi_dap_hf.py đang dùng
    from truy_van import env_help  # import truy_van là nạp .env cạnh script

    provider = os.environ.get("VLM_PROVIDER", "groq").lower()
    if provider == "groq":
        key, model = "GROQ_API_KEY", "qwen/qwen3.8-27b"  # theo console.groq.com/docs/vision (12/2026)
        make = lambda k: InferenceClient(base_url="https://api.groq.com/openai/v1", api_key=k)
    elif provider == "hf":
        key, model = "HF_TOKEN", "Qwen/Qwen3-VL-235B-A22B-Instruct"
        make = lambda k: InferenceClient(provider="auto", api_key=k)
    else:
        raise SystemExit(f"VLM_PROVIDER={provider} không hỗ trợ, dùng groq hoặc hf")
    if not os.environ.get(key):
        raise SystemExit(f"Chưa có {key} cho --engine vlm. " + env_help(key))
    return make(os.environ[key]), os.environ.get("VLM_MODEL", model)


def vlm_page(client, model, img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    for attempt in range(4):
        try:
            r = client.chat.completions.create(model=model, max_tokens=8192, temperature=0, messages=[
                {"role": "user", "content": [{"type": "text", "text": VLM_PROMPT},
                                             {"type": "image_url", "image_url": {"url": url}}]}])
            break
        except Exception as e:  # thường là 429 (vượt hạn mức/phút) hoặc lỗi mạng: đợi rồi thử lại
            if attempt == 3:
                raise
            print(f"  Lỗi API ({e}), thử lại sau {20 * (attempt + 1)} giây...")
            time.sleep(20 * (attempt + 1))
    text = r.choices[0].message.content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # Qwen có thể trả phần "suy nghĩ"
    return re.sub(r"^```(?:markdown|md)?\s*|\s*```$", "", text.strip())


def vlm_to_md(pdf_path, dpi):
    """Giống ocr_to_md nhưng model đọc ảnh trả thẳng Markdown, nên không cần sửa lỗi OCR bằng regex."""
    import fitz
    from PIL import Image

    client, model = vlm_client()
    print(f"VLM: {model}")
    out = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, 1):
            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            body, notes = [], []
            for l in vlm_page(client, model, img).splitlines():
                l = clean(l)
                if (h := re.match(r"^(#{2,3})\s*(.*)$", l)) and (CHUONG.match(h[2]) or DIEU.match(h[2]) or h[2].startswith("Mục")):
                    body.append(f"\n{h[1]} {h[2]}\n")  # dòng trống quanh tiêu đề như ocr_to_md
                elif FN_DEF.match(l):
                    notes.append(l)
                elif l:
                    body.append(l)
            out += [f"<!-- page {i} -->", *body, "", *notes]
            print(f"VLM trang {i}/{len(doc)}")
    return "\n".join(out) + "\n"


def md_to_articles(md, meta, sua_doi=False):
    articles, cur, page, chuong, last, vb_goc, notes, used = [], None, 1, "", (0, ""), "", {}, set()
    # Phần đầu VBHN: "Bộ luật ... số 45/2019/QH14 ..., có hiệu lực kể từ ngày ..., được sửa đổi, bổ sung bởi: 1. Luật ... số ..."
    m = re.search(r"^#*\s*Điều\s+1\s*\.", md, re.M)
    head = " ".join(l for l in md[: m.start() if m else 0].splitlines() if not l.startswith("[^"))
    hl = {}
    for so, *ngay in HL_DAU.findall(head):
        hl.setdefault(so, iso(ngay))
    # tra theo "số/năm" vì OCR hay đọc sai phần đuôi ("QH15" -> "QHI15")
    so_nam = lambda so: "/".join(so.split("/")[:2])
    hl_so_nam = {so_nam(k): v for k, v in hl.items()}
    goc = hl.get(meta["so_hieu"]) or meta["ngay_hieu_luc"]
    if hl:
        print("Ngày hiệu lực đọc từ phần đầu văn bản:", hl)

    def flush():
        if cur:
            cur["noi_dung"] = "\n".join(cur.pop("_lines")).strip()
            if "loai_thay_doi" in cur:
                # shortcut: chỉ lấy vị trí đầu tiên ("Bãi bỏ khoản 3 và khoản 4 Điều 7" -> "khoản 4 Điều 7"); đủ để lọc theo Điều
                vt = VI_TRI.search(cur["noi_dung"].split("\n")[0])
                cur["vi_tri_bi_sua"] = vt.group(0) if vt else ""
            articles.append(cur)

    for raw in md.splitlines():
        line = clean(raw.lstrip("#"))
        if m := PAGE.match(raw.strip()):
            page = int(m.group(1))
            continue
        if m := FN_DEF.match(line):
            notes[m.group(1)] = m.group(2)
            continue
        refs = FN_REF.findall(line)
        line = FN_REF.sub("", line).strip()
        if not line:
            continue
        if CHUONG.match(line):
            flush()
            cur, chuong = None, line
            continue
        m = DIEU.match(line)
        # Luật sửa đổi trích nguyên văn "Điều 10a. ..." của luật gốc; nếu OCR mất dấu ngoặc kép,
        # chỉ nhận Điều kế tiếp đúng thứ tự (1, 2, 3...) là Điều của chính văn bản này
        key = m and (int(m.group(1).translate(NUM_FIX)), m.group(2))  # (10, "a") để Điều 10a đứng sau Điều 10
        ke_tiep = key == (last[0] + 1, "")
        # Thiếu dấu "." chỉ nhận khi đúng Điều kế tiếp, tránh nhầm dòng bị ngắt kiểu "Điều 25 của Luật này..."
        if m and (ke_tiep if sua_doi or not m.group(3) else key > last):
            flush()
            last, vb_goc = key, ""
            cur = {
                "id": f"{meta['so_hieu']}_D{key[0]}{key[1]}",
                **meta,
                "chuong": chuong,
                "dieu": f"{key[0]}{key[1]}",
                "tieu_de": f"Điều {key[0]}{key[1]}. {m.group(4)}",  # viết lại cho chuẩn dù OCR ra "Diều l1"
                "trang": page,
                "_lines": [],
                "_fn": refs,
            }
            continue
        if cur is None:
            used.update(refs)  # chú thích của phần đầu văn bản, không thuộc Điều nào
            continue  # phần đầu văn bản (quốc hiệu, căn cứ ban hành...) trước Điều 1
        cur.setdefault("_fn", []).extend(refs)
        if sua_doi and (s := MUC_SUA.match(line)):
            if "loai_thay_doi" in cur:
                flush()
            else:
                # Chữ trước mục đầu tiên chỉ là tên Điều (có thể bị ngắt dòng): lấy tên luật gốc rồi bỏ
                vb = VB_GOC.search(" ".join([cur["tieu_de"], *cur["_lines"]])) or VB_GOC.search(meta["van_ban"])
                vb_goc = vb.group(1).strip() if vb else ""
            base = {k: cur[k] for k in ("chuong", "dieu", "tieu_de")}
            cur = {
                "id": f"{meta['so_hieu']}_D{last[0]}_K{s.group(1)}",
                **meta,
                **base,
                "van_ban_goc": vb_goc,
                "loai_thay_doi": s.group(2).lower(),
                "trang": page,
                "_lines": [],
            }
        body = cur["_lines"]
        # Khoản/điểm bắt đầu dòng mới; dòng bị OCR ngắt giữa câu thì nối lại. Dòng bảng Markdown (| ... |) giữ nguyên
        if body and not KHOAN_DIEM.match(line) and not line.startswith("|") and not body[-1].startswith("|"):
            body[-1] += " " + line
        else:
            body.append(line)
    flush()

    # Gắn chú thích sau cùng, vì chú thích nằm cuối trang, sau phần nội dung Điều
    for a in articles:
        a["sua_doi_boi"] = []
        for n in a.pop("_fn", []):
            used.add(n)
            t = notes.get(n, "")
            so, ngay = SO_HIEU.search(t), NGAY_HL.search(t)
            so = so.group(1) if so else ""
            loai = LOAI.search(t)
            a["sua_doi_boi"].append({
                "chu_thich": n,
                "loai": loai.group(1) if loai else "",
                "van_ban": so,
                "ngay_hieu_luc": iso(ngay.groups()) if ngay else hl_so_nam.get(so_nam(so), ""),
                "noi_dung": t,
            })
        # Ngày hiệu lực của nội dung hiện tại = lần sửa đổi muộn nhất (hoặc ngày của luật gốc)
        # shortcut: tính theo cả Điều; Điều có nhiều khoản sửa ở các ngày khác nhau thì lấy ngày muộn nhất, tách chunk theo Khoản nếu cần chính xác hơn
        a["ngay_hieu_luc"] = max([goc, *(x["ngay_hieu_luc"] for x in a["sua_doi_boi"])])
        bai_bo = any(x["loai"] == "bãi bỏ" and x["noi_dung"].startswith("Điều này") for x in a["sua_doi_boi"])
        a["tinh_trang"] = "Đã bãi bỏ" if bai_bo else "Còn hiệu lực"
    for n in sorted(set(notes) - used, key=int):
        print(f"Chú thích [^{n}] không gắn được vào Điều nào: {notes[n][:80]}...")
    for a in articles:
        for x in a["sua_doi_boi"]:
            if not x["noi_dung"]:
                print(f"CẢNH BÁO: Điều {a['dieu']} có [^{x['chu_thich']}] nhưng thiếu dòng chú thích")
            elif not x["ngay_hieu_luc"]:
                print(f"CẢNH BÁO: chú thích [^{x['chu_thich']}] không tìm được ngày hiệu lực")
    return articles


def ask_meta(md):
    """Gợi ý số hiệu = số hiệu đầu tiên ở phần đầu văn bản (VBHN: số của luật gốc), rồi hỏi lại."""
    meta = dict(META)
    so = SO_HIEU.search(md[:3000])
    if so:
        meta["so_hieu"] = so.group(1)
    print("\nKiểm tra thông tin văn bản (Enter = giữ nguyên):")
    for k, label in [("van_ban", "Tên văn bản"), ("so_hieu", "Số hiệu"), ("ngay_hieu_luc", "Ngày hiệu lực YYYY-MM-DD")]:
        v = input(f"  {label} [{meta[k]}]: ").strip()
        if v:
            meta[k] = v
    return meta


def main():
    ap = argparse.ArgumentParser(description="PDF luật -> .md -> .jsonl mỗi dòng một Điều")
    ap.add_argument("file", nargs="?", help="file .pdf, .docx/.doc, hoặc .md đã sửa lỗi")
    ap.add_argument("--engine", choices=["ocr", "vlm"], default=ENGINE,
                    help="ocr = Tesseract trên máy (mặc định), vlm = model đọc ảnh qua API")
    args = ap.parse_args()
    arg = args.file or input(f"Dán đường dẫn file PDF/Word/.md [{INPUT}]: ").strip()
    src = Path(arg.strip().strip('"').strip("'") or INPUT)
    if not src.exists():
        raise SystemExit(f"Không tìm thấy file: {src} — sửa INPUT ở đầu script")
    md_path = src.with_suffix(".md")
    if src.suffix.lower() == ".pdf":
        if md_path.exists():
            # tránh ghi đè file .md bạn đã mất công sửa lỗi
            raise SystemExit(f"{md_path} đã tồn tại. Đổi INPUT sang file .md, hoặc xoá/đổi tên nó nếu muốn OCR lại.")
        md = vlm_to_md(src, VLM_DPI) if args.engine == "vlm" else ocr_to_md(src, LANG, DPI, TESSERACT)
        md_path.write_text(md, encoding="utf-8")
        print(f"Đã ghi {md_path} — mở ra soát lỗi ({args.engine})")
    elif src.suffix.lower() in (".docx", ".doc"):
        if md_path.exists():
            raise SystemExit(f"{md_path} đã tồn tại. Đổi INPUT sang file .md, hoặc xoá/đổi tên nó nếu muốn đọc lại file Word.")
        md_path.write_text(docx_to_md(src), encoding="utf-8")
        print(f"Đã ghi {md_path} (đọc thẳng từ Word, không OCR)")
    md = md_path.read_text(encoding="utf-8")
    meta = ask_meta(md)
    sua_doi = "sửa đổi" in meta["van_ban"].lower() or "bổ sung" in meta["van_ban"].lower()
    articles = md_to_articles(md, meta, sua_doi)

    jsonl = src.with_suffix(".jsonl")
    with jsonl.open("w", encoding="utf-8") as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")
    print(f"Đã ghi {len(articles)} chunk vào {jsonl}" + (" (chế độ văn bản sửa đổi)" if sua_doi else ""))
    # Điều bị thiếu số thường do OCR đọc sai chữ "Điều" -> sửa trong .md rồi chạy lại
    nums = [int(re.match(r"\d+", x["dieu"])[0]) for x in articles]
    missing = sorted(set(range(1, max(nums, default=0) + 1)) - set(nums))
    if missing:
        print(f"CẢNH BÁO: không tìm thấy Điều {missing}")
        # Điều bị thiếu thường bị gộp vào Điều ngay trước nó: chỉ ra đoạn nghi là tiêu đề để sửa trong .md
        for n in missing:
            prev = max(((k, a) for k, a in zip(nums, articles) if k < n), key=lambda t: t[0], default=(0, None))[1]
            # tìm chỗ trông giống tiêu đề ("Điểu ló. Quyền của...") vì số có thể bị OCR đọc thành chữ
            h = prev and re.search(r"[ĐD]\S{1,4}\s+\S{1,4}\s*\.\s+[A-ZĐ]\S*(?:\s+\S+){0,4}", prev["noi_dung"])
            where = (f'có thể nằm trong Điều {prev["dieu"]} (trang {prev["trang"]}): "{h.group(0)}"' if h
                     else f'tìm quanh Điều {prev["dieu"]}' if prev else "tìm ở đầu văn bản")
            print(f"  Điều {n}: {where}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows chuyển hướng output mặc định cp1252
    main()