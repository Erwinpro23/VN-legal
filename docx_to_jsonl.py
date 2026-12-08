"""Chuyển file Word (.docx) văn bản luật -> JSONL, mỗi dòng một Điều, kèm link tham chiếu sang luật khác.

Dùng:
    python docx_to_jsonl.py input/*.docx                 # nhiều file một lúc, ghi vào output/
    python docx_to_jsonl.py "Luật việc làm.docx" --so-hieu 74/2025/QH15 --ngay 2026-01-01
    python docx_to_jsonl.py --test                       # tự kiểm tra các bước làm sạch

Cần 2 file cùng thư mục: extract_luat.py (đọc Word, tách Điều) và extract_links.py (đọc hyperlink).
Cài: pip install python-docx

Các bước cho mỗi file:
  1. Word -> Markdown (extract_luat.docx_to_md): giữ Chương/Điều, bảng, chú thích Word.
  2. Làm sạch Markdown (hàm lam_sach): bỏ chữ rác trang web, bỏ bảng chữ ký,
     đổi chú thích kiểu thuvienphapluat ("[1]", "2[2]") về dạng [^1] để bước 4 đọc được.
  3. Tự đọc thông tin văn bản (hàm doc_thong_tin): tên, số hiệu, ngày hiệu lực. Sai thì truyền tham số để sửa.
  4. Tách từng Điều (extract_luat.md_to_articles): ra các trường id, van_ban, so_hieu, ngay_hieu_luc,
     chuong, dieu, tieu_de, trang, noi_dung, sua_doi_boi, tinh_trang.
  5. Gắn link (extract_links): mỗi Điều thêm trường tham_chieu = các link sang luật khác nằm trong Điều đó.
Ghi ra output/<tên file>.jsonl và output/md/<tên file>.md (để mở ra soát lại).
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_links as L  # noqa: E402
import extract_luat as X  # noqa: E402

RAC_WEB = "Lưu trữ"  # trang thuvienphapluat: sau dòng này là menu, tin liên quan... không phải nội dung luật
CHU_KY = re.compile(r"CHỦ TỊCH QUỐC HỘI|XÁC THỰC VĂN BẢN HỢP NHẤT|TM\. CHÍNH PHỦ|BỘ TRƯỞNG")
SO_HIEU_DAU = re.compile(r"(?:Luật|Bộ luật|Nghị định|Thông tư|Nghị quyết)?\s*[Ss]ố:\s*(\d+/\d{4}/[A-ZĐ0-9-]+)")
BAN_HANH = re.compile(r"ban hành\s+((?:Bộ luật|Luật|Nghị định|Thông tư|Nghị quyết)\s[^.\[]+?)\s*(?:\[\^\d+\]\s*)?\.")
HIEU_LUC = re.compile(r"(?:Bộ luật|Luật|Nghị định|Thông tư|Nghị quyết) này có hiệu lực(?: thi hành)?(?: kể)? từ ngày (\d{1,2}) tháng (\d{1,2}) năm (\d{4})")


def lam_sach(md):
    lines = md.split("\n")
    # 1) Bỏ chữ rác trang web ở cuối (copy từ thuvienphapluat)
    if RAC_WEB in lines:
        lines = lines[:lines.index(RAC_WEB)]
    # 2) Bỏ bảng chữ ký ("| | CHỦ TỊCH QUỐC HỘI ... |" và dòng "|---|---|" ngay sau), để Điều cuối không dính chữ ký
    out, bo_dong_ke = [], False
    for l in lines:
        if l.startswith("|") and CHU_KY.search(l):
            bo_dong_ke = True
            continue
        if bo_dong_ke and l.startswith("|---"):
            bo_dong_ke = False
            continue
        bo_dong_ke = False
        out.append(l)
    lines = out
    # 3) Chú thích kiểu thuvienphapluat: trong bài "a)2[2]Thành", "3.3[3] Người"; cuối bài "[1] Luật...", "2 Điểm này...",
    #    "[4]4 Khoản này...". Đổi về chuẩn của extract_luat: dấu "[^2]" trong bài, dòng "[^2]: nội dung" ở cuối.
    #    Chú thích Word thật đã được docx_to_md đổi sẵn thành [^n] nên không có dạng "[1]" và bước này không chạy.
    dau = next((i for i, l in enumerate(lines) if i > 20 and l.startswith("[1] ")), None)
    if dau is not None:
        than, notes, n = lines[:dau], [], 1
        for l in lines[dau:]:
            m = re.match(r"^\[?(\d+)\]?(?:\[\d+\]|\d+)?\s+(?=\S)", l)
            if m and int(m.group(1)) == n:  # dòng mở đầu chú thích số n (đúng thứ tự 1, 2, 3...)
                notes.append(f"[^{n}]: {l[m.end():]}")
                n += 1
            elif notes and l.strip():  # chú thích dài nhiều dòng -> nối vào chú thích đang đọc
                notes[-1] += " " + l.strip()
        # "2[2]" -> "[^2] " (bỏ số lặp trước dấu ngoặc), thêm khoảng trắng để "a)[^2] Thành" vẫn nhận ra điểm a)
        than = [re.sub(r"\[\^(\d+)\]\s*", r"[^\1] ", re.sub(r"(?:(\d+)(?=\[\1\]))?\[(\d+)\]", r"[^\2]", l)) for l in than]
        lines = than + [""] + notes
    return "\n".join(lines).rstrip() + "\n"


def doc_thong_tin(md):
    """Đoán tên, số hiệu, ngày hiệu lực từ phần đầu và Điều hiệu lực thi hành."""
    dau = md[:4000]
    so = SO_HIEU_DAU.search(dau) or X.SO_HIEU.search(dau)  # VBHN: "Số: 18/VBHN-VPQH" không khớp -> lấy "Bộ luật ... số 45/2019/QH14"
    ten = BAN_HANH.search(dau)
    hl = HIEU_LUC.search(md)
    van_ban = ten.group(1).strip() if ten else ""
    if van_ban:  # "Luật an toàn, vệ sinh..." -> "Luật An toàn, vệ sinh..."
        loai = "Bộ luật" if van_ban.startswith("Bộ luật") else van_ban.split()[0]
        phan_con = van_ban[len(loai):].strip()
        van_ban = f"{loai} {phan_con[:1].upper()}{phan_con[1:]}"
    return {
        "van_ban": van_ban,
        "so_hieu": so.group(1) if so else "",
        "ngay_hieu_luc": X.iso(hl.groups()) if hl else "",
    }


def tham_chieu(docx_path):
    """Các link sang văn bản khác, nhóm theo số Điều chứa link."""
    theo_dieu = {}
    for r in L.extract(L.docx_lines(docx_path)):
        if r["dieu"] and not r["noi_bo"]:
            theo_dieu.setdefault(r["dieu"], []).append(
                {k: r[k] for k in ("khoan", "diem", "anchor", "url", "so_hieu_dich", "dieu_dich", "khoan_dich")})
    return theo_dieu


def chuyen(docx_path, out_dir, sua):
    md = lam_sach(X.docx_to_md(docx_path))
    meta = doc_thong_tin(md)
    meta.update({k: v for k, v in sua.items() if v})  # tham số dòng lệnh thắng giá trị tự đoán
    thieu = [k for k, v in meta.items() if not v]
    if thieu:
        raise SystemExit(f"{docx_path.name}: không tự đọc được {thieu}. Chạy lại với --van-ban/--so-hieu/--ngay")
    sua_doi = "sửa đổi" in meta["van_ban"].lower() or "bổ sung" in meta["van_ban"].lower()
    articles = X.md_to_articles(md, meta, sua_doi)
    links = tham_chieu(docx_path)
    for a in articles:
        a["tham_chieu"] = links.get(a["dieu"], [])
    (out_dir / "md").mkdir(parents=True, exist_ok=True)
    (out_dir / "md" / f"{docx_path.stem}.md").write_text(md, encoding="utf-8")
    return meta, articles


def dien_so_hieu(tat_ca):
    """Link chỉ ghi "Luật Việc làm" (không có số) lấy số hiệu từ link khác cùng URL, ở bất kỳ file nào trong lần chạy."""
    url_so = {}
    for articles in tat_ca.values():
        for a in articles:
            for t in a["tham_chieu"]:
                if t["so_hieu_dich"]:
                    url_so.setdefault(t["url"].split("#")[0].lower(), t["so_hieu_dich"])
    for articles in tat_ca.values():
        for a in articles:
            for t in a["tham_chieu"]:
                t["so_hieu_dich"] = t["so_hieu_dich"] or url_so.get(t["url"].split("#")[0].lower())


def main():
    ap = argparse.ArgumentParser(description="Word văn bản luật -> JSONL mỗi dòng một Điều")
    ap.add_argument("files", nargs="*", help="các file .docx")
    ap.add_argument("--out", default=str(HERE / "output"), help="thư mục ghi kết quả (mặc định output/)")
    ap.add_argument("--van-ban", help="tên văn bản, nếu tự đoán sai (chỉ dùng khi chạy 1 file)")
    ap.add_argument("--so-hieu", help="số hiệu, ví dụ 74/2025/QH15")
    ap.add_argument("--ngay", help="ngày hiệu lực YYYY-MM-DD")
    ap.add_argument("--test", action="store_true", help="tự kiểm tra rồi thoát")
    a = ap.parse_args()
    if a.test:
        return _selftest()
    files = [Path(f) for f in a.files]
    if not files:
        ap.error("chưa đưa file .docx nào")
    sua = {"van_ban": a.van_ban, "so_hieu": a.so_hieu, "ngay_hieu_luc": a.ngay}
    if len(files) > 1 and any(sua.values()):
        ap.error("--van-ban/--so-hieu/--ngay chỉ dùng khi chạy 1 file")
    out_dir = Path(a.out)
    tat_ca = {}
    for f in files:
        meta, articles = chuyen(f, out_dir, sua)
        tat_ca[f] = articles
        print(f"{f.name}: {meta['van_ban']} | {meta['so_hieu']} | hiệu lực {meta['ngay_hieu_luc']} | {len(articles)} Điều")
    dien_so_hieu(tat_ca)
    for f, articles in tat_ca.items():
        jl = out_dir / f"{f.stem}.jsonl"
        jl.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in articles), encoding="utf-8")
        print(f"  -> {jl} ({sum(len(x['tham_chieu']) for x in articles)} tham chiếu)")


def _selftest():
    md = ("x\n" * 21 + "Quốc hội ban hành Bộ luật Lao động[1].\n### Điều 1. A\na)2[2]Thành lập\n3.3[3] Người\n"
          "|  | CHỦ TỊCH QUỐC HỘI X |\n|---|---|\n[1] Luật A số 1/2025/QH15 có căn cứ\ndòng tiếp\n2 Điểm này được sửa đổi\n"
          "3[3] Khoản này được bổ sung\nLưu trữ\nFacebook\n")
    s = lam_sach(md)
    assert "a)[^2] Thành lập" in s and "3.[^3] Người" in s, s
    assert "[^1]: Luật A số 1/2025/QH15 có căn cứ dòng tiếp" in s and "[^3]: Khoản này được bổ sung" in s, s
    assert "CHỦ TỊCH" not in s and "Facebook" not in s, s
    t = doc_thong_tin("| Luật số: 74/2025/QH15 | Hà Nội |\nCăn cứ ... Nghị quyết số 203/2025/QH15;\n"
                      "Quốc hội ban hành Luật an toàn, vệ sinh lao động.\nLuật này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2026.")
    assert t == {"van_ban": "Luật An toàn, vệ sinh lao động", "so_hieu": "74/2025/QH15", "ngay_hieu_luc": "2026-01-01"}, t
    print("OK")


if __name__ == "__main__":
    main()
