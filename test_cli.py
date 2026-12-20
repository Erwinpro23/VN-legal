"""Kiểm thử CLI cho hệ thống VN-Legal RAG.

Mặc định chạy toàn bộ unit & integration test offline (mock model/Qdrant/LLM,
không cần GPU, không tải model và không tốn quota API):
    python test_cli.py
    python test_cli.py -v
    python test_cli.py -k app

Chế độ kiểm thử live (dùng Qdrant DB & model thật trên máy):
    python test_cli.py --live "thời gian thử việc tối đa"
    python test_cli.py --live "thời gian thử việc tối đa" --with-llm
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from qdrant_client import models

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as web_app
import embed_luat
import extract_luat
from memory import ConversationMemory
import search_luat
import truy_van

HAS_EXTRACT_LINKS = (ROOT / "extract_links.py").is_file()


def _make_point(pid, chunk_id, so_hieu="45/2019/QH14", dieu="25", tieu_de="Điều 25. Thời gian thử việc",
                noi_dung="Thời gian thử việc tối đa 60 ngày.", score=0.9, van_ban="Bộ luật Lao động",
                phan=1, so_phan=1, tham_chieu=None):
    payload = {
        "id": chunk_id,
        "chunk_id": chunk_id,
        "van_ban": van_ban,
        "so_hieu": so_hieu,
        "ngay_hieu_luc": "2021-01-01",
        "tinh_trang": "Còn hiệu lực",
        "chuong": "Chương III",
        "dieu": dieu,
        "tieu_de": tieu_de,
        "trang": 1,
        "noi_dung": noi_dung,
        "phan": phan,
        "so_phan": so_phan,
        "tham_chieu": tham_chieu or [],
    }
    return models.ScoredPoint(id=pid, version=0, score=score, payload=payload)


class TestEmbedLuat(unittest.TestCase):
    def test_split_text_short_and_long(self):
        self.assertEqual(embed_luat.split_text("Điều 1. Ngắn", max_chars=100), ["Điều 1. Ngắn"])
        text = "\n".join(f"Dòng số {i} nội dung luật lao động" for i in range(40))
        parts = embed_luat.split_text(text, max_chars=120, overlap=20)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p) <= 120 for p in parts))

    def test_build_points_skips_non_article_rows(self):
        rows = [
            {"dieu": "2", "url": "https://example.com"},
            {
                "id": "45/2019/QH14_D25",
                "van_ban": "Bộ luật Lao động",
                "chuong": "Chương III",
                "tieu_de": "Điều 25. Thử việc",
                "noi_dung": "1. Không quá 60 ngày.",
            },
        ]
        items = embed_luat.build_points(rows, "test.jsonl", "abc123")
        self.assertEqual(len(items), 1)
        pid, text, payload = items[0]
        self.assertTrue(pid)
        self.assertIn("Bộ luật Lao động", text)
        self.assertEqual(payload["chunk_id"], "45/2019/QH14_D25")
        self.assertEqual(payload["file"], "test.jsonl")


class TestSearchLuat(unittest.TestCase):
    def setUp(self):
        self._orig_dense = embed_luat.DENSE_ONLY

    def tearDown(self):
        embed_luat.DENSE_ONLY = self._orig_dense

    def test_dense_search_deduplicates_chunk_id(self):
        embed_luat.DENSE_ONLY = True
        p1a = _make_point("1", "45/2019/QH14_D25", phan=1, so_phan=2, score=0.95)
        p1b = _make_point("2", "45/2019/QH14_D25", phan=2, so_phan=2, score=0.91)
        p2 = _make_point("3", "45/2019/QH14_D26", dieu="26", score=0.88)

        fake_client = MagicMock()
        fake_client.query_points.return_value = SimpleNamespace(points=[p1a, p1b, p2])

        with patch.object(search_luat.E, "client", return_value=fake_client), \
             patch.object(search_luat.E, "encode", return_value=([[0.1, 0.2]], [None])):
            hits = search_luat.search("thử việc", k=5, rerank=False)

        self.assertEqual([h.payload["chunk_id"] for h in hits], ["45/2019/QH14_D25", "45/2019/QH14_D26"])
        _, kwargs = fake_client.query_points.call_args
        self.assertEqual(kwargs["using"], "dense")

    def test_hybrid_search_uses_rrf_when_dense_only_false(self):
        embed_luat.DENSE_ONLY = False
        p1 = _make_point("1", "45/2019/QH14_D25")
        sparse = models.SparseVector(indices=[1, 2], values=[0.5, 0.3])

        fake_client = MagicMock()
        fake_client.query_points.return_value = SimpleNamespace(points=[p1])

        with patch.object(search_luat.E, "client", return_value=fake_client), \
             patch.object(search_luat.E, "encode", return_value=([[0.1, 0.2]], [sparse])):
            hits = search_luat.search("thử việc", k=5, rerank=False)

        self.assertEqual(len(hits), 1)
        _, kwargs = fake_client.query_points.call_args
        self.assertIn("prefetch", kwargs)

    def test_search_calls_rerank_hits_when_enabled(self):
        embed_luat.DENSE_ONLY = True
        p1 = _make_point("1", "45/2019/QH14_D25", score=0.8)
        p2 = _make_point("2", "45/2019/QH14_D26", dieu="26", score=0.7)
        reranked = [_make_point("2", "45/2019/QH14_D26", dieu="26", score=4.2)]

        fake_client = MagicMock()
        fake_client.query_points.return_value = SimpleNamespace(points=[p1, p2])

        with patch.object(search_luat.E, "client", return_value=fake_client), \
             patch.object(search_luat.E, "encode", return_value=([[0.1, 0.2]], [None])), \
             patch.object(search_luat, "rerank_hits", return_value=reranked) as mock_rr:
            hits = search_luat.search("thử việc", k=1, rerank=True, rerank_candidates=10)

        mock_rr.assert_called_once()
        self.assertEqual(hits[0].payload["dieu"], "26")


class TestTruyVanAndMemory(unittest.TestCase):
    def test_strip_think(self):
        self.assertEqual(truy_van.strip_think("<think>suy nghĩ</think>\nKết quả"), "Kết quả")

    def test_add_refs_and_format_context(self):
        hit = _make_point(
            "1",
            "41/2024/QH15_D2",
            so_hieu="41/2024/QH15",
            dieu="2",
            van_ban="Luật Bảo hiểm xã hội",
            tieu_de="Điều 2. Đối tượng",
            noi_dung="Áp dụng theo Điều 169 của Bộ luật Lao động và Điều 5 của Luật chưa có.",
        ).payload
        ref_dieu = _make_point(
            "2",
            "45/2019/QH14_D169",
            so_hieu="45/2019/QH14",
            dieu="169",
            van_ban="Bộ luật Lao động",
            tieu_de="Điều 169. Tuổi nghỉ hưu",
            noi_dung="Tuổi nghỉ hưu theo lộ trình.",
        ).payload

        fake_db = {"bộ luật lao động": "45/2019/QH14", "luật bảo hiểm xã hội": "41/2024/QH15"}
        with patch.object(truy_van, "van_ban_trong_db", return_value=fake_db), \
             patch.object(truy_van, "fetch_dieu", return_value=ref_dieu):
            out = truy_van.add_refs([hit], max_ref=2)

        self.assertEqual(len(out), 2)
        self.assertEqual(out[1]["tham_chieu_tu"], 1)
        ctx = truy_van.format_context(out)
        self.assertIn("THAM CHIẾU (được dẫn từ [1])", ctx)
        self.assertIn("Xem thêm", ctx)

    def test_rewrite_query(self):
        self.assertEqual(truy_van.rewrite_query("  thử việc?  ", "", MagicMock(), "m"), "thử việc?")
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='"Thời gian thử việc kỹ sư?"'))]
        )
        rewritten = truy_van.rewrite_query("còn kỹ sư thì sao?", "Người dùng: thử việc", fake_client, "m")
        self.assertEqual(rewritten, "Thời gian thử việc kỹ sư?")

    def test_conversation_memory_eviction(self):
        summarizer = MagicMock(return_value="Tóm tắt cũ")
        mem = ConversationMemory(max_turns=1, summarizer=summarizer)
        mem.add_turn("Q1", "A1", session_id="s1")
        mem.add_turn("Q2", "A2", session_id="s1")
        summarizer.assert_called_once()
        hist = mem.format_history("s1")
        self.assertIn("Tóm tắt cũ", hist)
        self.assertIn("Q2", hist)
        mem.clear("s1")
        self.assertEqual(mem.format_history("s1"), "")


class TestExtractAndDocx(unittest.TestCase):
    def test_extract_md_to_articles_with_vbhn_footnotes(self):
        md = (
            "<!-- page 1 -->\n"
            "Luật số 45/2019/QH14 có hiệu lực thi hành từ ngày 01 tháng 01 năm 2021.\n"
            "## Chương I. QUY ĐỊNH CHUNG\n"
            "### Điều 1. Phạm vi điều chỉnh\n"
            "Quy định tiêu chuẩn lao động[^1].\n"
            "[^1]: Khoản này được sửa đổi theo Luật số 41/2024/QH15 có hiệu lực từ ngày 01 tháng 07 năm 2025.\n"
        )
        meta = {"van_ban": "Bộ luật Lao động", "so_hieu": "45/2019/QH14", "ngay_hieu_luc": "2021-01-01"}
        articles = extract_luat.md_to_articles(md, meta)
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0]["dieu"], "1")
        self.assertEqual(articles[0]["ngay_hieu_luc"], "2025-07-01")
        self.assertEqual(articles[0]["tinh_trang"], "Còn hiệu lực")

    @unittest.skipUnless(HAS_EXTRACT_LINKS, "Thiếu extract_links.py nên bỏ qua test docx_to_jsonl")
    def test_docx_to_jsonl_selftest(self):
        import docx_to_jsonl
        docx_to_jsonl._selftest()


class TestAppFastAPI(unittest.TestCase):
    def setUp(self):
        web_app.memory.clear("t1")
        self._orig_provider = web_app.PROVIDER_NAME
        self._orig_llm = web_app.llm
        self._orig_model = web_app.MODEL

    def tearDown(self):
        web_app.memory.clear("t1")
        web_app.PROVIDER_NAME = self._orig_provider
        web_app.llm = self._orig_llm
        web_app.MODEL = self._orig_model

    def test_create_llm_client_priority_and_missing(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "auto", "GEMINI_API_KEY": "g-key", "GROQ_API_KEY": "q-key"}, clear=False):
            prov, _, model = web_app.create_llm_client()
            self.assertEqual(prov, "Gemini")
            self.assertIn("gemini", model)

        with patch.dict(os.environ, {"LLM_PROVIDER": "auto", "GEMINI_API_KEY": "", "GROQ_API_KEY": "q-key"}, clear=False):
            prov, _, _ = web_app.create_llm_client()
            self.assertEqual(prov, "Groq")

        with patch.dict(os.environ, {"LLM_PROVIDER": "auto", "GEMINI_API_KEY": "", "GROQ_API_KEY": ""}, clear=False):
            with self.assertRaises(RuntimeError):
                web_app.create_llm_client()

    def test_ask_off_topic_and_legal_flow(self):
        self.assertTrue(web_app.embed_luat.DENSE_ONLY)
        fake_llm = MagicMock()
        web_app.PROVIDER_NAME = "Gemini"
        web_app.llm = fake_llm
        web_app.MODEL = "gemini-2.5-flash"

        def _post(path, payload):
            try:
                import httpx  # noqa: F401
                from fastapi.testclient import TestClient
                return TestClient(web_app.app).post(path, json=payload).json()
            except ImportError:
                if path == "/api/reset":
                    return web_app.reset_session(web_app.ResetReq(**payload))
                return web_app.ask(web_app.Question(**payload))

        self.assertEqual(_post("/api/ask", {"q": "   ", "session_id": "t1"})["answer"], "")
        self.assertEqual(_post("/api/ask", {"q": "/reset", "session_id": "t1"})["sources"], [])

        fake_llm.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="KHAC"))]
        )
        with patch.object(web_app, "retrieve") as mock_ret:
            res_off = _post("/api/ask", {"q": "Giá vàng hôm nay?", "session_id": "t1"})
        mock_ret.assert_not_called()
        self.assertEqual(res_off["sources"], [])
        self.assertIn("không liên quan", res_off["answer"])

        hit = _make_point("1", "45/2019/QH14_D25").payload
        fake_llm.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="LUAT"))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Tối đa 60 ngày (Điều 25, 45/2019/QH14)."))]),
        ]
        with patch.object(web_app, "retrieve", return_value=[hit]) as mock_ret:
            res_ok = _post("/api/ask", {"q": "Thử việc tối đa bao lâu?", "session_id": "t1"})

        mock_ret.assert_called_once()
        self.assertIn("60 ngày", res_ok["answer"])
        self.assertEqual(len(res_ok["sources"]), 1)
        self.assertEqual(res_ok["sources"][0]["so_hieu"], "45/2019/QH14")
        self.assertIn("Thử việc tối đa bao lâu?", web_app.memory.format_history("t1"))
        self.assertEqual(_post("/api/reset", {"session_id": "t1"})["status"], "ok")


class TestCLIEntrypoints(unittest.TestCase):
    def test_cli_help_commands(self):
        env = {**os.environ, "GROQ_API_KEY": os.environ.get("GROQ_API_KEY") or "dummy-key"}
        cmds = [
            [sys.executable, str(ROOT / "search_luat.py"), "--help"],
            [sys.executable, str(ROOT / "extract_luat.py"), "--help"],
            [sys.executable, str(ROOT / "eval_full.py"), "--help"],
            [sys.executable, str(ROOT / "hoi_dap.py"), "--help"],
        ]
        if HAS_EXTRACT_LINKS:
            cmds.append([sys.executable, str(ROOT / "docx_to_jsonl.py"), "--test"])
        for cmd in cmds:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            self.assertEqual(proc.returncode, 0, msg=f"Failed: {cmd}\nSTDERR:\n{proc.stderr}")


def run_live_smoke(question: str, with_llm: bool):
    print(f"=== LIVE SMOKE: {question!r} ===")
    embed_luat.DENSE_ONLY = True
    hits = search_luat.search(question, k=3, rerank=True)
    print(f"Search hits: {len(hits)}")
    for i, h in enumerate(hits, 1):
        pl = h.payload
        print(f"  [{i}] score={h.score:.3f} | {pl.get('so_hieu')} - {pl.get('tieu_de')}")

    ctx_hits = truy_van.retrieve(question, k=3, max_ref=2)
    print(f"Retrieve (+refs) total: {len(ctx_hits)}")

    if with_llm:
        res = web_app.ask(web_app.Question(q=question, session_id="live-cli-test"))
        print("\nAnswer:\n" + res["answer"])
        print("Sources:", len(res["sources"]))

    for c in embed_luat._clients.values():
        c.close()


def main():
    ap = argparse.ArgumentParser(description="Kiểm thử CLI cho VN-Legal RAG")
    ap.add_argument("-v", "--verbose", action="store_true", help="In chi tiết từng test case")
    ap.add_argument("-k", "--pattern", default=None, help="Lọc tên test theo chuỗi con (vd: -k app)")
    ap.add_argument("--live", metavar="QUESTION", help="Chạy smoke test thật với Qdrant DB & model trên máy")
    ap.add_argument("--with-llm", action="store_true", help="Dùng kèm --live để gọi thêm LLM (/api/ask)")
    args = ap.parse_args()

    if args.live:
        run_live_smoke(args.live, with_llm=args.with_llm)
        return

    loader = unittest.TestLoader()
    if args.pattern:
        loader.testNamePatterns = [f"*{args.pattern}*"]
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows chuyển hướng output mặc định cp1252
    main()
