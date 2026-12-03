"""Quản lý bộ nhớ hội thoại (multi-turn) theo session trong RAM.

Tách riêng thành class ConversationMemory để sau này dễ dàng thay thế
backend lưu trữ sang Redis hoặc SQLite mà không cần sửa logic RAG.
"""
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class SessionState:
    summary: str = ""
    messages: list[dict] = field(default_factory=list)


class ConversationMemory:
    """Lưu lịch sử {role, content, citations} theo session, giữ tối đa `max_turns` lượt gần nhất."""

    def __init__(
        self,
        max_turns: int = 6,
        summarizer: Callable[[str, list[dict]], str] | None = None,
    ):
        """
        Args:
            max_turns: Số lượt hỏi-đáp gần nhất giữ nguyên văn (1 lượt = 1 user + 1 assistant).
            summarizer: Hàm (old_summary, evicted_messages) -> new_summary để tóm tắt các lượt cũ.
        """
        if max_turns < 1:
            raise ValueError("max_turns phải >= 1")
        self.max_turns = max_turns
        self.summarizer = summarizer
        self._sessions: dict[str, SessionState] = {}

    def _get(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState()
        return self._sessions[session_id]

    def get_history(self, session_id: str = "default") -> dict:
        """Trả về bản sao {'summary': str, 'messages': list[dict]} của session."""
        st = self._get(session_id)
        return {"summary": st.summary, "messages": list(st.messages)}

    def add_turn(
        self,
        user_msg: str,
        assistant_msg: str,
        citations: list | None = None,
        session_id: str = "default",
    ) -> None:
        """Lưu một lượt hỏi-đáp mới; nếu vượt `max_turns` thì tóm tắt các lượt cũ."""
        st = self._get(session_id)
        st.messages.append({"role": "user", "content": user_msg, "citations": []})
        st.messages.append({"role": "assistant", "content": assistant_msg, "citations": list(citations or [])})

        max_msgs = self.max_turns * 2
        if len(st.messages) > max_msgs:
            overflow = len(st.messages) - max_msgs
            # Cắt theo cặp lượt (chẵn) để luôn giữ đúng cặp user-assistant
            if overflow % 2 == 1:
                overflow += 1
            evicted = st.messages[:overflow]
            st.messages = st.messages[overflow:]
            st.summary = self._summarize_evicted(st.summary, evicted)

    def _summarize_evicted(self, old_summary: str, evicted: list[dict]) -> str:
        if self.summarizer is not None:
            try:
                new_sum = (self.summarizer(old_summary, evicted) or "").strip()
                if new_sum:
                    return new_sum
            except Exception:
                pass
        # Fallback an toàn nếu không có LLM summarizer hoặc gọi lỗi
        parts = [old_summary] if old_summary else []
        for m in evicted:
            role = "Người dùng" if m["role"] == "user" else "Trợ lý"
            snippet = m["content"].replace("\n", " ").strip()[:160]
            parts.append(f"- {role}: {snippet}")
        return "\n".join(parts)[-1200:]

    def format_history(self, session_id: str = "default") -> str:
        """Định dạng lịch sử rút gọn (tóm tắt cũ + N lượt gần nhất) để đưa vào prompt."""
        st = self._get(session_id)
        if not st.summary and not st.messages:
            return ""
        blocks = []
        if st.summary:
            blocks.append(f"[Tóm tắt các lượt trước]\n{st.summary}")
        if st.messages:
            lines = []
            for m in st.messages:
                role = "Người dùng" if m["role"] == "user" else "Trợ lý"
                lines.append(f"{role}: {m['content']}")
            blocks.append("[Các lượt gần đây]\n" + "\n".join(lines))
        return "\n\n".join(blocks)

    def clear(self, session_id: str = "default") -> None:
        """Xóa toàn bộ memory của session."""
        self._sessions.pop(session_id, None)
