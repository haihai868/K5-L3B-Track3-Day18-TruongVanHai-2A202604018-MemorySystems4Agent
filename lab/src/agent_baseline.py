from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline behavior with within-session memory only."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        reply_text = self._generate_thread_reply(session.messages, message)
        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _generate_thread_reply(self, messages: list[dict[str, str]], message: str) -> str:
        low = message.casefold()
        is_query = "?" in message or any(
            cue in low
            for cue in (
                "nhắc lại",
                "tên gì",
                "ở đâu",
                "làm nghề gì",
                "là gì",
                "nuôi con gì",
                "tóm tắt",
                "là ai",
            )
        )
        if not is_query:
            return "Mình đã ghi nhận thông tin bạn vừa chia sẻ trong phiên hiện tại."

        thread_facts: dict[str, str] = {}
        for msg in messages[:-1]:
            if msg.get("role") == "user":
                thread_facts.update(extract_profile_updates(msg.get("content", "")))

        if not thread_facts:
            return "Mình chưa có thông tin đó trong phiên hiện tại."

        parts: list[str] = []
        if any(k in low for k in ("tên", "là ai", "tóm tắt")) and "name" in thread_facts:
            parts.append(f"Tên: {thread_facts['name']}")
        if any(k in low for k in ("ở đâu", "nơi ở", "sống ở", "còn ở")) and "location" in thread_facts:
            parts.append(f"Nơi ở: {thread_facts['location']}")
        if any(k in low for k in ("nghề", "công việc", "tóm tắt")) and "profession" in thread_facts:
            parts.append(f"Nghề nghiệp: {thread_facts['profession']}")
        if any(k in low for k in ("style", "kiểu trả lời", "trả lời")) and "response_style" in thread_facts:
            parts.append(f"Style trả lời: {thread_facts['response_style']}")
        if any(k in low for k in ("đồ uống", "uống")) and "favorite_drink" in thread_facts:
            parts.append(f"Đồ uống yêu thích: {thread_facts['favorite_drink']}")
        if any(k in low for k in ("món ăn", "ăn")) and "favorite_food" in thread_facts:
            parts.append(f"Món ăn yêu thích: {thread_facts['favorite_food']}")
        if any(k in low for k in ("nuôi", "thú cưng", "con gì")) and "pet" in thread_facts:
            parts.append(f"Thú cưng: {thread_facts['pet']}")
        if any(k in low for k in ("quan tâm", "kỹ thuật", "tóm tắt")) and "interests" in thread_facts:
            parts.append(f"Mối quan tâm: {thread_facts['interests']}")

        if not parts:
            return "Mình chưa có thông tin đó trong phiên hiện tại."
        return "; ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
