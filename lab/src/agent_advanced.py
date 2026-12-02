from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with within-session, persistent User.md, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path using persistent User.md + compact memory."""

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        reply_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", reply_text)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate the context carried into one turn: User.md + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile_text)
        total += estimate_tokens(str(ctx["summary"]))
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted memory."""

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
                "đâu mới là",
            )
        )

        if not is_query:
            return "Mình đã ghi nhận và cập nhật thông tin ổn định vào hồ sơ của bạn."

        facts = self.profile_store.read_facts(user_id)
        if not facts:
            return "Mình chưa có thông tin hồ sơ của bạn."

        parts: list[str] = []
        if any(k in low for k in ("tên", "là ai", "tóm tắt")) and "name" in facts:
            parts.append(f"Tên: {facts['name']}")
        if any(k in low for k in ("ở đâu", "nơi ở", "sống ở", "đang sống", "nơi mình", "còn ở", "địa điểm")) and "location" in facts:
            parts.append(f"Nơi ở hiện tại: {facts['location']}")
        if any(k in low for k in ("nghề", "công việc", "tóm tắt")) and "profession" in facts:
            parts.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
        if any(k in low for k in ("style", "kiểu trả lời", "trả lời")) and "response_style" in facts:
            parts.append(f"Style trả lời: {facts['response_style']}")
        if any(k in low for k in ("đồ uống", "uống")) and "favorite_drink" in facts:
            parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if any(k in low for k in ("món ăn", "ăn")) and "favorite_food" in facts:
            parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if any(k in low for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
            parts.append(f"Thú cưng: {facts['pet']}")
        if any(k in low for k in ("quan tâm", "kỹ thuật", "tóm tắt")) and "interests" in facts:
            parts.append(f"Mối quan tâm kỹ thuật: {facts['interests']}")

        if not parts:
            # Fallback: return all known facts concisely if question is general
            parts = [f"{k}: {v}" for k, v in facts.items()]

        return "; ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError
