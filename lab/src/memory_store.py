from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_QUESTION_START = re.compile(
    r"^(?:bạn có biết|mình có |mình tên gì|hiện tại mình|đồ uống|món ăn|nhắc lại|thử nhớ|"
    r"nếu phải chọn|tóm tắt ngắn|sang thread mới|nếu ai đó nhắc)",
    re.IGNORECASE,
)

_LOCATION_NOISE = (
    "chỉ là nơi đi họp",
    "đi họp",
    "bay ra họp",
    "không sống ở đó",
    "như ví dụ cũ",
    "đừng lấy nó làm nơi ở",
)

_LOCATION_NEGATION_RE = re.compile(
    r"(?:không còn ở|không sống ở|từ\s+|trước đó có nhắc\s+|nhắc lại\s+)$",
    re.IGNORECASE,
)

_PROFESSION_NOISE = (
    "chỉ là câu đùa",
    "đùa với đồng nghiệp",
    "đừng nói backend engineer nữa",
    "thông tin cũ",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from character length."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        cleaned = (user_id or "").strip()
        if not cleaned or ".." in cleaned or not _SAFE_USER_ID.match(cleaned):
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        root = self.root_dir.resolve()
        candidate = (root / cleaned / "User.md").resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"User path escapes root_dir: {user_id!r}")
        return self.root_dir / cleaned / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def read_facts(self, user_id: str) -> dict[str, str]:
        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("- "):
                continue
            body = stripped[2:]
            if ":" not in body:
                continue
            key, value = body.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key and value:
                facts[key] = value
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        if not updates:
            return None
        facts = self.read_facts(user_id)
        changed = False
        for key, value in updates.items():
            clean_val = normalize_text(value)
            if not clean_val:
                continue
            if facts.get(key) != clean_val:
                facts[key] = clean_val
                changed = True
        if not changed and self.path_for(user_id).exists():
            return self.path_for(user_id)
        lines = [f"# User Profile: {user_id}", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts] + [
            k for k in facts if k not in PROFILE_FIELDS
        ]
        for key in ordered_keys:
            lines.append(f"- {key}: {facts[key]}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if s.endswith("?"):
        return True
    low = s.casefold()
    if any(q in low for q in ("là gì", "ở đâu", "tên gì", "con gì", "như thế nào")):
        if not any(c in low for c in ("hiện tại là", "yêu thích là", "tên là")):
            return True
    if _QUESTION_START.match(low) and any(
        q in low for q in ("gì", "đâu", "không", "như thế nào", "là ai")
    ):
        return True
    return False


def _clean_phrase(text: str) -> str:
    cleaned = normalize_text(text)
    cleaned = cleaned.strip(" .,;:\"'()[]{}")
    return cleaned


def _extract_location(sentence: str) -> str | None:
    low = sentence.casefold()
    if any(noise in low for noise in _LOCATION_NOISE):
        return None
    locations = find_known_locations(sentence)
    if not locations:
        return None
    has_location_cue = any(
        cue in low
        for cue in (
            "sống ở",
            "đang ở",
            "hiện ở",
            "mình ở",
            "nơi ở",
            "chuyển sang",
            "làm việc ở",
            "cập nhật từ",
            "vẫn ở",
        )
    )
    if not has_location_cue:
        return None

    # Filter out locations directly preceded by negation/old-value markers
    positive: list[tuple[str, int]] = []
    for loc, pos in locations:
        prefix = sentence[max(0, pos - 28) : pos]
        if _LOCATION_NEGATION_RE.search(prefix):
            continue
        positive.append((loc, pos))

    if not positive:
        return None

    # If correction phrases exist, prefer the location after positive cue
    for cue in ("chuyển sang", "giờ mình đang ở", "đang ở", "hiện ở", "nơi ở hiện tại là", "sang "):
        idx = low.find(cue)
        if idx != -1:
            after = [loc for loc, pos in positive if pos >= idx]
            if after:
                return after[0]
    return positive[0][0]


def _extract_profession(sentence: str) -> str | None:
    low = sentence.casefold()
    # Handle sentences that contain both noise and a positive affirmation
    # e.g. "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer."
    patterns = (
        r"(?:chuyển sang làm|chuyển sang)\s+([A-Za-zÀ-ỹ0-9 _/-]{2,40})",
        r"nghề(?: nghiệp)?(?: hiện tại| của mình)?\s+(?:vẫn là|là)\s+([A-Za-zÀ-ỹ0-9 _/-]{2,40})",
        r"nghề\s+([A-Za-zÀ-ỹ0-9 _/-]{2,40})",
        r"(?:đang làm|mình làm|và làm)\s+([A-Za-zÀ-ỹ0-9 _/-]{2,40})",
    )
    if any(noise in low for noise in _PROFESSION_NOISE):
        # Only extract if there is an explicit positive affirmation clause
        patterns = (
            r"nghề(?: nghiệp)?(?: hiện tại| của mình)?\s+(?:vẫn là|là)\s+([A-Za-zÀ-ỹ0-9 _/-]{2,40})",
            r"mình làm\s+([A-Za-zÀ-ỹ0-9 _/-]{2,40})\s+chứ không còn",
        )

    for pat in patterns:
        m = re.search(pat, sentence, re.IGNORECASE)
        if not m:
            continue
        raw = m.group(1)
        # Cut off trailing non-profession clauses
        raw = re.split(
            r"\b(?:cho |chứ |nữa|vì |từ |với |ở |không đổi|nhưng|nên|,|\.)",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        prof = _clean_phrase(raw)
        prof_low = prof.casefold()
        if (
            prof
            and not prof_low.startswith(("nghiệp", "mới", "cũ", "sống", "ở"))
            and prof_low not in ("việc", "việc từ xa", "sạch", "gì", "sống")
        ):
            return prof
    return None


def _extract_name(sentence: str) -> str | None:
    patterns = (
        r"(?:mình tên là|tên mình là)\s+([^.,;!?]+)",
        r"(?:nhắc lại[^:]*:\s*|thứ nhất,\s*)tên\s+([^.,;!?]+)",
    )
    for pat in patterns:
        m = re.search(pat, sentence, re.IGNORECASE)
        if not m:
            continue
        raw = re.split(
            r"\b(?:và |hiện |đang |ở |nghề |là )",
            m.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        name = _clean_phrase(raw)
        if name and len(name) <= 40:
            return name
    return None


def _extract_response_style(sentence: str) -> str | None:
    low = sentence.casefold()
    if not any(
        cue in low
        for cue in ("trả lời", "style", "bullet", "cách giải thích", "cách trình bày")
    ):
        return None
    parts: list[str] = []
    if "3 bullet" in low:
        parts.append("ngắn gọn thành 3 bullet")
    elif "ngắn gọn" in low or "bullet ngắn" in low or "câu trả lời gọn" in low or "câu trả lời ngắn" in low:
        parts.append("ngắn gọn")
    if "bullet" in low and "3 bullet" not in low:
        parts.append("có bullet")
    if "ví dụ thực chiến" in low:
        parts.append("có ví dụ thực chiến")
    elif "ví dụ thực tế" in low:
        parts.append("có ví dụ thực tế")
    if "trade-off" in low:
        parts.append("ưu tiên so sánh trade-off")
    if not parts or not any(k in " ".join(parts) for k in ("ngắn gọn", "bullet")):
        return None
    return ", ".join(parts)


def _extract_interests(sentence: str) -> str | None:
    low = sentence.casefold()
    if not any(cue in low for cue in ("mình thích", "quan tâm", "dài hạn:")):
        return None
    tech_terms = []
    for term in ("Python", "AI ứng dụng", "AI agent", "AI", "MLOps", "RAG", "benchmark memory"):
        if term.casefold() in low:
            if term == "AI" and any(t.startswith("AI ") for t in tech_terms):
                continue
            tech_terms.append(term)
    if not tech_terms:
        return None
    return ", ".join(tech_terms)


def _extract_favorite_drink(sentence: str) -> str | None:
    low = sentence.casefold()
    for pat in (
        r"đồ uống yêu thích(?: của mình)? là\s+([^.,;!?]+)",
        r"vẫn uống\s+([^.,;!?]+)",
        r"mình thích[^.,;!?]*?\bvà\s+(cà phê[^.,;!?]+|trà[^.,;!?]+)",
    ):
        m = re.search(pat, sentence, re.IGNORECASE)
        if m:
            val = re.split(r"\b(?:như cũ|nhưng|mỗi ngày)", m.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            cleaned = _clean_phrase(val)
            if cleaned and "quán" not in low:
                return cleaned
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    for pat in (
        r"món ăn yêu thích(?: của mình)? là\s+([^.,;!?]+)",
        r"buổi trưa mình ăn\s+([^.,;!?]+)",
    ):
        m = re.search(pat, sentence, re.IGNORECASE)
        if m:
            val = re.split(r"\b(?:và thấy|nên|,)", m.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            cleaned = _clean_phrase(val)
            if cleaned:
                return cleaned
    return None


def _extract_pet(sentence: str) -> str | None:
    for pat in (
        r"mình nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?([^.,;!?]+)",
        r"nhớ\s+(?:con\s+)?(corgi[^.,;!?]+)",
    ):
        m = re.search(pat, sentence, re.IGNORECASE)
        if m:
            val = re.split(r"\b(?:vì |nên |dạo này)", m.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
            cleaned = _clean_phrase(val)
            if cleaned:
                return cleaned
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name = _extract_name(sentence)
        if name:
            updates["name"] = name

        location = _extract_location(sentence)
        if location:
            updates["location"] = location

        profession = _extract_profession(sentence)
        if profession:
            updates["profession"] = profession

        style = _extract_response_style(sentence)
        if style:
            updates["response_style"] = style

        interests = _extract_interests(sentence)
        if interests:
            updates["interests"] = interests

        drink = _extract_favorite_drink(sentence)
        if drink:
            updates["favorite_drink"] = drink

        food = _extract_favorite_food(sentence)
        if food:
            updates["favorite_food"] = food

        pet = _extract_pet(sentence)
        if pet:
            updates["pet"] = pet

    return updates


def _compact_snippet(text: str, max_chars: int = 90) -> str:
    norm = normalize_text(text)
    if len(norm) <= max_chars:
        return norm
    return norm[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, prioritizing stable facts."""

    if not messages:
        return ""

    fact_items: list[str] = []
    other_items: list[str] = []
    seen: set[str] = set()

    for msg in messages:
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        role = str(msg.get("role", "user"))
        facts = extract_profile_updates(content) if role == "user" else {}
        if facts:
            fact_text = "; ".join(f"{k}={v}" for k, v in facts.items())
            if fact_text not in seen:
                seen.add(fact_text)
                fact_items.append(fact_text)
        else:
            snippet = _compact_snippet(content, max_chars=70)
            if snippet not in seen:
                seen.add(snippet)
                other_items.append(snippet)

    selected = fact_items[:max_items]
    remaining = max(0, max_items - len(selected))
    if remaining > 0 and other_items:
        selected.extend(other_items[-remaining:])
    return " | ".join(selected)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        total = estimate_tokens(str(thread_state["summary"]))
        for msg in thread_state["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(thread_state) <= self.threshold_tokens:
            return

        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return

        older = messages[:-keep] if keep > 0 else list(messages)
        recent = messages[-keep:] if keep > 0 else []
        if not older:
            return

        existing_summary = str(thread_state["summary"]).strip()
        older_summary = summarize_messages(older, max_items=4)

        # Merge existing summary with new older summary while keeping facts and bounding size
        existing_parts = [p.strip() for p in existing_summary.split("|") if p.strip()]
        new_parts = [p.strip() for p in older_summary.split("|") if p.strip()]

        fact_parts: list[str] = []
        note_parts: list[str] = []
        seen: set[str] = set()
        for part in existing_parts + new_parts:
            if part in seen:
                continue
            seen.add(part)
            if "=" in part and any(part.startswith(f"{k}=") for k in PROFILE_FIELDS):
                fact_parts.append(part)
            else:
                note_parts.append(part)

        merged = fact_parts[:6] + note_parts[-2:]
        thread_state["summary"] = " | ".join(merged)
        thread_state["messages"] = recent
        thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        st = self.state[thread_id]
        return {
            "messages": list(st["messages"]),  # type: ignore[arg-type]
            "summary": str(st["summary"]),
            "compactions": int(st["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
