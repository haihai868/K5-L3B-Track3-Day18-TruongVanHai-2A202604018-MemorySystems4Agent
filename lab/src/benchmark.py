from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline heuristic quality score in [0.0, 5.0].

    Formula:
    - 3.5 * recall_points(answer, expected)
    - +0.5 if len(stripped) >= 8 (non-trivial response)
    - +0.5 if len(stripped) <= 300 (concise response)
    - +0.5 if recall > 0 and response has basic structure punctuation
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    recall = recall_points(stripped, expected)
    score = 3.5 * recall
    if len(stripped) >= 8:
        score += 0.5
    if len(stripped) <= 300:
        score += 0.5
    if recall > 0 and any(ch in stripped for ch in (":", ";", "-", "•", ".")):
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations with fresh recall threads."""

    users = sorted({str(conv["user_id"]) for conv in conversations})
    initial_memory = {uid: agent.memory_file_size(uid) for uid in users}

    seen_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}-train"
        seen_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, q in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{q_idx}"
            seen_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(q["question"]))
            answer = str(result.get("response", ""))
            expected = list(q.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(t) for t in seen_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(t) for t in seen_threads)
    compactions = sum(agent.compaction_count(t) for t in seen_threads)
    memory_growth_bytes = sum(
        max(0, agent.memory_file_size(uid) - initial_memory[uid]) for uid in users
    )

    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=round(avg_recall, 4),
        response_quality=round(avg_quality, 2),
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table."""

    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.agent_name} | {r.agent_tokens_only} | {r.prompt_tokens_processed} | "
            f"{r.recall_score:.2f} | {r.response_quality:.2f} | {r.memory_growth_bytes} | {r.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, dataset_path: Path, base_config) -> str:
    conversations = load_conversations(dataset_path)
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmpdir:
        suite_config = replace(base_config, state_dir=Path(tmpdir))
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]
    return f"## {title}\n\n{format_rows(rows)}"


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard_out = _run_suite(
        "Standard Benchmark (10 conversations, 101 turns, 14 recall questions)",
        root / "lab/raw-data/conversations.json",
        config,
    )
    stress_out = _run_suite(
        "Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)",
        root / "lab/raw-data/advanced_long_context.json",
        config,
    )
    print(standard_out)
    print()
    print(stress_out)


if __name__ == "__main__":
    main()
