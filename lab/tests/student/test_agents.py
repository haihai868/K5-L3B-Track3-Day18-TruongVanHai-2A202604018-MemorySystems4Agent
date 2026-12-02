from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def make_config(tmp_path: Path):
    """Build an isolated config for tests with a low compaction threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=90,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""

    written = store.write_text("alice", "# User Profile\n- location: Đà Nẵng\n- note: Đà Nẵng\n")
    assert written == store.path_for("alice")
    assert store.file_size("alice") > 0

    changed = store.edit_text("alice", "Đà Nẵng", "Huế")
    assert changed is True
    content = store.read_text("alice")
    assert "- location: Huế" in content
    assert "- note: Đà Nẵng" in content

    assert store.edit_text("alice", "không tồn tại", "X") is False
    assert store.read_text("bob") == ""


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and retain recent messages + summary."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("tester", "long_thread", "Mình tên là Minh Quân.")
    for idx in range(10):
        agent.reply(
            "tester",
            "long_thread",
            f"Ghi chú dài số {idx}: " + ("Nội dung bối cảnh kỹ thuật về hệ thống phân tán. " * 6),
        )

    assert agent.compaction_count("long_thread") >= 1
    ctx = agent.compact_memory.context("long_thread")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip() != ""
    assert len(ctx["messages"]) <= cfg.compact_keep_messages + 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions/restarts and baseline does not."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Hải Đăng. Mình đang sống ở Quy Nhơn và làm data engineer."
    baseline.reply("haidang", "session_1", intro)
    advanced.reply("haidang", "session_1", intro)

    restarted_advanced = AdvancedAgent(cfg, force_offline=True)

    base_ans = baseline.reply("haidang", "session_2", "Mình tên gì và đang sống ở đâu?")["response"].casefold()
    adv_ans = restarted_advanced.reply("haidang", "session_2", "Mình tên gì và đang sống ở đâu?")["response"].casefold()

    assert "hải đăng" not in base_ans and "quy nhơn" not in base_ans
    assert "hải đăng" in adv_ans and "quy nhơn" in adv_ans
    assert baseline.memory_file_size("haidang") == 0
    assert restarted_advanced.memory_file_size("haidang") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(20):
        turn = f"Lượt {idx}: " + ("Phân tích kiến trúc memory agent và đánh đổi chi phí token. " * 8)
        baseline.reply("bench_user", "stress_thread", turn)
        advanced.reply("bench_user", "stress_thread", turn)

    assert advanced.compaction_count("stress_thread") > 0
    assert baseline.compaction_count("stress_thread") == 0
    assert 0 < advanced.prompt_token_usage("stress_thread") < baseline.prompt_token_usage("stress_thread")


def test_correction_and_noise_outside_dataset(tmp_path: Path) -> None:
    """Verify correction replaces old fact and noise/questions do not overwrite profile."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.reply("u_corr", "t1", "Mình đang sống ở Hải Phòng và làm frontend engineer.")
    agent.reply("u_corr", "t1", "Mình không còn ở Hải Phòng, giờ chuyển sang sống ở Cần Thơ.")
    agent.reply("u_corr", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u_corr", "t1", "Mình có sống ở Hải Phòng không?")

    ans = agent.reply("u_corr", "t2", "Hiện tại mình đang ở đâu và làm nghề gì?")["response"].casefold()
    assert "cần thơ" in ans and "frontend engineer" in ans
    assert "hải phòng" not in ans and "tokyo" not in ans
