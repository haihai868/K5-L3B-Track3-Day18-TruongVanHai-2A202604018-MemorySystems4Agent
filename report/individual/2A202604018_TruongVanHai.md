# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Trương Văn Hải
- MSSV: 2A202604018
- Link repo và commit code đã chạy: `K5-L3B-Track3-Day18-TruongVanHai-2A202604018-MemorySystems4Agent` (xem `git log -1` sau khi commit bài làm)
- Python, hệ điều hành, lệnh cài đặt và chạy: Python 3.13.0 trên Windows (PowerShell).
  - Cài đặt: `python -m pip install -r lab/config/requirements.txt`
  - Kiểm tra file khóa: `python lab/tools/check_frozen.py`
  - Chạy test & lưu log:
    - `python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt`
    - `python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt`
    - `python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt`
    - `python lab/tools/test_lab.py -q`

## Thiết kế CP1–CP3

- **Estimator (`estimate_tokens` trong `lab/src/memory_store.py`):** Dùng chung cho cả hai agent và compact manager. Chuỗi rỗng hoặc chỉ có khoảng trắng trả `0`; chuỗi có nội dung trả `max(1, (len(stripped) + 3) // 4)` (xấp xỉ 4 ký tự/token, xác định tuyệt đối).
- **Ba lớp memory:**
  1. *Within-session memory:* `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ lưu `SessionState` trong RAM theo `thread_id`, không tạo `User.md`, nên nhớ trong cùng thread và quên hoàn toàn khi sang thread mới.
  2. *Persistent `User.md`:* `UserProfileStore` (`lab/src/memory_store.py`) ánh xạ mỗi `user_id` tới `state/profiles/<user_id>/User.md`. Hàm `path_for` kiểm tra regex `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`, từ chối `..` và xác minh `is_relative_to(root_dir)` bằng `ValueError` để chống path traversal và đảm bảo không lẫn giữa các user. Hồ sơ lưu dạng Markdown `- <key>: <value>` và hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần), `read_facts`, `upsert_facts`.
  3. *Compact memory:* `CompactMemoryManager` (`lab/src/memory_store.py`) theo dõi `messages`, `summary`, `compactions` riêng từng `thread_id`. Khi tổng token của `summary + messages` vượt `threshold_tokens` và `len(messages) > keep_messages`, phần tin nhắn cũ được tóm tắt qua `summarize_messages` (ưu tiên giữ các fact ổn định), gộp với `summary` cũ (giữ fact cũ và giới hạn số mục note để summary không phình vô hạn), giữ nguyên `keep_messages` tin nhắn gần nhất và tăng `compactions` thêm 1.
- **Trích xuất fact, correction và lọc nhiễu (`extract_profile_updates`):** Tách câu bằng `vi_text.split_sentences`, loại bỏ câu hỏi (`_is_question`). Với địa danh (`_extract_location`), dùng `find_known_locations`, bỏ qua câu nhiễu (đi họp, ví dụ cũ) và ưu tiên địa danh sau từ khóa khẳng định/đính chính (`chuyển sang`, `giờ mình đang ở`, `hiện ở`) thay vì địa danh sau phủ định (`không còn ở`, `từ`). Với nghề nghiệp (`_extract_profession`), bỏ qua câu đùa/thông tin cũ trừ khi có mệnh đề khẳng định rõ ràng (`nghề của mình vẫn là ...`), và khi `upsert_facts` ghi đè key cũ, giá trị cũ bị thay thế hoàn toàn.
- **Luồng xử lý `AdvancedAgent` (`lab/src/agent_advanced.py`):** `_reply_offline` thực hiện đúng thứ tự: `extract_profile_updates` → `upsert_facts` → `compact_memory.append(user)` → đo `_estimate_prompt_context_tokens` (gồm `User.md` + `summary` + `recent messages`) → sinh `_offline_response` từ hồ sơ đã lưu → `compact_memory.append(assistant)` → cộng `thread_tokens` và `thread_prompt_tokens`.

## Hai bảng benchmark CP4

Kết quả chạy thật từ `lab/results/benchmark.txt`:

### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3442 | 15625 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 3618 | 22720 | 0.96 | 4.88 | 259 | 0 |

### Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2711 | 22465 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2776 | 8483 | 1.00 | 5.00 | 234 | 10 |

- **Công thức `heuristic_quality(answer, expected)` (thang 0–5):**
  - Chuỗi rỗng trả `0.0`.
  - Điểm nền từ recall: `3.5 * recall_points(answer, expected)` (trong `[0.0, 3.5]`).
  - `+0.5` nếu `len(answer.strip()) >= 8` (trả lời có nội dung).
  - `+0.5` nếu `len(answer.strip()) <= 300` (ngắn gọn, không dump nguyên văn).
  - `+0.5` nếu `recall > 0` và câu trả lời có dấu câu cấu trúc (`:`, `;`, `-`, `•`, `.`).
  - Giới hạn: đây chỉ là heuristic offline dựa trên độ khớp chuỗi và độ dài, không đánh giá ngữ nghĩa hay độ tự nhiên như LLM thật.
- **Chuẩn hóa recall & giao thức:** `recall_points` chuẩn hóa Unicode NFC và `casefold()` trước khi so khớp (`1.0` nếu đủ mọi chuỗi kỳ vọng, `0.5` nếu một phần, `0.0` nếu không khớp hoặc `expected` rỗng). Mỗi suite dùng `tempfile.TemporaryDirectory()` và `dataclasses.replace(config, state_dir=...)` nên state luôn sạch; mỗi câu recall chạy trên một thread mới riêng và được tính đầy đủ vào `Agent tokens only`, `Prompt tokens processed` và `Compactions`. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả giống hệt nhau.

## Phân tích và test CP5

- **Recall qua phiên / restart:** `BaselineAgent` đạt `0.00` ở cả hai suite vì mỗi câu recall dùng một thread mới và Baseline không có persistent storage. `AdvancedAgent` đọc `User.md` từ đĩa nên giữ được fact ngay cả khi khởi tạo lại instance mới (`0.96` ở Standard, `1.00` ở Stress).
- **Trade-off hội thoại ngắn vs. hội thoại dài:**
  - Ở **Standard** (10 hội thoại ngắn, mỗi hội thoại ~10 lượt, không chạm ngưỡng compact), `AdvancedAgent` tốn nhiều `Prompt tokens processed` hơn (`22720` vs `15625`) do mỗi lượt phải nạp thêm nội dung `User.md` vào prompt context.
  - Ở **Long-Context Stress** (1 hội thoại 16 lượt rất dài), `AdvancedAgent` kích hoạt `10` lần compact và giảm `Prompt tokens processed` từ `22465` xuống `8483` (giảm ~62.2%) trong khi vẫn đạt recall `1.00`.
- **Memory growth và giới hạn:** `User.md` tăng lên `259` bytes (Standard) và `234` bytes (Stress). Với cấu trúc key-value cố định theo `PROFILE_FIELDS`, kích thước file tăng chậm và ổn định khi cập nhật correction, nhưng nếu mở rộng sang ghi chú tự do hoặc thêm nhiều entity mới, file sẽ phình dần và làm tăng chi phí prompt ở mọi lượt. Ngoài ra, cơ chế trích xuất bằng rule/regex có thể sót cách diễn đạt mới ngoài mẫu, và `summarize_messages` dạng heuristic có thể làm mất chi tiết ngữ cảnh phụ khi nén nhiều lần.
- **Test cá nhân (`lab/tests/student/test_agents.py`):** Gồm 4 test bắt buộc (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`) và 1 test ngoài dataset (`test_correction_and_noise_outside_dataset` kiểm tra đính chính Hải Phòng → Cần Thơ, bỏ qua nhiễu Tokyo đi họp và câu hỏi). Log lưu tại `lab/results/pytest-core.txt` (27 passed) và `lab/results/pytest-student.txt` (5 passed).
- **Lỗi đã phát hiện và khắc phục:**
  1. Trong CP3, câu hỏi `"Tên mình và nơi mình đang sống là gì?"` không khớp từ khóa `"nơi ở"`/`"ở đâu"` nên bỏ sót location; đã bổ sung `"đang sống"` và `"nơi mình"` trong `_offline_response` và xác minh pass `test_advanced_recalls_after_instance_restart`.
  2. Trong CP4, regex `nghề\s+...` bắt nhầm cụm `"nghề nghiệp hiện tại"` từ câu kể và `_is_question` bỏ sót câu hỏi không có dấu `?` như `"Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì."`, làm recall Standard ban đầu chỉ đạt `0.79` và Stress `0.67`. Sau khi lọc tiền tố `nghiệp`/`mới`/`cũ` trong `_extract_profession` và mở rộng `_is_question`, recall tăng lên `0.96` (Standard) và `1.00` (Stress), toàn bộ 27/27 core tests pass.

## Bonus và tự đánh giá

- **Bonus (B1–B3):** Không thực hiện (tập trung hoàn thiện đầy đủ 100 điểm bắt buộc offline).
- **Tự đánh giá phần bắt buộc (C1–C10):**
  - C1 (5/5), C2 (10/10), C3 (15/15), C4 (10/10), C5 (15/15), C6 (10/10), C7 (10/10), C8 (10/10), C9 (5/5), C10 (10/10) — Tổng ước tính: **100/100** phần bắt buộc, **0/10** bonus.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI & nguồn tham khảo:** Sử dụng tài liệu đề bài trong `docs/` (`contracts.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `SUBMISSION.md`) và trợ lý AI hỗ trợ rà soát cấu trúc code, viết test và kiểm tra lỗi regex tiếng Việt. Toàn bộ code, test và benchmark đều được chạy trực tiếp tại local và kiểm chứng lại bằng `check_frozen.py` và `pytest`.
- **Khó khăn và quyết định thiết kế:** Khó khăn lớn nhất là xử lý tiếng Việt có câu đính chính lẫn nhiễu (ví dụ câu chứa đồng thời nơi ở cũ và mới, hoặc câu đùa xen lẫn khẳng định). Quyết định tách rõ bộ lọc câu hỏi (`_is_question`), lọc nhiễu theo ngữ cảnh và ghi đè theo key trong `User.md` giúp tránh việc lưu chồng cả giá trị cũ lẫn mới.
