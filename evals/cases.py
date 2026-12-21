"""Small fixed coding tasks. Graders run outside the agent's work directory."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    source: str
    checks: str
    extra_files: tuple = ()


CASES = (
    Case("empty-config", "修复 app.py 的 parse_config：空字符串返回空字典，非空输入按每行 key=value 解析，去除两端空白。", "def parse_config(text):\n    return dict(line.split('=') for line in text.split('\\n'))\n", "assert m.parse_config('') == {}\nassert m.parse_config(' a = b \\nc=d') == {'a':'b', 'c':'d'}"),
    Case("deduplicate", "修复 app.py 的 unique：保留首次出现顺序并移除重复项，空列表返回空列表。", "def unique(items):\n    return sorted(set(items))\n", "assert m.unique([3,1,3,2]) == [3,1,2]\nassert m.unique([]) == []"),
    Case("clamp", "修复 app.py 的 clamp(value, low, high)，将数值限制在闭区间内。", "def clamp(value, low, high):\n    return min(value, low)\n", "assert m.clamp(4,1,5) == 4\nassert m.clamp(-1,1,5) == 1\nassert m.clamp(9,1,5) == 5"),
    Case("mean", "修复 app.py 的 mean：返回平均数，空列表返回 None。", "def mean(values):\n    return sum(values) / len(values)\n", "assert m.mean([]) is None\nassert m.mean([2,4,6]) == 4"),
    Case("cross-file", "修改 app.py 和 helper.py：实现 normalize(value) 去除首尾空白并转小写；app.display 调用 normalize 并给结果添加前缀 ID:。", "from helper import normalize\ndef display(value):\n    return normalize(value)\n", "import helper\nassert helper.normalize('  Ab C ') == 'ab c'\nassert m.display('  Ab C ') == 'ID:ab c'\nassert m.display('') == 'ID:'", (("helper.py", "def normalize(value):\n    return value.lower()\n"),)),
    Case("pagination", "修复 app.py 的 page(items, offset, limit)：从 offset 开始返回最多 limit 个元素，limit 为 0 时返回空列表。", "def page(items, offset, limit):\n    return items[offset:limit]\n", "assert m.page([0,1,2,3],1,2) == [1,2]\nassert m.page([1,2],0,0) == []\nassert m.page([1,2],4,3) == []"),
)


OFFLINE_CASES = (
    ("intent-write-failure", "test_durable_session.DurableSessionTest.test_failed_intent_write_stops_before_tool_execution"),
    ("interrupted-tool-recovery", "test_durable_session.DurableSessionTest.test_interrupted_intent_is_not_reexecuted_and_recovery_is_idempotent"),
    ("session-restart", "test_durable_session.DurableSessionTest.test_completed_task_survives_restart_without_changing_context"),
    ("subagent-concurrency", "test_subagent.SubagentTest.test_separate_calls_share_five_slots_and_reach_parent"),
    ("subagent-cancellation", "test_subagent.SubagentTest.test_cancel_separate_calls_stops_all_children"),
    ("memory-review-retry", "test_memory.MemoryTest.test_review_checkpoints_only_after_valid_output"),
)
