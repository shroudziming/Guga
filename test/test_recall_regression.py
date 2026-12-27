import tempfile
import unittest
from pathlib import Path

from guga.memory.manager import MemoryManager
from guga.rag.schemas import RetrievalHit


class RecallRegression(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.m = MemoryManager(memory_root=Path(tmp.name), model=None, enable_semantic=False)
        self.m.decay_enabled = False

    def add(self, key, text, day, score):
        row = self.m._build_session_memory("s", key, text, f"2024-01-{day:02}T08:00:00+08:00")
        self.m._append_jsonl(self.m.session_memory_file, row)
        self.raw.append(RetrievalHit(key, text, score, "memory", row["id"]))

    def ask(self, q):
        self.m._retrieve_semantic = lambda **kw: (self.raw, [])
        return [h.id for h in self.m.prepare_context(q, "fresh").hits]

    def test_zero_and_switch(self):
        self.raw = []
        self.add("x", "蓝色", 1, .8)
        self.assertEqual(self.m._load_archival_records()[0]["retention"], 1)
        self.m.decay_enabled = True
        self.m.decay_min_age_days = 99999
        self.assertEqual(self.ask("颜色"), [])

    def test_new_value_survives_missing_vector_and_invalid_summary(self):
        self.raw = []
        self.add("new", "我现在已经不喝冰美式了，最喜欢的是热茉莉花茶，以后按这个来。", 3, .74)
        self.raw.clear()
        self.add("old", "我平时最喜欢喝冰美式，尤其是早上。", 1, .82)
        self.m._append_jsonl(self.m.event_summary_store.file_path, {
            "id": "evt_bad", "type": "event_summary", "summary": "旧面试；用户饮料偏好改为热茉莉花茶。",
            "source_message_ids": ["new"], "deactivated_event_ids": ["gone"]})
        self.assertEqual(self.ask("我现在最爱喝什么饮料？"), ["turn_new"])
        self.assertIn("turn_old", self.ask("我以前最喜欢喝什么？"))

    def test_questions_and_duplicates(self):
        self.raw = []
        self.add("one", "模型叫春风。", 1, .78)
        self.add("two", "模型叫春风。", 2, .79)
        self.add("q", "我的模型叫什么？", 3, .99)
        self.add("noise", "下周去面试。", 4, .31)
        self.assertEqual(self.ask("我的模型叫什么？"), ["turn_two"])

    def test_same_day_change_and_split_mixed_fact(self):
        self.raw = []
        self.add("old", "我最喜欢的饮料是乌龙茶。", 2, .93)
        row = self.m._build_session_memory(
            "s", "new", "我从今天起不喝乌龙了，现在最喜欢荞麦茶。周五面试取消。",
            "2024-01-02T16:30:00+08:00")
        self.m._append_jsonl(self.m.session_memory_file, row)
        self.m._retrieve_semantic = lambda **kw: (self.raw, [])
        ctx = self.m.prepare_context("我现在最爱喝什么？", "fresh")
        self.assertEqual([h.id for h in ctx.hits], ["turn_new"])
        self.assertNotIn("面试", ctx.hits[0].summary)
        self.assertIn("荞麦茶", ctx.hits[0].summary)

    def test_other_person_and_hypothetical_do_not_replace_preference(self):
        self.raw = []
        self.add("self", "我最喜欢喝红茶。", 1, .71)
        self.add("other", "我的朋友最喜欢喝可乐。", 2, .22)
        self.add("if", "我如果最喜欢喝牛奶，会如何？", 3, .20)
        self.assertEqual(self.ask("我最喜欢喝什么？"), ["turn_self"])

    def test_composite_query_with_unrelated_color(self):
        self.raw = []
        self.add("tea", "我最喜欢喝绿茶。", 1, .2)
        self.raw.clear()
        self.assertEqual(self.ask("衣服什么颜色？我现在最爱喝什么？"), ["turn_tea"])

    def test_event_sources_deduplicated_without_losing_history(self):
        self.raw = []
        self.add("past", "周五参加面试。", 1, .88)
        self.add("now", "改到周一面试。", 2, .81)
        for key, status in [("past", "inactive"), ("now", "active")]:
            row = {"id": "evt_" + key, "type": "semantic_event", "status": status,
                   "description": "面试时间", "source_message_ids": [key]}
            self.m._append_jsonl(self.m.semantic_event_file, row)
        self.raw.append(RetrievalHit("evt", "周一面试", .86, "memory", "evt_now"))
        self.m._append_jsonl(self.m.archival_file, {
            "id": "mem_1", "type": "episodic", "summary": "去面试",
            "sources": [{"type": "semantic_event", "id": "evt_now"}]})
        self.raw.append(RetrievalHit("mem", "去面试", .78, "memory", "mem_1"))
        self.assertEqual(self.ask("现在面试是哪天？"), ["evt_now"])
        self.assertIn("turn_past", self.ask("以前面试定在哪天？"))

    def test_shared_subject_in_compound_question(self):
        self.raw = []
        self.add("old", "我最喜欢喝美式。", 1, .85)
        self.add("tea", "我现在最喜欢喝红茶。", 2, .43)
        self.assertEqual(self.ask("还记得我的书名、封面颜色和现在最喜欢的饮料吗？"), ["turn_tea"])

    def test_future_and_quoted_do_not_replace_explicit_value(self):
        self.raw = []
        self.add("tea", "我最爱喝红茶。", 1, .78)
        self.add("quote", "我现在转述一下，最喜欢喝牛奶。", 2, .2)
        self.add("plan", "我从明天起最爱喝果汁。", 3, .1)
        self.assertEqual(self.ask("我最爱喝什么？"), ["turn_tea"])

    def test_zero_is_preserved_when_supplied(self):
        from guga.memory.forgetting import normalize_memorybank_fields
        self.assertEqual(normalize_memorybank_fields({"retention": 0.0})["retention"], 0)
