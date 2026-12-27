import math
import tempfile
import unittest
from pathlib import Path

from tools.recall_eval import DocumentChunk, evaluate, isolated, metrics


class RecallEvaluation(unittest.TestCase):
    def test_alternatives_only_gain_once(self):
        labels = {"a": "first", "copy": "first", "b": "second"}
        scores = metrics(["a", "copy", "b"], labels, 3)
        self.assertEqual(scores["precision"], 2/3)
        self.assertEqual(scores["recall"], 1)
        self.assertAlmostEqual(scores["ndcg"], 1.5 / (1 + 1/math.log2(3)))

    def test_cutoff_and_short_lists(self):
        scores = metrics(["noise", "a"], {"a": "x", "b": "y"}, 3)
        self.assertEqual(scores["rr"], .5)
        self.assertEqual(scores["recall"], .5)
        self.assertEqual(scores["precision"], 1/3)
        self.assertEqual(scores["shown_precision"], .5)
        self.assertEqual(metrics(["noise", "a"], {"a": "x"}, 1)["rr"], 0)

    def test_empty_is_only_success_for_unanswerable(self):
        self.assertEqual(metrics([], {}, 3), {"reject": 1})
        self.assertEqual(metrics(["noise"], {}, 3), {"reject": 0})
        self.assertEqual(metrics([], {"a": "x"}, 3)["ndcg"], 0)

    def test_real_prompt_excludes_current_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            m = isolated(Path(folder))
            row = m._build_session_memory("s", "m", "在哪里？", "2026-01-01T08:00:00+08:00")
        chunk = DocumentChunk("q", row["summary"], "memory", row["id"],
                              source_session_id="s", source_message_id="m")
        args = ({"session_memories": [row]}, [chunk], [[1., 0.]])
        result = evaluate("empty", {}, *args)
        self.assertEqual(result["prompt"], [])
        self.assertEqual(result["raw"][0]["id"], row["id"])
        self.assertEqual(result["candidates"], [])
        with self.assertRaises(ValueError):
            evaluate("leak", {"answer": [1]}, *args)
