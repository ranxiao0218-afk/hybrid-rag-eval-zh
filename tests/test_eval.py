import json
import math
import unittest
from copy import deepcopy

from dataset import ROOT, load
from evaluate import BM25, evaluate, fuse, metrics, paired, tokens, validate


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.questions = load()
        cls.cache = json.loads((ROOT / "results/bge.json").read_text(encoding="utf-8"))

    def test_identifier_and_chinese_tokens(self):
        self.assertEqual(tokens("KV_Heads 怎么查"), ["kv_heads", "怎么", "么查"])

    def test_bm25_has_no_arbitrary_hits(self):
        bm = BM25({"a": "调整预算", "b": "控制内存"})
        self.assertEqual(bm.search("控制"), ["b"])
        self.assertEqual(bm.search("天气"), [])

    def test_fusion_rewards_agreement_and_removes_duplicates(self):
        self.assertEqual(fuse(["a", "a", "b"], ["c", "b"]), ["b", "a", "c"])
        self.assertEqual(fuse(["z", "x"], [], depth=1), ["z"])
        with self.assertRaises(ValueError):
            fuse([], k=-1)

    def test_metrics_have_distinct_denominators(self):
        scores = metrics(["x", "weak", "strong"], {"weak": 1, "strong": 2, "other": 1})
        self.assertEqual(scores["hit1"], 0)
        self.assertAlmostEqual(scores["recall3"], 2 / 3)
        self.assertAlmostEqual(scores["mrr5"], 0.5)
        self.assertAlmostEqual(
            scores["ndcg5"], (1 / math.log2(3) + 1.5) / (3 + 1 / math.log2(3) + 0.5)
        )

    def test_empty_and_invalid_rankings(self):
        self.assertTrue(all(v == 0 for v in metrics([], {"d": 2}).values()))
        for order, gold in [(["d", "d"], {"d": 2}), (["d"], {})]:
            with self.assertRaises(ValueError):
                metrics(order, gold)

    def test_changed_text_requires_reencoding(self):
        docs = dict(self.docs, kv_mask="changed text")
        with self.assertRaises(ValueError):
            validate(self.cache, docs, self.questions)

    def test_nonfinite_scores_are_rejected(self):
        bad = deepcopy(self.cache)
        bad["scores"]["q01"]["kv_size"] = float("nan")
        with self.assertRaises(ValueError):
            validate(bad, self.docs, self.questions)

    def test_paired_null(self):
        self.assertEqual(paired([0] * 7, 100), {"delta": 0, "interval": [0, 0]})

    def test_replay(self):
        report = evaluate(self.cache)
        recorded = json.loads(
            (ROOT / "results/metrics.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["summary"], recorded["summary"])
        self.assertEqual(report["rrf_minus_bge_ndcg5"], recorded["rrf_minus_bge_ndcg5"])
        for key, row in report["per_query"].items():
            for method, metrics_row in row.items():
                self.assertEqual(
                    metrics_row["top5"], recorded["per_query"][key][method]["top5"]
                )
