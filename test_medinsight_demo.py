import json
import subprocess
import sys
import unittest
from pathlib import Path

from medinsight_demo import CORPUS, QUESTIONS, Retriever, evaluate


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.r = Retriever()

    def test_retrieval_and_exact_citation(self):
        result = self.r.answer("RNA polymerase transcription")
        self.assertEqual(result["citation"], "S2")
        self.assertEqual(result["answer"], CORPUS[1].text)
        self.assertEqual(result["answer"], result["retrieved"][0]["evidence"])

    def test_unknown_and_empty(self):
        for query in ("", "the and", "zzyzx quasar"):
            self.assertIsNone(self.r.answer(query)["citation"])

    def test_deterministic_sorted_scores(self):
        query = "DNA RNA template"
        hits = self.r.retrieve(query)
        self.assertEqual(hits, self.r.retrieve(query))
        self.assertEqual([s for _, s in hits], sorted([s for _, s in hits], reverse=True))
        self.assertEqual(len(self.r.retrieve(query, 1)), 1)

    def test_invalid_k_and_corpus(self):
        with self.assertRaises(ValueError):
            self.r.retrieve("RNA", 0)
        with self.assertRaises(ValueError):
            Retriever([])
        with self.assertRaises(ValueError):
            Retriever([CORPUS[0]] * 2)

    def test_fixture_evaluation(self):
        stats = evaluate(self.r)
        self.assertEqual(stats["question_count"], len(QUESTIONS))
        self.assertEqual(stats["recall_at_k"], 1.0)
        self.assertEqual(stats["citation_accuracy"], 1.0)
        self.assertEqual(stats["exact_evidence_consistency"], 1.0)
        self.assertEqual(stats["unknown_query_abstention"], 1.0)

    def test_cli(self):
        path = Path(__file__).with_name("medinsight_demo.py")
        run = subprocess.run([sys.executable, str(path), "ask", "DNA replication"], capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(run.stdout)["citation"], "S1")


if __name__ == "__main__":
    unittest.main()
