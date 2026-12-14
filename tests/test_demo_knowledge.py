import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class DemoKnowledgeTests(unittest.TestCase):
    def test_every_classifier_intent_has_one_demo_article(self):
        labels = json.loads((ROOT / "data/dataset_infos.json").read_text(encoding="utf-8"))["default"]["features"]["label"]["names"]
        documents = json.loads((ROOT / "knowledge/articles.json").read_text(encoding="utf-8"))["documents"]
        self.assertEqual(len(documents), len(labels))
        self.assertEqual({d["intent"] for d in documents}, set(labels))
        self.assertEqual(len({d["document_id"] for d in documents}), len(documents))
        for doc in documents:
            with self.subTest(intent=doc["intent"]):
                self.assertEqual(doc["document_id"], "kb." + doc["intent"])
                self.assertEqual(doc["source"], "demo://support/" + doc["intent"])
                self.assertEqual(doc["status"], "demo_unverified")
                self.assertIs(doc["approved_for_auto_response"], False)
                self.assertEqual(doc["language"], "en")
                self.assertGreaterEqual(doc["version"], 1)
                self.assertTrue(doc["title"].strip() and doc["content"].strip())


if __name__ == "__main__":
    unittest.main()
