"""Exercise the extractive RAG metrics without loading a model."""
import json
import unittest

from eval.rag_answers import CASES, CORPUS, render_choice, score, sentence_choices, summarize


class RagEvaluationTests(unittest.TestCase):
    def test_gold_spans_are_present_in_labeled_sources(self):
        docs = {doc.id: doc.body for doc in CORPUS}
        for gold in CASES.values():
            for source, spans in gold.items():
                for span in spans:
                    self.assertIn(span, docs[source])

    def test_grounding_relevance_and_abstention_are_distinct(self):
        context = {"policy": "Use the pricebook. Record approval on the quote."}
        gold = {"policy": ("Use the pricebook.",)}
        selected = sentence_choices(context)
        exact = score(render_choice("1", selected), context, gold)
        off_topic = score(render_choice("2", selected), context, gold)
        unsupported = score(json.dumps([{"source": "policy", "text": "Use any price."}]), context, gold)
        abstained = score(render_choice("0", selected), context, {})
        malformed = score(render_choice("4", selected), context, gold)

        self.assertTrue(exact["successful_answer"])
        self.assertTrue(off_topic["claims"][0]["supported"])
        self.assertFalse(off_topic["claims"][0]["relevant"])
        self.assertFalse(unsupported["claims"][0]["supported"])
        self.assertTrue(abstained["successful_answer"])
        self.assertFalse(malformed["valid_schema"])
        metrics = summarize([exact, off_topic, unsupported, abstained, malformed])
        self.assertEqual(metrics["claim_faithfulness"], [2, 3])
        self.assertEqual(metrics["claim_relevance"], [1, 3])
        self.assertEqual(metrics["answer_success"], [1, 4])
        self.assertEqual(metrics["correct_abstention"], [1, 1])


if __name__ == "__main__":
    unittest.main()
