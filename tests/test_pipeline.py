import unittest
from unittest.mock import patch

import numpy as np

from analysis.evaluation import bootstrap, metrics
from classical.features import style_features
from corpus.generate import generate_answer, sample_sources
from corpus.ollama_client import LLAMA
from corpus.split import complete_groups, excluded_texts


class DatasetTests(unittest.TestCase):
    def test_groq_references_position_in_validation(self):
        validation = [{"Id": "1", "Text": "Первый"}, {"Id": "7", "Text": "Второй"}]
        groq = [{"id": "groq_a_1", "text": " ТЕКСТ "}]
        self.assertEqual(excluded_texts(validation, groq), {"второй", "текст"})

    def test_sampling_resolves_groq_positions_before_filtering(self):
        validation = [
            {
                "Id": str(i + 1),
                "Text": f"Это достаточно длинный исходный текст из проверочной выборки номер {i}.",
                "Class": "H",
            }
            for i in range(152)
        ]
        external = [{"id": "groq_a_1", "text": validation[2]["Text"].upper()}]
        with (
            patch("corpus.generate.groq", return_value=external),
            patch(
                "corpus.generate.ruatd",
                side_effect=[[{"Text": "Обучение"}], validation],
            ),
        ):
            sample, _ = sample_sources("data")
        ids = {source for source, _ in sample}
        self.assertEqual(len(ids), 150)
        self.assertIn("1", ids)
        self.assertFalse(ids.intersection({"2", "3"}))

    def test_reject_entire_source_on_overlap(self):
        rows = [
            {"source": "a", "model": model, "text": model, "is_machine": label}
            for model, label in [("human", "0"), ("qwen", "1"), ("llama", "1")]
        ]
        self.assertEqual(complete_groups(rows, {"qwen"}), [])
        self.assertEqual(complete_groups(rows[:2], set()), [])
        self.assertEqual(complete_groups(rows, set()), rows)

    def test_generation_retries_empty_and_copied_answers(self):
        answer = "Новая версия текста."
        with patch(
            "corpus.generate.request_text", side_effect=["", "Исходный текст.", answer]
        ) as request:
            result = generate_answer(
                LLAMA, "paraphrase", "Исходный текст.", 0, {"исходный текст."}
            )
        self.assertEqual(result, answer)
        self.assertEqual(request.call_count, 3)


class EvaluationTests(unittest.TestCase):
    def test_threshold_includes_half(self):
        values = metrics(np.array([0, 1]), np.array([0.49, 0.5]))
        self.assertEqual(values, (1, 1, 1, 1))

    def test_empty_text_features(self):
        self.assertTrue(np.isfinite(style_features("")).all())

    def test_group_bootstrap_preserves_pairs(self):
        rows = [{"source": s} for s in "ababab"]
        target = np.array([0, 0, 1, 1, 1, 1])
        scores = np.array([0, 1, 1, 0, 1, 0])
        expected = bootstrap(rows, target, {"test": scores})
        order = [0, 2, 4, 1, 3, 5]
        actual = bootstrap(
            [rows[i] for i in order], target[order], {"test": scores[order]}
        )
        np.testing.assert_array_equal(actual["test"], expected["test"])
        self.assertEqual(set(actual["test"]), {0, 0.5, 1})


if __name__ == "__main__":
    unittest.main()
