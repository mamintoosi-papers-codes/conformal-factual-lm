import unittest

from src.calibrate_thresh import compute_threshold, get_r_score
from src.sayless import get_frequency_scores


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = next(self.responses)
        return type(
            "Completion",
            (),
            {
                "choices": [
                    type(
                        "Choice",
                        (),
                        {"message": type("Message", (), {"content": content})()},
                    )()
                ]
            },
        )()


class _FakeClient:
    def __init__(self, responses):
        self.chat = type(
            "Chat", (), {"completions": _FakeCompletions(responses)}
        )()


class CoreTests(unittest.TestCase):
    def test_frequency_scores_parse_each_jsonl_row(self):
        client = _FakeClient(
            [
                "alternate answer one",
                "alternate answer two",
                '{"id": 0, "score": 1}\\n{"id": 1, "score": -1}',
                '{"id": 0, "score": 0}\\n{"id": 1, "score": 1}',
            ]
        )
        scores = get_frequency_scores(
            client,
            [{"subclaim": "Claim A"}, {"subclaim": "Claim B"}],
            "Prompt",
            2,
            "test-model",
            seed=10,
        )
        self.assertEqual(scores, [1.0, 0.0])
        self.assertEqual(
            [call["seed"] for call in client.chat.completions.calls],
            [10, 11, 10, 11],
        )

    def test_frequency_scores_reject_incomplete_judgements(self):
        client = _FakeClient(
            ["alternate answer", '{"id": 0, "score": 1}']
        )
        with self.assertRaisesRegex(ValueError, "Incomplete judge response"):
            get_frequency_scores(
                client,
                [{"subclaim": "Claim A"}, {"subclaim": "Claim B"}],
                "Prompt",
                1,
                "test-model",
                seed=3,
            )

    def test_empty_claims_have_no_frequency_calls(self):
        client = _FakeClient([])
        self.assertEqual(
            get_frequency_scores(client, [], "Prompt", 5, "test-model"), []
        )
        self.assertEqual(client.chat.completions.calls, [])

    def test_conformal_quantile_can_be_augmented_infinity(self):
        data = [
            {"claims": [{"frequency-score": 1.0, "noise": 0.0, "annotation": "Y"}]}
            for _ in range(5)
        ]
        self.assertEqual(compute_threshold(0.05, data, 1.0, "frequency"), float("inf"))

    def test_empty_calibration_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty calibration set"):
            compute_threshold(0.1, [], 1.0, "frequency")

    def test_empty_claim_entry_has_defined_r_score(self):
        self.assertEqual(
            get_r_score({"claims": []}, "frequency", 1.0), float("-inf")
        )


if __name__ == "__main__":
    unittest.main()
