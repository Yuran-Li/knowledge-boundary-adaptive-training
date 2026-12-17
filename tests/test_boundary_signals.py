import unittest
from src.boundary.logprobs import summarize_token_logprobs


class BoundarySignalTest(unittest.TestCase):
    def test_topk_logprob_does_not_invent_full_entropy(self):
        summary = summarize_token_logprobs(
            [3],
            [{3: {"logprob": -0.1}, 4: {"logprob": -2.0}}],
            requested_k=2,
        )
        self.assertEqual(summary["status"], "top_k_only")
        self.assertIsNone(summary["full_distribution_entropy"])
        self.assertAlmostEqual(summary["mean_chosen_logprob"], -0.1)
        self.assertAlmostEqual(summary["mean_top1_top2_margin"], 1.9)
        missing = summarize_token_logprobs([1], None, 5)
        self.assertEqual(missing["status"], "unavailable")
