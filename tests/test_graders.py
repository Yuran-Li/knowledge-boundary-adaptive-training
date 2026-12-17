import os
import unittest
from src.graders.math_grade import grade_math


class MathGraderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(math_verify_python=os.environ['KBAT_VERIFY_PYTHON'],
                          parsing_timeout=5, verify_timeout=5, subprocess_timeout=45)

    def test_correct_incorrect_and_extraction_failure(self):
        correct = grade_math("2", "The total is \\boxed{2}.", self.config)
        self.assertEqual(correct["grading_status"], "correct")
        self.assertTrue(correct["is_correct"])
        wrong = grade_math("2", "The total is \\boxed{3}.", self.config)
        self.assertEqual(wrong["grading_status"], "incorrect")
        self.assertFalse(wrong["is_correct"])
        missing = grade_math("2", "I cannot solve this.", self.config)
        self.assertEqual(missing["grading_status"], "no_complete_answer")
        self.assertFalse(missing["is_correct"])
        self.assertIsNone(missing["grading_details"]["math_correct"])

    def test_equivalent_fraction(self):
        graded = grade_math("1/2", "\\boxed{0.5}", self.config)
        self.assertEqual(graded["grading_status"], "correct", graded)
