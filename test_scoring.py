"""Regression cases covering the original format error and obvious contradictions."""
import unittest
from scoring import answer_correct, score_answer


class FactualScoreTests(unittest.TestCase):
    def test_sentence_with_correct_fact(self):
        self.assertTrue(answer_correct("NTFS (New Technology File System) was developed by Microsoft.", ["Microsoft"]))

    def test_bounded_alias_and_markdown(self):
        self.assertTrue(answer_correct("**Microsoft**.", ["Microsoft"]))
        self.assertFalse(answer_correct("Microsoftish", ["Microsoft"]))
        self.assertFalse(answer_correct("Yorkshire", ["York"]))

    def test_explicit_negations_do_not_count(self):
        for text in ["IBM, not Microsoft.", "Not in Paris.", "NTFS was not developed by Microsoft.",
                     "Microsoft did not develop NTFS.", "Microsoft is incorrect.", "It wasn't Microsoft."]:
            gold = ["Paris"] if "Paris" in text else ["Microsoft"]
            with self.subTest(text=text):
                self.assertFalse(answer_correct(text, gold))

    def test_corrected_contrast(self):
        self.assertTrue(answer_correct("Microsoft, not IBM.", ["Microsoft"], ["IBM"]))
        self.assertTrue(answer_correct("Microsoft rather than IBM.", ["Microsoft"], ["IBM"]))
        self.assertTrue(answer_correct("Not IBM; Microsoft.", ["Microsoft"], ["IBM"]))

    def test_uncertain_and_mixed_answers(self):
        for text in ["Maybe Microsoft.", "Perhaps Microsoft.", "It could be Microsoft.", "Microsoft or IBM."]:
            with self.subTest(text=text):
                r = score_answer(text, ["Microsoft"], ["IBM"])
                self.assertFalse(r["correct"])
                self.assertTrue(r["needs_review"])

    def test_location_qualifiers_and_contained_names(self):
        self.assertTrue(answer_correct("Warsaw, Poland", ["Warsaw"], ["Paris"]))
        self.assertTrue(answer_correct("New York City", ["New York City"], ["York"]))


if __name__ == "__main__":
    unittest.main()
