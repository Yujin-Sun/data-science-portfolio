import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("review_flow", ROOT / "analysis/review_flow.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class ReviewFlowTests(unittest.TestCase):
    def test_approval_returns_draft_and_stops(self):
        initial = module.ReviewState(topic="보고서", draft="첫 초안")
        approved = module.record_review(initial, approved=True)
        self.assertEqual(module.next_step(approved), "finalize")
        self.assertEqual(module.final_message(approved), "첫 초안")
        self.assertEqual(initial.attempts, 0)
        with self.assertRaises(ValueError):
            module.record_review(approved, approved=False)

    def test_feedback_accumulates_and_later_approval_keeps_revised_draft(self):
        state = module.ReviewState(topic="보고서", draft="초안")
        state = module.record_review(state, approved=False, feedback="  근거 보완  ")
        self.assertEqual(module.next_step(state), "draft")
        self.assertEqual(state.feedbacks, ("근거 보완",))
        revised = module.ReviewState(state.topic, "수정 초안", state.feedbacks, state.attempts)
        done = module.record_review(revised, approved=True)
        self.assertEqual(module.final_message(done), "수정 초안")
        self.assertEqual(done.feedbacks, ("근거 보완",))

    def test_three_rejections_stop_even_without_feedback(self):
        state = module.ReviewState(topic="보고서", draft="초안")
        for _ in range(3):
            state = module.record_review(state, approved=False, feedback=" ")
        self.assertEqual(module.next_step(state), "finalize")
        self.assertIn("3회 시도 후 중단", module.final_message(state))
        self.assertIn("사유 없음", module.final_message(state))
        with self.assertRaises(ValueError):
            module.record_review(state, approved=True)

    def test_invalid_or_premature_decisions_are_rejected(self):
        state = module.ReviewState(topic="보고서", draft="초안")
        with self.assertRaises(TypeError):
            module.record_review(state, approved="false")
        with self.assertRaises(ValueError):
            module.final_message(state)


if __name__ == "__main__":
    unittest.main()
