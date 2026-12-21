"""Offline review transitions extracted from a human-in-the-loop exercise.

The original exercise paused a LangGraph workflow for a person's decision.
This module isolates its state transitions; it does not call a language model.
"""

from dataclasses import dataclass, replace


MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class ReviewState:
    """A draft and decisions already made about it."""

    topic: str
    draft: str
    feedbacks: tuple[str, ...] = ()
    attempts: int = 0
    approved: bool = False


def next_step(state: ReviewState) -> str:
    """Continue drafting until approved or the review limit is reached."""
    if state.approved or state.attempts >= MAX_ATTEMPTS:
        return "finalize"
    return "draft"


def record_review(state: ReviewState, *, approved: bool, feedback: str = "") -> ReviewState:
    """Record one decision without changing the input state."""
    if next_step(state) == "finalize":
        raise ValueError("Review is already complete")
    if not isinstance(approved, bool) or not isinstance(feedback, str):
        raise TypeError("approved must be a bool and feedback must be text")
    feedback = feedback.strip()
    feedbacks = state.feedbacks + ((feedback,) if feedback else ())
    return replace(state, approved=approved, feedbacks=feedbacks, attempts=state.attempts + 1)


def final_message(state: ReviewState) -> str:
    """Return the approved draft or the reason for stopping."""
    if next_step(state) != "finalize":
        raise ValueError("Review is not complete")
    if state.approved:
        return state.draft
    reasons = " / ".join(state.feedbacks) or "(사유 없음)"
    return f"{MAX_ATTEMPTS}회 시도 후 중단. 누적 사유: {reasons}"
