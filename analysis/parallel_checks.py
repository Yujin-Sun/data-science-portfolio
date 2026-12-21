"""Offline decision logic adapted from a parallel graph exercise.

The original graph runs independent checks before a join.  This module models
their inputs and join without a graph runtime or actual concurrent execution.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Checks:
    within_limit: bool
    has_receipt: bool


def check_limit(amount: int, limit: int = 100_000) -> bool:
    if type(amount) is not int or type(limit) is not int:
        raise TypeError("amount and limit must be integers")
    if amount < 0 or limit < 0:
        raise ValueError("amount and limit must be nonnegative")
    return amount <= limit


def check_receipt(receipt: bool) -> bool:
    if type(receipt) is not bool:
        raise TypeError("receipt must be a boolean")
    return receipt


def merge_checks(checks: Checks) -> str:
    """Return a decision only after both independent checks are supplied."""
    if not isinstance(checks, Checks):
        raise TypeError("both check results are required")
    if type(checks.within_limit) is not bool or type(checks.has_receipt) is not bool:
        raise TypeError("check results must be booleans")
    return "approved" if checks.within_limit and checks.has_receipt else "review"
