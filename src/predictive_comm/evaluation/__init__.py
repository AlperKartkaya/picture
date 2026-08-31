"""Evaluation utilities for communication and prediction experiments."""

from .communication import (
    CommunicationBaselineResult,
    CommunicationComparison,
    evaluate_structured_communication,
)

__all__ = [
    "CommunicationBaselineResult",
    "CommunicationComparison",
    "evaluate_structured_communication",
]
