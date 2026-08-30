"""Thin adapter around the maintained MPE2 reference environment.

The adapter intentionally does not copy or modify MPE2 dynamics. Its purpose
is to give project code one import boundary that can be replaced by another
simulator without leaking third-party imports through experiments.
"""

from __future__ import annotations

from mpe2 import simple_reference_v3
from pettingzoo.utils.env import ParallelEnv


def make_mpe2_reference_env(
    *, max_cycles: int = 25, render_mode: str | None = None
) -> ParallelEnv:
    """Create MPE2's two-agent reference task through our adapter boundary.

    MPE2 owns the world dynamics, observation/action spaces, and episode
    semantics. This project owns only the adapter boundary and future
    trajectory/communication instrumentation.
    """
    return simple_reference_v3.parallel_env(
        max_cycles=max_cycles, render_mode=render_mode
    )
