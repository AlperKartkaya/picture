"""M5 accounting for receiver context used by M4 conditioned messages.

M4 intentionally treated receiver context as simulator-side free information so
that it could isolate the representation question. M5 does not retrain a model
or simulate a new channel. It reuses the recorded M4 metrics and applies an
explicit counterfactual charge for the context that must be available to the
sender when B5 or B6 is composed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

B5_NAME = "B5 explicit innovation/residual"
B6_NAME = "B6 receiver-conditioned learned message"
B5_CONTEXT_DIM = 2
B6_CONTEXT_DIM = 9


@dataclass(frozen=True)
class M5CostRow:
    """Measured and context-adjusted traffic for one inherited M4 baseline."""

    name: str
    measured_payload_bytes_per_step: float
    context_dimensions: int
    context_bytes_per_refresh: int
    context_bytes_per_step: float
    effective_bytes_per_step: float
    messages_sent: int
    evaluated_steps: int
    measured_total_payload_bytes: int
    effective_total_bytes: float
    complementary_position_mae: float
    position_mae: float

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly accounting and inherited metric fields."""
        return asdict(self)


@dataclass(frozen=True)
class M5CostAudit:
    """A reproducible cost audit over an existing M4 metrics artifact."""

    source_metrics_path: str
    source_git_commit: str
    float_bytes: int
    context_refresh_frequency: float
    rows: tuple[M5CostRow, ...]
    assumptions: tuple[str, ...]

    def row(self, name: str) -> M5CostRow:
        """Look up an audited baseline by its stable M4 name."""
        for row in self.rows:
            if row.name == name:
                return row
        raise KeyError(f"unknown M5 baseline: {name}")

    def to_dict(self) -> dict[str, Any]:
        """Return the complete audit in a JSON-serializable form."""
        return {
            "milestone": "M5",
            "audit": "receiver_context_cost",
            "source_metrics_path": self.source_metrics_path,
            "source_git_commit": self.source_git_commit,
            "float_bytes": self.float_bytes,
            "context_refresh_frequency": self.context_refresh_frequency,
            "context_accounting": {
                "unit": "expected payload bytes per evaluated step",
                "fresh_context_exchange": "context_refresh_frequency times per step",
                "b5_context_dimensions": B5_CONTEXT_DIM,
                "b6_context_dimensions": B6_CONTEXT_DIM,
            },
            "rows": [row.to_dict() for row in self.rows],
            "assumptions": list(self.assumptions),
        }


def audit_receiver_context_cost(
    metrics: Mapping[str, Any],
    *,
    source_metrics_path: str,
    context_refresh_frequency: float = 1.0,
    float_bytes: int | None = None,
) -> M5CostAudit:
    """Apply an explicit context charge to recorded M4 baseline metrics.

    B5 needs two values (the receiver's last-known target estimate) to compose
    its innovation. B6 currently receives all nine receiver-context values used
    by its projection. The default frequency of ``1.0`` represents a fresh
    context exchange for every evaluated transition. A frequency of ``0.0``
    reproduces M4's optimistic free-context accounting.
    """
    if not 0.0 <= context_refresh_frequency <= 1.0:
        raise ValueError("context_refresh_frequency must be between 0 and 1")
    if float_bytes is None and "float_bytes" not in metrics:
        raise ValueError("M4 float_bytes metadata or an explicit override is required")
    resolved_float_bytes = int(
        metrics["float_bytes"] if float_bytes is None else float_bytes
    )
    if resolved_float_bytes <= 0:
        raise ValueError("float_bytes must be positive")
    raw_baselines = metrics.get("baselines")
    if not isinstance(raw_baselines, list) or not raw_baselines:
        raise ValueError("M5 requires a non-empty M4 baselines list")

    rows: list[M5CostRow] = []
    for baseline in raw_baselines:
        if not isinstance(baseline, Mapping):
            raise ValueError("each M4 baseline must be a mapping")
        name = str(baseline["name"])
        dimensions = {
            "B0 no communication": 0,
            "B1 raw observation sharing": 0,
            "B2 sender structured state": 0,
            "B3 full world representation": 0,
            "B4 fixed learned bottleneck": 0,
            B5_NAME: B5_CONTEXT_DIM,
            B6_NAME: B6_CONTEXT_DIM,
        }
        if name not in dimensions:
            raise ValueError(f"unknown M4 baseline: {name}")
        context_dimensions = dimensions[name]
        context_bytes_per_refresh = context_dimensions * resolved_float_bytes
        context_bytes_per_step = context_bytes_per_refresh * context_refresh_frequency
        measured_payload = float(baseline["bytes_per_evaluated_step"])
        evaluated_steps = int(baseline["evaluated_steps"])
        measured_total = int(baseline["total_bytes"])
        effective_per_step = measured_payload + context_bytes_per_step
        effective_total = measured_total + context_bytes_per_step * evaluated_steps
        rows.append(
            M5CostRow(
                name=name,
                measured_payload_bytes_per_step=measured_payload,
                context_dimensions=context_dimensions,
                context_bytes_per_refresh=context_bytes_per_refresh,
                context_bytes_per_step=context_bytes_per_step,
                effective_bytes_per_step=effective_per_step,
                messages_sent=int(baseline["messages_sent"]),
                evaluated_steps=evaluated_steps,
                measured_total_payload_bytes=measured_total,
                effective_total_bytes=effective_total,
                complementary_position_mae=float(
                    baseline["complementary_position_mae"]
                ),
                position_mae=float(baseline["position_mae"]),
            )
        )

    assumptions = (
        "M5 reuses recorded M4 predictions and changes only cost accounting; "
        "no model is retrained.",
        "B5 charges the two-float receiver last-known target estimate needed to "
        "compose its innovation.",
        "B6 charges the full nine-float receiver context currently supplied to "
        "its message projection.",
        "The default frequency assumes a fresh context exchange on every "
        "evaluated step; this is a counterfactual scenario, not a packet trace.",
        "B0--B4 retain their measured payload costs because they do not require "
        "sender-conditioning context.",
    )
    return M5CostAudit(
        source_metrics_path=source_metrics_path,
        source_git_commit=str(metrics.get("git_commit", "unknown")),
        float_bytes=resolved_float_bytes,
        context_refresh_frequency=float(context_refresh_frequency),
        rows=tuple(rows),
        assumptions=assumptions,
    )
