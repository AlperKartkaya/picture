"""Repeated-seed summaries for the M4 prediction and M5 cost protocol.

This module deliberately keeps the replication study descriptive. It repeats the
existing M4 evaluator, applies the existing M5 context-cost audit, and reports
paired seed-level values plus simple mean/sample-standard-deviation/min/max
summaries. It does not tune seeds or perform a significance test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from predictive_comm.data import collect_tracking_trajectories

from .m4_learned import evaluate_m4_learned_communication
from .m5_cost import audit_receiver_context_cost

B4_NAME = "B4 fixed learned bottleneck"
B6_NAME = "B6 receiver-conditioned learned message"
ABLATION_CONDITIONS = ("normal_message", "zero_message", "shuffled_message")


@dataclass(frozen=True)
class M5SeedReplication:
    """Descriptive repeated-seed evidence for the M4/M5 protocol."""

    source_config: str
    seeds: tuple[int, ...]
    context_refresh_frequency: float
    float_bytes: int
    per_seed: tuple[dict[str, Any], ...]
    baseline_summaries: tuple[dict[str, Any], ...]
    paired_b4_b6: dict[str, Any]
    message_ablation_summaries: tuple[dict[str, Any], ...]
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the complete replication study as JSON-friendly data."""
        return {
            "milestone": "M5",
            "study": "repeated_seed_replication",
            "source_config": self.source_config,
            "seeds": list(self.seeds),
            "seed_count": len(self.seeds),
            "context_refresh_frequency": self.context_refresh_frequency,
            "float_bytes": self.float_bytes,
            "protocol": {
                "target": "next target position (x, y)",
                "metric": "two-coordinate mean absolute error",
                "primary_subset": "sender-visible and receiver-blind validation steps",
                "summary_statistics": (
                    "mean, sample standard deviation, minimum, maximum"
                ),
                "paired_comparison": (
                    "B6 focused MAE minus B4 focused MAE; negative means B6 is lower"
                ),
            },
            "per_seed": list(self.per_seed),
            "baseline_summaries": list(self.baseline_summaries),
            "paired_b4_b6": self.paired_b4_b6,
            "message_ablation_summaries": list(self.message_ablation_summaries),
            "assumptions": list(self.assumptions),
        }


def summarize_m5_seed_replication(
    seed_metrics: Sequence[Mapping[str, Any]],
    *,
    source_config: str,
    context_refresh_frequency: float = 1.0,
    float_bytes: int | None = None,
) -> M5SeedReplication:
    """Aggregate independently recorded M4 metrics without rerunning models."""
    if len(seed_metrics) < 2:
        raise ValueError("repeated-seed replication requires at least two seeds")

    seeds = tuple(int(metrics["seed"]) for metrics in seed_metrics)
    if len(set(seeds)) != len(seeds):
        raise ValueError("repeated-seed replication requires unique seeds")

    audits = [
        audit_receiver_context_cost(
            metrics,
            source_metrics_path=f"M4 metrics for seed {seed}",
            context_refresh_frequency=context_refresh_frequency,
            float_bytes=float_bytes,
        )
        for seed, metrics in zip(seeds, seed_metrics, strict=True)
    ]
    baseline_names = tuple(row.name for row in audits[0].rows)
    if not baseline_names:
        raise ValueError("replication metrics contain no baselines")

    per_seed: list[dict[str, Any]] = []
    for seed, metrics, audit in zip(seeds, seed_metrics, audits, strict=True):
        baseline_by_name = {row.name: row for row in audit.rows}
        if tuple(baseline_by_name) != baseline_names:
            raise ValueError("all seed runs must contain the same baseline names")
        raw_baselines = metrics["baselines"]
        raw_by_name = {str(item["name"]): item for item in raw_baselines}
        visibility = metrics.get("visibility", {})
        per_seed.append(
            {
                "seed": seed,
                "focused_steps": int(
                    visibility.get(
                        "validation_sender_only_steps",
                        raw_by_name[baseline_names[0]]["complementary_steps"],
                    )
                ),
                "evaluated_steps": int(
                    raw_by_name[baseline_names[0]]["evaluated_steps"]
                ),
                "baselines": [
                    {
                        "name": name,
                        "measured_payload_bytes_per_step": baseline_by_name[
                            name
                        ].measured_payload_bytes_per_step,
                        "effective_bytes_per_step": baseline_by_name[
                            name
                        ].effective_bytes_per_step,
                        "focused_mae": baseline_by_name[
                            name
                        ].complementary_position_mae,
                        "all_step_mae": baseline_by_name[name].position_mae,
                        "focused_steps": int(raw_by_name[name]["complementary_steps"]),
                    }
                    for name in baseline_names
                ],
                "message_analysis": _copy_message_analysis(
                    metrics.get("message_analysis", {})
                ),
            }
        )

    baseline_summaries = tuple(
        _summarize_baseline(name, per_seed) for name in baseline_names
    )
    paired_b4_b6 = _paired_b4_b6(per_seed)
    message_ablation_summaries = tuple(
        _summarize_ablation(condition, per_seed)
        for condition in ABLATION_CONDITIONS
        if any(condition in run["message_analysis"] for run in per_seed)
    )
    resolved_float_bytes = audits[0].float_bytes
    return M5SeedReplication(
        source_config=source_config,
        seeds=seeds,
        context_refresh_frequency=float(context_refresh_frequency),
        float_bytes=resolved_float_bytes,
        per_seed=tuple(per_seed),
        baseline_summaries=baseline_summaries,
        paired_b4_b6=paired_b4_b6,
        message_ablation_summaries=message_ablation_summaries,
        assumptions=(
            (
                "Each seed reruns the same M4 task, episode split, model, losses, "
                "and training schedule."
            ),
            (
                "The summary is descriptive; five seeds are not treated as a "
                "significance test or generalization proof."
            ),
            (
                "M5 effective bytes add expected receiver-context payload to M4 "
                "measurements without changing predictions."
            ),
            (
                "Per-seed JSON values are retained so aggregate numbers can be "
                "inspected rather than cherry-picked."
            ),
        ),
    )


def evaluate_m5_seed_replication(
    seeds: Sequence[int],
    *,
    source_config: str,
    context_refresh_frequency: float = 1.0,
    episodes: int = 128,
    horizon: int = 32,
    sensor_range: float = 0.6,
    sender_index: int = 0,
    receiver_index: int = 1,
    dt: float = 0.1,
    world_limit: float = 2.0,
    float_bytes: int = 4,
    bottleneck_dim: int = 7,
    message_dim: int | None = 7,
    observation_dim: int = 7,
    action_dim: int = 2,
    embedding_dim: int = 32,
    latent_dim: int = 64,
    world_model_epochs: int = 20,
    world_model_learning_rate: float = 1e-3,
    fusion_epochs: int = 250,
    fusion_learning_rate: float = 3e-3,
    complementary_weight: float = 8.0,
    validation_fraction: float = 0.25,
    device: str = "cpu",
) -> M5SeedReplication:
    """Run the same M4 evaluator for each seed and aggregate the results."""
    _validate_seeds(seeds)
    seed_metrics: list[dict[str, Any]] = []
    for seed in seeds:
        trajectories = collect_tracking_trajectories(
            episodes=episodes,
            horizon=horizon,
            seed=int(seed),
            environment={
                "sensor_range": sensor_range,
                "dt": dt,
                "world_limit": world_limit,
            },
        )
        evaluation = evaluate_m4_learned_communication(
            trajectories,
            sender_index=sender_index,
            receiver_index=receiver_index,
            dt=dt,
            float_bytes=float_bytes,
            observation_dim=observation_dim,
            action_dim=action_dim,
            embedding_dim=embedding_dim,
            latent_dim=latent_dim,
            bottleneck_dim=bottleneck_dim,
            message_dim=message_dim,
            world_model_epochs=world_model_epochs,
            world_model_learning_rate=world_model_learning_rate,
            fusion_epochs=fusion_epochs,
            fusion_learning_rate=fusion_learning_rate,
            complementary_weight=complementary_weight,
            validation_fraction=validation_fraction,
            seed=int(seed),
            device=device,
        )
        metrics = evaluation.comparison.to_dict()
        metrics["seed"] = int(seed)
        seed_metrics.append(metrics)
    return summarize_m5_seed_replication(
        seed_metrics,
        source_config=source_config,
        context_refresh_frequency=context_refresh_frequency,
        float_bytes=float_bytes,
    )


def _validate_seeds(seeds: Sequence[int]) -> None:
    if len(seeds) < 2:
        raise ValueError("repeated-seed replication requires at least two seeds")
    if len(set(int(seed) for seed in seeds)) != len(seeds):
        raise ValueError("repeated-seed replication requires unique seeds")
    if any(int(seed) < 0 for seed in seeds):
        raise ValueError("replication seeds must be non-negative")


def _summary(values: Sequence[float]) -> dict[str, Any]:
    numeric = np.asarray(values, dtype=np.float64)
    if numeric.size < 2 or not np.all(np.isfinite(numeric)):
        raise ValueError("replication summaries require at least two finite values")
    return {
        "count": int(numeric.size),
        "mean": float(np.mean(numeric)),
        "sample_std": float(np.std(numeric, ddof=1)),
        "minimum": float(np.min(numeric)),
        "maximum": float(np.max(numeric)),
    }


def _summarize_baseline(
    name: str, per_seed: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    rows = [
        next(row for row in run["baselines"] if row["name"] == name) for run in per_seed
    ]
    return {
        "name": name,
        "measured_payload_bytes_per_step": float(
            rows[0]["measured_payload_bytes_per_step"]
        ),
        "effective_bytes_per_step": float(rows[0]["effective_bytes_per_step"]),
        "focused_mae": _summary([float(row["focused_mae"]) for row in rows]),
        "all_step_mae": _summary([float(row["all_step_mae"]) for row in rows]),
        "focused_steps": _summary([float(row["focused_steps"]) for row in rows]),
    }


def _paired_b4_b6(per_seed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = []
    for run in per_seed:
        b4 = next(row for row in run["baselines"] if row["name"] == B4_NAME)
        b6 = next(row for row in run["baselines"] if row["name"] == B6_NAME)
        values.append(
            {
                "seed": run["seed"],
                "b4_focused_mae": float(b4["focused_mae"]),
                "b6_focused_mae": float(b6["focused_mae"]),
                "difference_b6_minus_b4": float(b6["focused_mae"] - b4["focused_mae"]),
            }
        )
    differences = [row["difference_b6_minus_b4"] for row in values]
    return {
        "left": B4_NAME,
        "right": B6_NAME,
        "difference_definition": "B6 focused MAE - B4 focused MAE",
        "interpretation": "negative means B6 has lower focused error on that seed",
        "per_seed": values,
        "difference": _summary(differences),
        "b6_lower_error_count": int(sum(value < 0 for value in differences)),
        "ties": int(sum(value == 0 for value in differences)),
    }


def _summarize_ablation(
    condition: str, per_seed: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    values = [run["message_analysis"][condition] for run in per_seed]
    return {
        "condition": condition,
        "focused_mae": _summary(
            [float(value["complementary_position_mae"]) for value in values]
        ),
        "all_step_mae": _summary([float(value["position_mae"]) for value in values]),
    }


def _copy_message_analysis(value: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Keep only the stable prediction fields needed for replication summaries."""
    return {
        condition: {
            "complementary_position_mae": float(values["complementary_position_mae"]),
            "position_mae": float(values["position_mae"]),
        }
        for condition, values in value.items()
        if condition in ABLATION_CONDITIONS and isinstance(values, Mapping)
    }
