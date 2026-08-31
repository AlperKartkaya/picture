"""Small, explicit M2 communication baselines.

M2 intentionally evaluates communication before introducing a learned message
policy.  The no-communication baseline maintains the receiver's last locally
observed target position.  The comparison baseline sends an ideal structured
track containing target position and velocity.  The latter reads the recorded
diagnostic state, so it is an oracle/upper-bound experiment rather than a
realistic sensor implementation; that boundary is part of the result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from predictive_comm.data import TrajectoryBatch


@dataclass(frozen=True)
class CommunicationBaselineResult:
    """Prediction and traffic measurements for one communication baseline."""

    name: str
    message_bytes: int
    messages_sent: int
    evaluated_steps: int
    position_mae: float
    position_mse: float
    complementary_steps: int
    complementary_position_mae: float
    complementary_position_mse: float

    @property
    def total_bytes(self) -> int:
        """Total payload bytes over evaluated transitions."""
        return self.message_bytes * self.messages_sent

    @property
    def bytes_per_evaluated_step(self) -> float:
        """Average payload bytes per evaluated transition."""
        if self.evaluated_steps == 0:
            return 0.0
        return self.total_bytes / self.evaluated_steps

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-friendly values for experiment artifacts."""
        values = asdict(self)
        values.update(
            total_bytes=self.total_bytes,
            bytes_per_evaluated_step=self.bytes_per_evaluated_step,
        )
        return values


@dataclass(frozen=True)
class CommunicationComparison:
    """A reproducible B0 versus structured-state comparison."""

    sender_index: int
    receiver_index: int
    dt: float
    float_bytes: int
    sender_visible_steps: int
    receiver_visible_steps: int
    receiver_blind_steps: int
    sender_only_steps: int
    baselines: tuple[CommunicationBaselineResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the comparison in a serializable form."""
        return {
            "sender_index": self.sender_index,
            "receiver_index": self.receiver_index,
            "dt": self.dt,
            "float_bytes": self.float_bytes,
            "visibility": {
                "sender_visible_steps": self.sender_visible_steps,
                "receiver_visible_steps": self.receiver_visible_steps,
                "receiver_blind_steps": self.receiver_blind_steps,
                "sender_only_steps": self.sender_only_steps,
            },
            "baselines": [baseline.to_dict() for baseline in self.baselines],
        }

    def baseline(self, name: str) -> CommunicationBaselineResult:
        """Look up a named baseline, raising a useful error when absent."""
        for baseline in self.baselines:
            if baseline.name == name:
                return baseline
        raise KeyError(f"unknown communication baseline: {name}")


def evaluate_structured_communication(
    trajectories: TrajectoryBatch,
    *,
    sender_index: int = 0,
    receiver_index: int = 1,
    dt: float = 0.1,
    float_bytes: int = 4,
) -> CommunicationComparison:
    """Compare causal no-communication against ideal structured state sharing.

    The metric is one-step target-position prediction. At each transition the
    receiver predicts ``target_position[t + 1]``. B0 uses the receiver's last
    target position observed locally and assumes it remains stationary. B2
    sends ``[target_x, target_y, target_velocity_x, target_velocity_y]`` on
    every transition, which costs four ``float32`` values (16 bytes by
    default). The complementary subset (sender visible, receiver blind) is
    reported separately because it isolates information the sender can have
    that the receiver lacks.
    """
    if trajectories.num_agents < 2:
        raise ValueError("M2 comparison requires at least two agents")
    if not 0 <= sender_index < trajectories.num_agents:
        raise ValueError("sender_index is out of range")
    if not 0 <= receiver_index < trajectories.num_agents:
        raise ValueError("receiver_index is out of range")
    if sender_index == receiver_index:
        raise ValueError("sender_index and receiver_index must differ")
    if dt <= 0 or float_bytes <= 0:
        raise ValueError("dt and float_bytes must be positive")

    observations = trajectories.observations
    ground_truth = trajectories.ground_truth_state
    visibility = trajectories.visibility
    current_target = ground_truth[..., :2]
    target_velocity = ground_truth[..., 2:4]
    next_target = current_target + target_velocity * np.float32(dt)

    no_comm_estimates = np.zeros_like(next_target)
    for episode in range(trajectories.num_episodes):
        last_known: np.ndarray | None = None
        for step in range(trajectories.horizon):
            receiver_observation = observations[episode, step, receiver_index]
            if visibility[episode, step, receiver_index]:
                last_known = receiver_observation[:2] + receiver_observation[4:6]
            if last_known is not None:
                no_comm_estimates[episode, step] = last_known

    structured_estimates = next_target.copy()
    all_mask = np.ones(visibility.shape[:2], dtype=bool)
    complementary_mask = (
        visibility[:, :, sender_index] & ~visibility[:, :, receiver_index]
    )

    no_comm = _result(
        name="B0 no communication",
        estimate=no_comm_estimates,
        target=next_target,
        all_mask=all_mask,
        complementary_mask=complementary_mask,
        message_bytes=0,
        messages_sent=0,
    )
    structured = _result(
        name="B2 ideal structured state",
        estimate=structured_estimates,
        target=next_target,
        all_mask=all_mask,
        complementary_mask=complementary_mask,
        message_bytes=4 * float_bytes,
        messages_sent=int(all_mask.sum()),
    )

    return CommunicationComparison(
        sender_index=sender_index,
        receiver_index=receiver_index,
        dt=float(dt),
        float_bytes=int(float_bytes),
        sender_visible_steps=int(visibility[:, :, sender_index].sum()),
        receiver_visible_steps=int(visibility[:, :, receiver_index].sum()),
        receiver_blind_steps=int((~visibility[:, :, receiver_index]).sum()),
        sender_only_steps=int(complementary_mask.sum()),
        baselines=(no_comm, structured),
    )


def _result(
    *,
    name: str,
    estimate: np.ndarray,
    target: np.ndarray,
    all_mask: np.ndarray,
    complementary_mask: np.ndarray,
    message_bytes: int,
    messages_sent: int,
) -> CommunicationBaselineResult:
    all_errors = estimate - target
    complementary_errors = all_errors[complementary_mask]
    if complementary_errors.size == 0:
        complementary_mae = float("nan")
        complementary_mse = float("nan")
    else:
        complementary_mae = float(np.mean(np.abs(complementary_errors)))
        complementary_mse = float(np.mean(np.square(complementary_errors)))
    return CommunicationBaselineResult(
        name=name,
        message_bytes=message_bytes,
        messages_sent=messages_sent,
        evaluated_steps=int(all_mask.sum()),
        position_mae=float(np.mean(np.abs(all_errors[all_mask]))),
        position_mse=float(np.mean(np.square(all_errors[all_mask]))),
        complementary_steps=int(complementary_mask.sum()),
        complementary_position_mae=complementary_mae,
        complementary_position_mse=complementary_mse,
    )
