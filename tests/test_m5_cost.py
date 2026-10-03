import json

import pytest

from predictive_comm.evaluation import audit_receiver_context_cost


def _m4_metrics() -> dict:
    return {
        "git_commit": "abc123",
        "float_bytes": 4,
        "baselines": [
            {
                "name": "B0 no communication",
                "bytes_per_evaluated_step": 0.0,
                "messages_sent": 0,
                "evaluated_steps": 10,
                "total_bytes": 0,
                "complementary_position_mae": 0.3,
                "position_mae": 0.3,
            },
            {
                "name": "B5 explicit innovation/residual",
                "bytes_per_evaluated_step": 8.0,
                "messages_sent": 10,
                "evaluated_steps": 10,
                "total_bytes": 80,
                "complementary_position_mae": 0.1,
                "position_mae": 0.1,
            },
            {
                "name": "B6 receiver-conditioned learned message",
                "bytes_per_evaluated_step": 28.0,
                "messages_sent": 10,
                "evaluated_steps": 10,
                "total_bytes": 280,
                "complementary_position_mae": 0.05,
                "position_mae": 0.05,
            },
        ],
    }


def test_default_audit_charges_context_only_to_b5_and_b6() -> None:
    audit = audit_receiver_context_cost(
        _m4_metrics(), source_metrics_path="m4_metrics.json"
    )

    b0 = audit.row("B0 no communication")
    b5 = audit.row("B5 explicit innovation/residual")
    b6 = audit.row("B6 receiver-conditioned learned message")

    assert b0.effective_bytes_per_step == 0.0
    assert b5.context_dimensions == 2
    assert b5.context_bytes_per_refresh == 8
    assert b5.effective_bytes_per_step == 16.0
    assert b5.effective_total_bytes == 160.0
    assert b6.context_dimensions == 9
    assert b6.context_bytes_per_refresh == 36
    assert b6.effective_bytes_per_step == 64.0
    assert b6.effective_total_bytes == 640.0


def test_zero_refresh_frequency_reproduces_m4_measured_costs() -> None:
    audit = audit_receiver_context_cost(
        _m4_metrics(),
        source_metrics_path="m4_metrics.json",
        context_refresh_frequency=0,
    )

    for row in audit.rows:
        assert row.effective_bytes_per_step == row.measured_payload_bytes_per_step
        assert row.effective_total_bytes == row.measured_total_payload_bytes


@pytest.mark.parametrize("frequency", [-0.01, 1.01])
def test_context_refresh_frequency_must_be_a_probability(frequency: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        audit_receiver_context_cost(
            _m4_metrics(),
            source_metrics_path="m4_metrics.json",
            context_refresh_frequency=frequency,
        )


def test_audit_serializes_to_json_without_custom_encoding() -> None:
    audit = audit_receiver_context_cost(
        _m4_metrics(), source_metrics_path="m4_metrics.json"
    )

    encoded = json.dumps(audit.to_dict())
    decoded = json.loads(encoded)

    assert decoded["milestone"] == "M5"
    assert decoded["audit"] == "receiver_context_cost"
    assert decoded["rows"][1]["effective_bytes_per_step"] == 16.0


@pytest.mark.parametrize(
    "name",
    [
        "B0 no communication",
        "B1 raw observation sharing",
        "B2 sender structured state",
        "B3 full world representation",
        "B4 fixed learned bottleneck",
    ],
)
def test_known_unconditioned_baselines_keep_measured_cost(name: str) -> None:
    metrics = _m4_metrics()
    metrics["baselines"] = [dict(metrics["baselines"][0], name=name)]
    audit = audit_receiver_context_cost(metrics, source_metrics_path="m4_metrics.json")
    assert audit.float_bytes == 4
    assert audit.row(name).context_dimensions == 0
    assert audit.row(name).effective_bytes_per_step == 0


def test_unknown_baseline_cannot_silently_receive_free_context() -> None:
    metrics = _m4_metrics()
    metrics["baselines"][-1]["name"] += " TYPO"
    with pytest.raises(ValueError, match="unknown M4 baseline"):
        audit_receiver_context_cost(metrics, source_metrics_path="m4_metrics.json")


def test_missing_float_width_requires_metadata_or_explicit_override() -> None:
    metrics = _m4_metrics()
    del metrics["float_bytes"]
    with pytest.raises(ValueError, match="float_bytes"):
        audit_receiver_context_cost(metrics, source_metrics_path="m4_metrics.json")
    audit = audit_receiver_context_cost(
        metrics, source_metrics_path="m4_metrics.json", float_bytes=4
    )
    assert (
        audit.row("B6 receiver-conditioned learned message").effective_bytes_per_step
        == 64
    )
