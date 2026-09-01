import pytest

from predictive_comm.evaluation import summarize_m5_seed_replication
from predictive_comm.visualization import m5_seed_replication_figure


def _m4_metrics(seed: int, b4_mae: float, b6_mae: float) -> dict:
    return {
        "seed": seed,
        "git_commit": f"commit-{seed}",
        "float_bytes": 4,
        "visibility": {"validation_sender_only_steps": 3 + seed},
        "message_analysis": {
            "normal_message": {
                "complementary_position_mae": b6_mae,
                "position_mae": b6_mae + 0.1,
            },
            "zero_message": {
                "complementary_position_mae": 0.25 + seed * 0.01,
                "position_mae": 0.35 + seed * 0.01,
            },
            "shuffled_message": {
                "complementary_position_mae": 0.45 + seed * 0.01,
                "position_mae": 0.55 + seed * 0.01,
            },
        },
        "baselines": [
            {
                "name": "B0 no communication",
                "bytes_per_evaluated_step": 0.0,
                "messages_sent": 0,
                "evaluated_steps": 10,
                "total_bytes": 0,
                "complementary_steps": 3 + seed,
                "complementary_position_mae": 0.3 + seed * 0.01,
                "position_mae": 0.4 + seed * 0.01,
            },
            {
                "name": "B4 fixed learned bottleneck",
                "bytes_per_evaluated_step": 28.0,
                "messages_sent": 10,
                "evaluated_steps": 10,
                "total_bytes": 280,
                "complementary_steps": 3 + seed,
                "complementary_position_mae": b4_mae,
                "position_mae": b4_mae + 0.1,
            },
            {
                "name": "B5 explicit innovation/residual",
                "bytes_per_evaluated_step": 8.0,
                "messages_sent": 10,
                "evaluated_steps": 10,
                "total_bytes": 80,
                "complementary_steps": 3 + seed,
                "complementary_position_mae": 0.1 + seed * 0.01,
                "position_mae": 0.2 + seed * 0.01,
            },
            {
                "name": "B6 receiver-conditioned learned message",
                "bytes_per_evaluated_step": 28.0,
                "messages_sent": 10,
                "evaluated_steps": 10,
                "total_bytes": 280,
                "complementary_steps": 3 + seed,
                "complementary_position_mae": b6_mae,
                "position_mae": b6_mae + 0.1,
            },
        ],
    }


def test_replication_preserves_raw_values_and_reports_paired_costs() -> None:
    replication = summarize_m5_seed_replication(
        [
            _m4_metrics(0, 0.30, 0.20),
            _m4_metrics(1, 0.20, 0.15),
            _m4_metrics(2, 0.25, 0.20),
        ],
        source_config="m4.yaml",
    )

    payload = replication.to_dict()
    assert payload["seeds"] == [0, 1, 2]
    assert payload["seed_count"] == 3
    assert len(payload["per_seed"]) == 3
    b6 = next(
        row
        for row in payload["baseline_summaries"]
        if row["name"] == "B6 receiver-conditioned learned message"
    )
    assert b6["effective_bytes_per_step"] == 64.0
    assert b6["focused_mae"]["mean"] == pytest.approx(0.1833333333)
    assert b6["focused_mae"]["minimum"] == pytest.approx(0.15)
    assert b6["focused_mae"]["maximum"] == pytest.approx(0.20)

    paired = payload["paired_b4_b6"]
    assert paired["b6_lower_error_count"] == 3
    assert paired["ties"] == 0
    assert paired["difference"]["mean"] < 0
    assert "negative means B6" in paired["interpretation"]

    normal = next(
        row
        for row in payload["message_ablation_summaries"]
        if row["condition"] == "normal_message"
    )
    assert normal["focused_mae"]["count"] == 3


def test_replication_can_reproduce_free_context_accounting() -> None:
    replication = summarize_m5_seed_replication(
        [_m4_metrics(0, 0.3, 0.2), _m4_metrics(1, 0.2, 0.15)],
        source_config="m4.yaml",
        context_refresh_frequency=0.0,
    )
    b6 = next(
        row
        for row in replication.to_dict()["baseline_summaries"]
        if row["name"] == "B6 receiver-conditioned learned message"
    )
    assert b6["effective_bytes_per_step"] == 28.0


def test_replication_plot_is_written_from_summary(tmp_path) -> None:
    replication = summarize_m5_seed_replication(
        [_m4_metrics(0, 0.3, 0.2), _m4_metrics(1, 0.2, 0.15)],
        source_config="m4.yaml",
    )

    output = m5_seed_replication_figure(replication, tmp_path / "replication.png")

    assert output.exists()
    assert output.stat().st_size > 0


@pytest.mark.parametrize(
    "metrics",
    [
        [_m4_metrics(0, 0.3, 0.2)],
        [_m4_metrics(0, 0.3, 0.2), _m4_metrics(0, 0.2, 0.1)],
    ],
)
def test_replication_rejects_too_few_or_duplicate_seeds(metrics) -> None:
    with pytest.raises(ValueError, match="at least two|unique"):
        summarize_m5_seed_replication(metrics, source_config="m4.yaml")
