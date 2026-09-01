"""Audit receiver-context traffic using an existing M4 metrics artifact."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from predictive_comm.evaluation import audit_receiver_context_cost


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/communication/m5_cost_audit.yaml"),
    )
    parser.add_argument("--m4-metrics", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text()) or {}
    source_path = args.m4_metrics or Path(config["source_metrics"])
    output_path = args.output or Path(config["output"])
    context_refresh_frequency = float(config.get("context_refresh_frequency", 1.0))
    metrics = json.loads(source_path.read_text())
    audit = audit_receiver_context_cost(
        metrics,
        source_metrics_path=str(source_path),
        context_refresh_frequency=context_refresh_frequency,
    )
    payload = audit.to_dict()
    payload.update(
        {
            "run_at_utc": datetime.now(UTC).isoformat(),
            "config": str(args.config),
            "output_path": str(output_path),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(
        f"M5 receiver-context cost audit: source={source_path}, "
        f"frequency={context_refresh_frequency:.2f}, output={output_path}"
    )
    for row in audit.rows:
        print(
            f"{row.name}: measured={row.measured_payload_bytes_per_step:.1f} "
            f"bytes/step, context={row.context_bytes_per_step:.1f} "
            f"bytes/step, effective={row.effective_bytes_per_step:.1f} bytes/step, "
            f"focused_mae={row.complementary_position_mae:.6f}"
        )


if __name__ == "__main__":
    main()
