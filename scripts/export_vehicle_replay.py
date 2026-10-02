"""Export a fixed held-out episode for the Three.js learned-model inspector."""

import argparse
from pathlib import Path

from predictive_comm.demo.vehicle_replay import write_vehicle_replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=Path("experiments/artifacts/vehicle_predictive")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("demo/data/vehicle-evidence.json")
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    replay = write_vehicle_replay(args.run_dir, args.output, seed=args.seed)
    print(f"Exported {len(replay['frames'])} actual model frames: {args.output}")
    print(replay["metadata"]["display_rule"])


if __name__ == "__main__":
    main()
