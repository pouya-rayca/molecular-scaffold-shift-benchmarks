"""Run an unseen-scaffold assessment or a synthetic coverage audit."""

import argparse
import json
from pathlib import Path

from .regression import evaluate
from .study import study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("evaluate", help="evaluate a labeled SMILES dataset")
    split.add_argument("input", type=Path)
    split.add_argument("--seed", type=int, default=19)
    split.add_argument("--alpha", type=float, default=0.1)
    split.add_argument("--n-calibration", type=int)
    split.add_argument("--n-test", type=int)
    split.add_argument("--ridge-grid", nargs="+", type=float)
    split.add_argument("--floor", type=float, default=0.1)
    sim = commands.add_parser(
        "study", help="simulate paired coverage under distribution shift"
    )
    sim.add_argument("--seed", type=int, default=2026)
    sim.add_argument("--alpha", type=float, default=0.1)
    sim.add_argument("--repeats", type=int, default=1200)
    sim.add_argument("--calibration-count", type=int, default=79)
    options = vars(parser.parse_args())
    try:
        if options.pop("command") == "study":
            result = study(**options)
        else:
            data = json.loads(options.pop("input").read_text())
            result = evaluate(data, **options)
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
