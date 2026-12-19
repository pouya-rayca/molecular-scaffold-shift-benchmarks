"""Generate the grouped kernel input for the nested validation command."""

import json
import sys

from scaffoldshift.model import encode

if __name__ == "__main__":
    data = json.load(sys.stdin)
    kernel, groups = encode(data["smiles"])
    json.dump(
        {
            "kernel": kernel.tolist(),
            "groups": groups.tolist(),
            "y": data["y"],
            "ridge_grid": [0.01, 0.1, 1.0, 10.0],
        },
        sys.stdout,
        allow_nan=False,
    )
