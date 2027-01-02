"""Recompute and check all ten propagations for the local FCI refinement study."""

import os

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
import json
from pathlib import Path

from audit import audit
from refine import HERE, run

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE.parents[1] / "35_beh2_phase" / "data")
    cli.add_argument("--out", type=Path, default=HERE / "outputs")
    args = cli.parse_args()
    for divisor, radius, shifted in [
        (2, 0.12, False),
        (3, 0.12, False),
        (4, 0.12, False),
        (3, 0.08, False),
        (3, 0.12, True),
    ]:
        for positive in (False, True):
            run(
                argparse.Namespace(
                    data=args.data,
                    out=args.out,
                    divisor=divisor,
                    chunks=3,
                    positive=positive,
                    radius=radius,
                    shifted=shifted,
                )
            )
    summary = audit(args.out, args.data)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
