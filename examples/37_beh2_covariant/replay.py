"""Recompute one trajectory and compare each record against the saved reference."""

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from run import CASES, DATA, HERE, OUT, run
from validate import load


def replay(case, folder, data):
    rows = run(case, folder, data)
    expected = load(HERE / "results" / f"{case}.csv")
    if tuple(rows[0]) != expected.dtype.names:
        raise ValueError("Columns changed")
    for key in rows[0]:
        actual = np.array([row[key] for row in rows])
        np.testing.assert_allclose(actual, expected[key], atol=1e-9, rtol=0.0, err_msg=key)
    print("Matched all", len(rows), "samples of", case)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=CASES, default="coarse")
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--data", type=Path, default=DATA)
    args = cli.parse_args()
    replay(args.case, args.out, args.data)
