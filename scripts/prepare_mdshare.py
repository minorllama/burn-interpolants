"""Convert mdshare's alanine dipeptide backbone-dihedral arrays to CSV."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    splits = {"train": ("arr_0", "arr_1"), "heldout": ("arr_2",)}
    with np.load(args.archive, allow_pickle=False) as archive:
        trajectories = {key: archive[key] for keys in splits.values() for key in keys}
    for key, angles in trajectories.items():
        if angles.ndim != 2 or angles.shape[1] != 2 or angles.shape[0] == 0:
            parser.error(f"{key} must contain a nonempty two-column array")
        if not np.isfinite(angles).all() or np.any(np.abs(angles) > np.pi + 1e-6):
            parser.error(f"{key} must contain finite torsions in [-pi, pi]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, keys in splits.items():
        out = args.output_dir / f"{name}.csv"
        np.savetxt(
            out,
            np.concatenate([trajectories[key] for key in keys]),
            delimiter=",",
            header="phi_rad,psi_rad",
            comments="",
            fmt="%.9g",
        )
        print(out)


if __name__ == "__main__":
    main()
