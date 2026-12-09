"""Plot a Ramachandran density map and optionally compare it with a reference."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from _periodic_plot import ANGLE_COLUMNS, PI, read_columns, torsion_axes, wrap


def histogram(path, edges, center):
    angles = wrap(read_columns(path, ANGLE_COLUMNS), center)
    counts, _, _ = np.histogram2d(*angles.T, bins=edges)
    return counts / counts.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="Generated phi_rad,psi_rad CSV")
    parser.add_argument("--reference", type=Path, help="Held-out torsions in the same format")
    parser.add_argument("--bins", type=int, default=24, help="Number of bins along each axis")
    parser.add_argument("--center-deg", type=float, nargs=2, default=(0, 0),
                        metavar=("PHI", "PSI"), help="Center of the angular chart in degrees")
    parser.add_argument("--output", type=Path, default=Path("density.png"))
    args = parser.parse_args()
    if args.bins < 2 or not np.isfinite(args.center_deg).all():
        parser.error("use at least two bins and finite chart centers")

    center = np.deg2rad(np.fmod(args.center_deg, 360.0))
    edges = tuple(np.linspace(c - PI, c + PI, args.bins + 1) for c in center)
    try:
        samples = histogram(args.samples, edges, center)
        reference = histogram(args.reference, edges, center) if args.reference else None
    except (OSError, ValueError) as error:
        parser.error(str(error))

    ncols = 1 if reference is None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.6), layout="constrained",
                             squeeze=False)
    axes = axes[0]
    area = (2 * PI / args.bins) ** 2
    densities = [samples / area]
    titles = ["Generated"]
    if reference is not None:
        densities.append(reference / area)
        titles.append("Reference")
    scale = Normalize(0, max(density.max() for density in densities))
    for ax, density, title in zip(axes, densities, titles):
        image = ax.pcolormesh(*edges, density.T, cmap="viridis", norm=scale)
        ax.set_title(title)
        torsion_axes(ax, center)
    fig.colorbar(image, ax=list(axes[:len(densities)]), label=r"Density (rad$^{-2}$)")

    if reference is not None:
        delta = (samples - reference) / area
        limit = max(np.abs(delta).max(), np.finfo(float).eps)
        error_map = axes[2].pcolormesh(*edges, delta.T, cmap="RdBu_r", vmin=-limit, vmax=limit)
        fig.colorbar(error_map, ax=axes[2], label=r"Density difference (rad$^{-2}$)")
        tv = 0.5 * np.abs(samples - reference).sum()
        axes[2].set_title(f"Generated − reference · TV {tv:.3f}")
        torsion_axes(axes[2], center)
        print(f"Histogram total variation ({args.bins} × {args.bins} bins): {tv:.6f}")

    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
