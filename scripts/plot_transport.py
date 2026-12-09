"""Plot traced ODE trajectories on the torus and as unwrapped time series."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from _periodic_plot import ANGLE_COLUMNS, TAU, read_columns, torsion_axes, wrap


def read_paths(path):
    columns = ("sample", "time", *ANGLE_COLUMNS)
    ids, times, phi, psi = read_columns(path, columns).T
    paths = []
    for sample_id in np.unique(ids):
        mask = ids == sample_id
        order = np.argsort(times[mask])
        time = times[mask][order]
        if len(time) < 2 or time[0] < 0 or time[-1] > 1 or np.any(np.diff(time) <= 0):
            raise ValueError(f"{path}: sample {sample_id:g} needs increasing times in [0, 1]")
        angles = wrap(np.column_stack((phi[mask][order], psi[mask][order])))
        paths.append((time, angles))
    return paths


def periodic_segments(angles):
    starts = angles[:-1]
    ends = starts + wrap(np.diff(angles, axis=0))
    segments = np.stack((starts, ends), axis=1)
    # A crossing appears as clipped segments on both sides of the chart.
    offsets = TAU * np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    return (segments[None, :, :, :] + offsets[:, None, None, :]).reshape(-1, 2, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="CSV produced by Rust sample --trace")
    parser.add_argument("--max-paths", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("transport.png"))
    args = parser.parse_args()
    if args.max_paths < 1:
        parser.error("--max-paths must be positive")
    try:
        paths = read_paths(args.trace)[:args.max_paths]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    fig = plt.figure(figsize=(11, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.25, 1))
    phase = fig.add_subplot(grid[:, 0])
    phi_axis = fig.add_subplot(grid[0, 1])
    psi_axis = fig.add_subplot(grid[1, 1], sharex=phi_axis)
    segments = np.concatenate([periodic_segments(angles) for _, angles in paths])
    mid_times = np.concatenate([np.tile((t[:-1] + t[1:]) / 2, 9) for t, _ in paths])
    lines = LineCollection(segments, cmap="plasma", norm=Normalize(0, 1), linewidths=1.4)
    lines.set_array(mid_times)
    phase.add_collection(lines)
    for step, marker, color, label in [(0, "o", "#242424", "Start"), (-1, "x", "#ad3e22", "End")]:
        endpoints = np.array([angles[step] for _, angles in paths])
        phase.scatter(*endpoints.T, marker=marker, color=color, label=label, s=20, zorder=3)
    torsion_axes(phase)
    phase.set_title("Paths on the torus")
    phase.legend(loc="upper right")
    fig.colorbar(lines, ax=phase, label="ODE time")

    for time, angles in paths:
        phi, psi = np.unwrap(angles, axis=0).T
        line, = phi_axis.plot(time, phi, linewidth=1)
        psi_axis.plot(time, psi, color=line.get_color(), linewidth=1)
    phi_axis.set(title="Unwrapped angles", ylabel=r"$\phi$ (rad)")
    phi_axis.tick_params(labelbottom=False)
    psi_axis.set(xlabel="ODE time", ylabel=r"$\psi$ (rad)", xlim=(0, 1))
    for ax in (phi_axis, psi_axis):
        ax.grid(alpha=0.25)

    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
