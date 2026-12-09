"""Shared CSV and axis conventions for the torsion plots."""

import numpy as np

PI = np.pi
TAU = 2 * PI
ANGLE_COLUMNS = ("phi_rad", "psi_rad")
TICKS = (-PI, -PI / 2, 0, PI / 2, PI)
TICK_LABELS = (r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$")


def wrap(angles, center=0.0):
    return (angles - center + PI) % TAU - PI + center


def read_columns(path, columns):
    rows = np.genfromtxt(
        path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig", ndmin=1
    )
    if rows.dtype.names is None or not set(columns).issubset(rows.dtype.names):
        raise ValueError(f"{path}: expected CSV columns {', '.join(columns)}")
    values = np.column_stack([rows[column] for column in columns])
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected nonempty, finite data")
    return values


def torsion_axes(ax, center=(0.0, 0.0)):
    phi, psi = center
    ax.set(
        xlim=(phi - PI, phi + PI),
        ylim=(psi - PI, psi + PI),
        xlabel=r"$\phi$ (rad)",
        ylabel=r"$\psi$ (rad)",
    )
    if phi == 0.0:
        ax.set_xticks(TICKS, TICK_LABELS)
    if psi == 0.0:
        ax.set_yticks(TICKS, TICK_LABELS)
    ax.set_aspect("equal")
