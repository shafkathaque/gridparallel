"""Figures for a study case. Each function returns a Matplotlib figure."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .line import Model
from .system import Case, ParallelSystem

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": BASE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}


def _configurations(case: Case) -> list[tuple[str, str, ParallelSystem]]:
    configs = [
        ("All lines", BLUE, case.system),
        ("All lines, charging ignored", ORANGE, case.system.without_charging()),
    ]
    if len(case.system.lines) > 1:  # losing the only line leaves nothing to solve
        outage = case.system.lines[0].name
        configs.append((f"{outage} out", AQUA, case.system.without_line(outage)))
    return configs


def load_sweep(case: Case) -> Figure:
    """Receiving voltage and efficiency against load for three configurations."""
    configs = _configurations(case)
    top = 0.95 * min(system.max_load_mw(case.pf) for _, _, system in configs)
    loads = np.linspace(top / 100, top, 100)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, color, system in configs:
        points = [system.solve(p, case.pf) for p in loads]
        axes[0].plot(loads, [pt.vr_pu for pt in points], color=color, label=label)
        axes[1].plot(loads, [100 * pt.efficiency for pt in points], color=color)
    axes[0].set(title="Receiving-end voltage", ylabel="|Vr| / |Vs|", xlabel="Load (MW)")
    axes[1].set(title="Transmission efficiency", ylabel="Efficiency (%)", xlabel="Load (MW)")
    fig.legend(loc="outside upper center", ncols=3)
    return fig


def ferranti(case: Case, max_km: float = 600) -> Figure:
    """Open-circuit voltage rise against length, comparing line models."""
    line = case.system.lines[0]
    lengths = np.linspace(5, max_km, 120)
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for model, color, style in (
        (Model.EXACT, BLUE, "-"),
        (Model.NOMINAL_PI, ORANGE, "--"),
        (Model.SHORT, AQUA, "-"),
    ):
        rise = [100 * (1 / abs(replace(line, length_km=km).two_port(model).a) - 1)
                for km in lengths]
        ax.plot(lengths, rise, style, color=color, label=model.value)
    ax.set(title=f"Ferranti effect: no-load voltage rise ({line.name} parameters)",
           xlabel="Line length (km)", ylabel="Rise over sending voltage (%)")
    ax.legend(title="Line model", alignment="left")
    return fig


def current_sharing(case: Case) -> Figure:
    """Sending-end current carried by each line against load."""
    colors = (BLUE, ORANGE, AQUA)
    if len(case.system.lines) > len(colors):
        colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, len(case.system.lines)))
    top = 0.95 * case.system.max_load_mw(case.pf)
    loads = np.linspace(0, top, 100)
    points = [case.system.solve(p, case.pf) for p in loads]
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for i, line in enumerate(case.system.lines):
        ax.plot(loads, [abs(pt.line_is[i]) for pt in points], color=colors[i], label=line.name)
    ax.set(title="Sending-end current by line", xlabel="Load (MW)", ylabel="Current (A)")
    ax.set_ylim(bottom=0)
    ax.legend()
    return fig


def pv_curves(case: Case) -> Figure:
    """PV (nose) curves with every line in service and, if others remain, without the first."""
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for label, color, system in _configurations(case)[::2]:
        limit = system.max_load_mw(case.pf)
        # Quadratic spacing resolves the vertical tangent at the nose.
        loads = limit * (1 - np.linspace(1, 1e-4, 150) ** 2)
        upper = [system.solve(p, case.pf).vr_pu for p in loads]
        lower = [system.solve(p, case.pf, stable=False).vr_pu for p in loads[1:]]
        ax.plot(loads, upper, color=color, label=label)
        ax.plot(loads[1:], lower, "--", color=color)
        ax.plot(limit, upper[-1], "o", color=color, markersize=8, markeredgecolor="white")
        ax.annotate(f"{limit:.0f} MW", (limit, upper[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center")
    ax.margins(x=0.13)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set(title=f"PV curves at pf {case.pf:g} (dashed: unstable branch)",
           xlabel="Load (MW)", ylabel="|Vr| / |Vs|")
    ax.legend(loc="upper right")
    return fig


def phasors(case: Case) -> Figure:
    """Voltage and current phasors at the case load, each panel to its own scale."""
    pt = case.system.solve(case.p_mw, case.pf)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    kv = 1e-3
    drop = pt.vs - pt.vr
    voltage = [(0, pt.vr * kv, BLUE, "Vr"), (0, pt.vs * kv, ORANGE, "Vs"),
               (pt.vr * kv, drop * kv, AQUA, "Vs − Vr")]
    charging = pt.i_sending - pt.i_load
    current = [(0, pt.i_load, BLUE, "I load"), (0, pt.i_sending, ORANGE, "I sending"),
               (pt.i_load, charging, AQUA, "Is − Ir (charging)")]
    for ax, title, unit, arrows in (
        (axes[0], f"Voltages per phase at {case.p_mw:g} MW, pf {case.pf:g}", "kV", voltage),
        (axes[1], f"Currents per phase at {case.p_mw:g} MW, pf {case.pf:g}", "A", current),
    ):
        points = [0j]
        for start, vec, color, label in arrows:
            tip = start + vec
            origin = complex(start)
            ax.quiver(origin.real, origin.imag, vec.real, vec.imag, color=color, angles="xy",
                      scale_units="xy", scale=1, width=0.006, zorder=3)
            ax.plot([], [], color=color,
                    label=f"{label}: {abs(vec):.1f} {unit} ∠ {np.degrees(np.angle(vec)):.1f}°")
            points.append(tip)
        re, im = [z.real for z in points], [z.imag for z in points]
        pad = 0.08 * max(np.ptp(re), np.ptp(im))
        ax.set_xlim(min(re) - pad, max(re) + pad)
        # Same box shape in both panels, so the legends below clear the axis labels.
        mid = (min(im) + max(im)) / 2
        half = max(np.ptp(im) / 2 + pad, 0.3 * (np.ptp(re) + 2 * pad))
        ax.set_ylim(mid - half, mid + half)
        ax.set_aspect("equal", adjustable="box")
        ax.set(title=title, xlabel=f"Real ({unit})", ylabel=f"Imaginary ({unit})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2))
    return fig


FIGURES = {
    "load_sweep": load_sweep,
    "ferranti": ferranti,
    "current_sharing": current_sharing,
    "pv_curves": pv_curves,
    "phasors": phasors,
}


def save_all(case: Case, out_dir: str | Path) -> list[Path]:
    """Render every figure as PNG into out_dir and return the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(STYLE):
        for name, draw in FIGURES.items():
            fig = draw(case)
            path = out / f"{name}.png"
            fig.savefig(path)
            plt.close(fig)
            paths.append(path)
    return paths
