"""Lines sharing both end buses, fed from a stiff source and supplying a PQ load."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from .line import Line, Model, TwoPort


class VoltageCollapseError(ValueError):
    """The requested load exceeds what the corridor can deliver."""


@dataclass(frozen=True)
class OperatingPoint:
    """Solved state. Phasors are per phase in V and A; the receiving voltage is the reference.

    Line currents are positive in the direction source -> load.
    """

    vs: complex
    vr: complex
    i_load: complex
    line_is: tuple[complex, ...]
    line_ir: tuple[complex, ...]

    @property
    def i_sending(self) -> complex:
        return sum(self.line_is)

    @property
    def s_sending(self) -> complex:
        """Three-phase MVA leaving the source."""
        return 3 * self.vs * self.i_sending.conjugate() / 1e6

    @property
    def s_load(self) -> complex:
        """Three-phase MVA delivered to the load."""
        return 3 * self.vr * self.i_load.conjugate() / 1e6

    @property
    def losses_mw(self) -> float:
        return self.s_sending.real - self.s_load.real

    @property
    def efficiency(self) -> float:
        """Delivered over supplied active power; NaN at no load."""
        return self.s_load.real / self.s_sending.real if self.s_load.real > 0 else math.nan

    @property
    def vr_kv(self) -> float:
        """Receiving-end line-to-line voltage."""
        return abs(self.vr) * math.sqrt(3) / 1e3

    @property
    def vr_pu(self) -> float:
        """Receiving-end voltage relative to the sending-end voltage."""
        return abs(self.vr) / abs(self.vs)


@dataclass(frozen=True)
class ParallelSystem:
    lines: tuple[Line, ...]
    sending_kv: float
    model: Model = Model.EXACT

    def __post_init__(self) -> None:
        if not self.lines:
            raise ValueError("at least one line must be in service")
        if self.sending_kv <= 0:
            raise ValueError("sending_kv must be positive")

    # -- variants --------------------------------------------------------------
    def without_line(self, name: str) -> ParallelSystem:
        """Contingency: the named line is open at both ends."""
        if name not in {line.name for line in self.lines}:
            raise KeyError(f"no line named {name!r}")
        return replace(self, lines=tuple(ln for ln in self.lines if ln.name != name))

    def without_charging(self) -> ParallelSystem:
        return replace(self, lines=tuple(ln.without_charging() for ln in self.lines))

    # -- network ---------------------------------------------------------------
    def equivalent(self) -> TwoPort:
        """Single two-port equal to all lines in parallel (nodal admittances add)."""
        ports = [ln.two_port(self.model) for ln in self.lines]
        b = 1 / sum(1 / p.b for p in ports)
        a = b * sum(p.a / p.b for p in ports)
        d = b * sum(p.d / p.b for p in ports)
        return TwoPort(a, b, (a * d - 1) / b, d)

    def _voltage_quadratic(self, s_phase: complex) -> tuple[float, float, float]:
        """Coefficients of a2*u^2 + a1*u + a0 = 0 with u = |Vr|^2.

        Follows from Vs = A*Vr + B*conj(S)/Vr with Vr real, taking |Vs|^2.
        """
        eq = self.equivalent()
        vs2 = (self.sending_kv * 1e3) ** 2 / 3
        a1 = 2 * (eq.a * eq.b.conjugate() * s_phase).real - vs2
        return abs(eq.a) ** 2, a1, abs(eq.b * s_phase) ** 2

    def solve(self, p_mw: float, pf: float = 1.0, *, stable: bool = True) -> OperatingPoint:
        """Operating point for a constant-power load.

        pf is lagging when positive, leading when negative. A PQ load has two
        voltage solutions; `stable=False` returns the lower branch of the PV curve.
        """
        if not math.isfinite(p_mw) or p_mw < 0:
            raise ValueError("p_mw must be a finite, non-negative number")
        s = 1e6 * load_mva(p_mw, pf) / 3
        a2, a1, a0 = self._voltage_quadratic(s)
        disc = a1**2 - 4 * a2 * a0
        if a1 >= 0 or disc < 0:
            raise VoltageCollapseError(
                f"{p_mw:.1f} MW at pf {pf:g} is beyond the {self.max_load_mw(pf):.1f} MW limit"
            )
        if s == 0 and not stable:
            raise ValueError("the lower branch is a short circuit at zero load")
        u = (-a1 + math.copysign(math.sqrt(disc), 1 if stable else -1)) / (2 * a2)
        vr = complex(math.sqrt(u))
        i_load = (s / vr).conjugate()
        eq = self.equivalent()
        vs = eq.a * vr + eq.b * i_load

        line_is, line_ir = [], []
        for line in self.lines:
            port = line.two_port(self.model)
            ir = (vs - port.a * vr) / port.b
            line_ir.append(ir)
            line_is.append(port.c * vr + port.d * ir)
        return OperatingPoint(vs, vr, i_load, tuple(line_is), tuple(line_ir))

    def max_load_mw(self, pf: float = 1.0) -> float:
        """Active power at the nose of the PV curve (where both solutions meet)."""
        eq = self.equivalent()
        direction = load_mva(1.0, pf)
        k = (eq.a * eq.b.conjugate() * direction).real
        vs2 = (self.sending_kv * 1e3) ** 2 / 3
        per_phase_w = vs2 / (2 * (k + abs(eq.a * eq.b * direction)))
        return 3 * per_phase_w / 1e6


def load_mva(p_mw: float, pf: float) -> complex:
    """Complex load for an active power and signed power factor (positive = lagging)."""
    if not 0 < abs(pf) <= 1:
        raise ValueError("pf must satisfy 0 < |pf| <= 1")
    return complex(p_mw, math.copysign(p_mw * math.tan(math.acos(abs(pf))), pf))


@dataclass(frozen=True)
class Case:
    system: ParallelSystem
    p_mw: float
    pf: float


def load_case(path: str | Path) -> Case:
    """Read a study case from TOML (see cases/default.toml)."""
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    missing = [key for key in ("sending_kv", "load", "lines") if key not in raw]
    missing += [f"load.{key}" for key in ("p_mw", "pf") if key not in raw.get("load", {})
                and "load" in raw]
    if missing:
        raise ValueError(f"case file is missing: {', '.join(missing)}")
    lines = tuple(Line(**entry) for entry in raw["lines"])
    if len({ln.name for ln in lines}) != len(lines):
        raise ValueError("line names must be unique")
    load = raw["load"]
    return Case(ParallelSystem(lines, raw["sending_kv"]), load["p_mw"], load["pf"])
