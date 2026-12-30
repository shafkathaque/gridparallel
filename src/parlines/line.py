"""Single-line models expressed as ABCD two-ports (per phase, SI units)."""

from __future__ import annotations

import cmath
from dataclasses import dataclass, replace
from enum import StrEnum


class Model(StrEnum):
    """How the distributed line parameters are represented."""

    EXACT = "exact"  # hyperbolic solution of the telegrapher's equations
    NOMINAL_PI = "nominal-pi"  # lumped series Z, half of Y at each end
    SHORT = "short"  # series Z only


@dataclass(frozen=True)
class TwoPort:
    """Vs = A*Vr + B*Ir and Is = C*Vr + D*Ir."""

    a: complex
    b: complex
    c: complex
    d: complex


@dataclass(frozen=True)
class Line:
    """A uniform, transposed overhead line.

    r, x are series ohm/km and b is shunt siemens/km (line to neutral).
    """

    name: str
    length_km: float
    r: float
    x: float
    b: float

    def __post_init__(self) -> None:
        if self.length_km <= 0:
            raise ValueError(f"{self.name}: length_km must be positive")
        if self.r < 0 or self.x <= 0 or self.b < 0:
            raise ValueError(f"{self.name}: need r >= 0, x > 0 and b >= 0")

    @property
    def z_total(self) -> complex:
        return complex(self.r, self.x) * self.length_km

    @property
    def y_total(self) -> complex:
        return complex(0.0, self.b) * self.length_km

    def surge_impedance_loading_mw(self, kv: float) -> float:
        """Loading (MW) at which a lossless version of the line has a flat voltage profile."""
        if self.b == 0:
            raise ValueError(f"{self.name}: SIL is undefined without shunt capacitance")
        return kv**2 / (self.x / self.b) ** 0.5

    def without_charging(self) -> Line:
        """The same line with its shunt capacitance removed."""
        return replace(self, b=0.0)

    def two_port(self, model: Model = Model.EXACT) -> TwoPort:
        z, y = self.z_total, self.y_total
        if model is Model.SHORT or y == 0:
            return TwoPort(1, z, 0, 1)
        if model is Model.NOMINAL_PI:
            a = 1 + z * y / 2
            return TwoPort(a, z, y * (1 + z * y / 4), a)
        gamma_l = cmath.sqrt(z * y)
        zc = cmath.sqrt(z / y)
        a = cmath.cosh(gamma_l)
        s = cmath.sinh(gamma_l)
        return TwoPort(a, zc * s, s / zc, a)
