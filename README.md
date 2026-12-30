# Parallel Transmission Line Simulator

A Python tool for the steady-state behaviour of overhead transmission lines that share both end buses. It solves for voltages, line currents, losses and the maximum deliverable load, and shows what changes when one line is lost.

All results are **simulated**. The default case uses illustrative parameters typical of a 230 kV overhead line and does not describe a real installation.

![PV curves](docs/figures/pv_curves.png)

## Features

- Three line models: exact (hyperbolic), nominal pi and short line
- Any number of parallel lines, with different lengths and parameters
- Direct solution for a constant-power load, with no iteration
- Loadability limit and both branches of the PV curve
- Single-line outage studies
- Command-line interface, TOML case files and five ready-made figures

## Quick start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
parlines solve cases/default.toml
parlines solve cases/default.toml --outage "Line 1"
parlines figures cases/default.toml --out output
pytest
```

As a library:

```python
from parlines import Line, ParallelSystem

system = ParallelSystem(
    lines=(
        Line("Line 1", length_km=200, r=0.060, x=0.480, b=3.4e-6),
        Line("Line 2", length_km=200, r=0.100, x=0.500, b=3.3e-6),
    ),
    sending_kv=230,
)
point = system.solve(p_mw=150, pf=0.95)
print(point.vr_kv, point.efficiency, system.max_load_mw(0.95))
```

## Method

Each line is a per-phase two-port, `Vs = A·Vr + B·Ir` and `Is = C·Vr + D·Ir`. For the exact model, with `γl = √(ZY)` and `Zc = √(Z/Y)`:

```
A = D = cosh(γl)      B = Zc·sinh(γl)      C = sinh(γl)/Zc
```

Lines in parallel share terminal voltages, so their nodal admittances add. This gives one equivalent two-port:

```
1/B = Σ 1/Bᵢ      A = B·Σ Aᵢ/Bᵢ      D = B·Σ Dᵢ/Bᵢ      C = (AD − 1)/B
```

For a constant-power load `S` per phase, take `Vr` as the reference, so `Ir = S*/Vr`. Squaring the magnitude of the first equation gives a quadratic in `u = |Vr|²`:

```
|A|²u² + (2·Re(A·B*·S) − |Vs|²)·u + |B|²|S|² = 0
```

The larger root is the normal operating point and the smaller root is the unstable branch. The two roots meet at the loadability limit, and beyond it no solution exists (voltage collapse).

## Results for the default case

Two unequal 200 km lines, 230 kV sending voltage, 150 MW load at 0.95 lagging power factor:

| Quantity | Both lines | Line 1 out |
|---|---|---|
| Receiving voltage (relative to sending) | 0.950 | 0.773 |
| Losses | 3.75 MW | 14.88 MW |
| Efficiency | 97.6 % | 91.0 % |
| Loadability limit | 361 MW | 172 MW |

Losing the lower-impedance line cuts the limit by more than half, and losses rise about fourfold. The remaining line still carries the load, but at a voltage far below normal operating limits.

### Load sweep

![Load sweep](docs/figures/load_sweep.png)

Line charging raises the receiving voltage at every load. It also causes losses even when little power is delivered, so efficiency is poor at very light load.

### Ferranti effect

![Ferranti effect](docs/figures/ferranti.png)

An open-ended line has a receiving voltage above the sending voltage. The short-line model misses this completely. The nominal pi model is close at 200 km and overestimates the rise on very long lines.

### Current sharing and phasors

![Current sharing](docs/figures/current_sharing.png)

![Phasors](docs/figures/phasors.png)

## Validation

The tests compare the solver with results that are known independently:

- the exact model matches 400 cascaded pi sections
- `AD − BC = 1` for every model
- losses equal `I²R` when charging is removed
- a lossless line has a flat voltage at its surge impedance loading
- the loadability limit of a pure reactance equals `V²/2X`

## Limitations

- Balanced steady state only, with fully transposed lines
- No mutual coupling between the parallel lines
- Sending-end voltage is held constant
- No thermal limits, shunt conductance, transformers or reactive compensation

## Project layout

```
src/parlines/line.py      line models (ABCD two-ports)
src/parlines/system.py    parallel network, load solution, case files
src/parlines/plots.py     figures
src/parlines/cli.py       command-line interface
cases/default.toml        example study case
tests/                    validation and interface tests
```

## References

1. J. D. Glover, T. J. Overbye and M. S. Sarma, *Power System Analysis and Design*.
2. P. Kundur, *Power System Stability and Control*.

## Author

Shafkat Haque. Released under the [MIT License](LICENSE).
