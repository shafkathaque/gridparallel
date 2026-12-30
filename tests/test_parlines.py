import cmath
import math
from dataclasses import replace
from pathlib import Path

import pytest

from parlines import Line, Model, ParallelSystem, VoltageCollapseError
from parlines.cli import main
from parlines.plots import FIGURES, save_all
from parlines.system import load_case

CASE_FILE = Path(__file__).parents[1] / "cases" / "default.toml"
L1 = Line("L1", 200, 0.06, 0.48, 3.4e-6)
L2 = Line("L2", 200, 0.10, 0.50, 3.3e-6)
SYSTEM = ParallelSystem((L1, L2), 230)


@pytest.mark.parametrize("model", list(Model))
def test_two_port_is_reciprocal(model):
    p = L1.two_port(model)
    assert p.a * p.d - p.b * p.c == pytest.approx(1)


def test_exact_model_equals_many_cascaded_pi_sections():
    n = 400
    sec = replace(L1, length_km=L1.length_km / n).two_port(Model.NOMINAL_PI)
    a, b, c, d = 1, 0, 0, 1
    for _ in range(n):
        a, b, c, d = (a * sec.a + b * sec.c, a * sec.b + b * sec.d,
                      c * sec.a + d * sec.c, c * sec.b + d * sec.d)
    exact = L1.two_port()
    for got, want in ((a, exact.a), (b, exact.b), (c, exact.c), (d, exact.d)):
        assert abs(got - want) < 1e-5 * abs(want)


def test_identical_lines_halve_impedance_and_share_equally():
    twin = ParallelSystem((L1, replace(L1, name="twin")), 230)
    assert twin.equivalent().b == pytest.approx(L1.two_port().b / 2)
    pt = twin.solve(200, 0.9)
    assert pt.line_is[0] == pytest.approx(pt.line_is[1])


@pytest.mark.parametrize("model", list(Model))
@pytest.mark.parametrize("stable", [True, False])
def test_solution_satisfies_circuit_laws(model, stable):
    system = replace(SYSTEM, model=model)
    pt = system.solve(250, 0.95, stable=stable)
    assert abs(pt.vs) == pytest.approx(230e3 / math.sqrt(3))
    assert pt.s_load.real == pytest.approx(250)
    assert pt.s_load.real / abs(pt.s_load) == pytest.approx(0.95)
    assert sum(pt.line_ir) == pytest.approx(pt.i_load)
    eq = system.equivalent()
    assert pt.i_sending == pytest.approx(eq.c * pt.vr + eq.d * pt.i_load)


def test_losses_equal_i2r_without_charging():
    pt = SYSTEM.without_charging().solve(250, 0.95)
    i2r = sum(3 * abs(i) ** 2 * ln.z_total.real
              for i, ln in zip(pt.line_ir, (L1, L2), strict=True))
    assert pt.losses_mw == pytest.approx(i2r / 1e6)


def test_series_only_lines_follow_current_divider():
    pt = SYSTEM.without_charging().solve(250, 0.95)
    assert pt.line_ir[0] / pt.line_ir[1] == pytest.approx(L2.z_total / L1.z_total)


def test_ferranti_rise_at_no_load_only_with_charging():
    assert SYSTEM.solve(0).vr_pu > 1
    assert SYSTEM.without_charging().solve(0).vr_pu == pytest.approx(1)


def test_lossless_line_is_flat_at_surge_impedance_loading():
    line = replace(L1, r=0)
    pt = ParallelSystem((line,), 230).solve(line.surge_impedance_loading_mw(230), 1.0)
    assert pt.vr_pu == pytest.approx(1)
    assert cmath.phase(pt.vs) == pytest.approx(math.sqrt(line.x * line.b) * line.length_km)


def test_max_load_matches_closed_form_for_lossless_reactance():
    line = Line("X", 100, 0, 0.5, 0)
    assert ParallelSystem((line,), 230).max_load_mw(1.0) == pytest.approx(230**2 / (2 * 50))


@pytest.mark.parametrize("pf", [1.0, 0.8, -0.9])
def test_solver_works_up_to_the_nose_and_fails_beyond(pf):
    limit = SYSTEM.max_load_mw(pf)
    upper = SYSTEM.solve(limit * (1 - 1e-9), pf).vr_pu
    lower = SYSTEM.solve(limit * (1 - 1e-9), pf, stable=False).vr_pu
    assert upper == pytest.approx(lower, rel=1e-3)
    for factor in (1.001, 5):
        with pytest.raises(VoltageCollapseError):
            SYSTEM.solve(limit * factor, pf)


def test_outage_lowers_voltage_and_loadability():
    n1 = SYSTEM.without_line("L1")
    assert n1.solve(150, 0.95).vr_pu < SYSTEM.solve(150, 0.95).vr_pu
    assert n1.max_load_mw(0.95) < SYSTEM.max_load_mw(0.95)


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        replace(L1, length_km=0)
    with pytest.raises(ValueError):
        SYSTEM.solve(100, 0)
    with pytest.raises(KeyError):
        SYSTEM.without_line("missing")


def test_figures_are_written(tmp_path):
    paths = save_all(load_case(CASE_FILE), tmp_path)
    assert len(paths) == len(FIGURES)
    assert all(p.stat().st_size > 0 for p in paths)


@pytest.mark.parametrize("count", [1, 4])
def test_figures_support_any_number_of_lines(tmp_path, count):
    case = load_case(CASE_FILE)
    lines = tuple(replace(L1, name=f"Line {i + 1}") for i in range(count))
    case = replace(case, system=ParallelSystem(lines, 230), p_mw=100)
    assert len(save_all(case, tmp_path)) == len(FIGURES)


@pytest.mark.parametrize("p_mw", [math.nan, math.inf, -1])
def test_invalid_load_is_rejected(p_mw):
    with pytest.raises(ValueError, match="p_mw"):
        SYSTEM.solve(p_mw)


@pytest.mark.parametrize(("old", "missing"), [("[load]", "load"), ("pf =", "load.pf")])
def test_missing_case_entries_are_named(tmp_path, old, missing):
    path = tmp_path / "case.toml"
    new = "[other]" if old == "[load]" else "x ="
    path.write_text(CASE_FILE.read_text().replace(old, new))
    with pytest.raises(ValueError, match=f"missing: {missing}$"):
        load_case(path)


def test_cli_reports_no_efficiency_at_zero_load(capsys):
    assert main(["solve", str(CASE_FILE), "--p", "0"]) == 0
    out = capsys.readouterr().out
    assert "n/a" in out and "nan" not in out


def test_cli(capsys):
    assert main(["solve", str(CASE_FILE), "--outage", "Line 1", "--p", "100"]) == 0
    assert "Efficiency" in capsys.readouterr().out
    assert main(["solve", str(CASE_FILE), "--p", "5000"]) == 1
    assert "limit" in capsys.readouterr().err
