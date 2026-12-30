"""Command-line interface: `parlines solve` and `parlines figures`."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import numpy as np

from .line import Model
from .system import Case, load_case


def _report(case: Case) -> str:
    pt = case.system.solve(case.p_mw, case.pf)
    limit = case.system.max_load_mw(case.pf)
    efficiency = "n/a" if np.isnan(pt.efficiency) else f"{100 * pt.efficiency:.2f} %"
    rows = [
        f"Load               {pt.s_load.real:9.2f} MW  {pt.s_load.imag:9.2f} Mvar",
        f"Source             {pt.s_sending.real:9.2f} MW  {pt.s_sending.imag:9.2f} Mvar",
        f"Losses             {pt.losses_mw:9.2f} MW",
        f"Efficiency         {efficiency:>{9 if efficiency == 'n/a' else 11}}",
        f"Receiving voltage  {pt.vr_kv:9.2f} kV  ({pt.vr_pu:.4f} of sending)",
        f"Loadability limit  {limit:9.2f} MW  (margin {100 * (1 - case.p_mw / limit):.1f} %)",
        "",
        "Line            |Is| (A)   angle   |Ir| (A)   angle",
    ]
    for line, i_s, i_r in zip(case.system.lines, pt.line_is, pt.line_ir, strict=True):
        rows.append(f"{line.name:<14}{abs(i_s):10.1f}{np.degrees(np.angle(i_s)):8.1f}"
                    f"{abs(i_r):11.1f}{np.degrees(np.angle(i_r)):8.1f}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="parlines", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    solve = sub.add_parser("solve", help="print one operating point")
    solve.add_argument("case", help="TOML case file")
    solve.add_argument("--p", type=float, help="override load (MW)")
    solve.add_argument("--pf", type=float, help="override power factor (negative = leading)")
    solve.add_argument("--outage", metavar="NAME", help="take one line out of service")
    solve.add_argument("--model", type=Model, choices=list(Model), default=Model.EXACT)

    figures = sub.add_parser("figures", help="render all figures")
    figures.add_argument("case", help="TOML case file")
    figures.add_argument("--out", default="output", help="output folder (default: output)")

    args = parser.parse_args(argv)
    try:
        case = load_case(args.case)
        if args.command == "figures":
            from .plots import save_all

            for path in save_all(case, args.out):
                print(path)
            return 0
        system = replace(case.system, model=args.model)
        if args.outage:
            system = system.without_line(args.outage)
        case = Case(system,
                    case.p_mw if args.p is None else args.p,
                    case.pf if args.pf is None else args.pf)
        print(_report(case))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
