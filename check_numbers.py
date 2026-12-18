"""Check the numerical section from saved data. Run python check_numbers.py [data_dir]."""
import csv
import json
import math
from pathlib import Path
from statistics import linear_regression
import sys


DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(label, value, target, tolerance):
    if not math.isclose(value, target, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f"{label} = {value}, expected {target} +/- {tolerance}")
    print(f"  {label}: {value:.9g}")


def below(label, value, limit):
    if not 0 <= value < limit:
        raise ValueError(f"{label} = {value}, expected [0, {limit})")
    print(f"  {label}: {value:.6g}")


def slope(samples, log_time=True):
    x, y = zip(*((math.log(t) if log_time else t, math.log(v)) for t, v in samples))
    return linear_regression(x, y).slope


def experiment_a():
    print("A | Coexistence")
    d = load("A_interval.json")["decay"]
    errors = [max(e) for e in zip(d["u"], d["v"], d["w"], strict=True)]
    samples = list(zip(d["t"], errors, strict=True))
    envelope = ((t, max(e for s, e in samples if t <= s <= t + 3))
                for t in d["t"] if 2 <= t <= 18)
    check("interval decay rate", -slope(envelope, log_time=False), 1.234, 0.0005)
    square = load("A_square.json")
    check("square cells per side", square["N"], 48, 0)
    check("square final time", square["t"][-1], 25, 0)
    below("square final maximum error", max(square["err"][-1]), 1e-9)
    mesh = load("spatial_order.json")
    for dim in ("one_dimension", "two_dimensions"):
        diffs = mesh[dim]["0.1"]["diff"]
        ratios = [a / b for a, b in zip(diffs, diffs[1:])]
        check(f"{dim} minimum refinement ratio", min(ratios), 4, 0.05)
        check(f"{dim} maximum refinement ratio", max(ratios), 4, 0.05)
    h = load("A_hollingII.json")["meshes"]
    coarse, fine = (h[n]["profiles_t2"] for n in ("100", "200"))
    difference = max(abs(c - (f[2*i] + f[2*i+1]) / 2)
                     for field, f in zip(coarse, fine, strict=True) for i, c in enumerate(field))
    check("type II mesh difference at t=2", difference, 6.1e-8, 0.05e-8)


def experiment_b():
    print("B | Exclusion")
    b = load("B_exclusion.json")
    for case, gamma in (("neg", -4/7), ("zero", 0)):
        check(f"{case} invasion rate", b[case]["Gamma"], gamma, 1e-12)
    for key in ("mass_v", "ev"):
        series = zip(b["zero"]["t"], b["zero"][key], strict=True)
        check(f"{key} log-log slope", slope((t, v) for t, v in series if 1e3 <= t <= 1e5),
              -1.000, 0.0005)


def experiment_c():
    print("C | First hits of the numerical cap and long-time behavior")
    c = load("C_linear.json")
    check("cap", c["CAP"], 1e6, 0)
    times = [c["a"][n]["T_blowup"] for n in ("50", "100", "200", "400")]
    check("200-cell hit time", times[2], 2.106304, 0.5e-6)
    check("ODE hit time", c["a"]["ode"]["T_blowup"], 2.099106, 0.5e-6)
    below("spread across four meshes", max(times) - min(times), 3e-6)
    for a, t in (("2.8", 5.029), ("2.9", 9.297)):
        check(f"a={a} hit time", c["b"][a]["T_blowup"], t, 0.0005)
    for a, err in (("3.1", 2.0e-5), ("3.2", 3.8e-9)):
        check(f"a={a} final error", c["b"][a]["dist_final"], err, err * 0.03)

    data = rows("series.csv")
    for law, end in (("II", 1.220), ("III", 222.620)):
        series = [(float(r["t"]), (float(r["u_mean"]) + float(r["v_mean"])) / 2,
                   float(r["w_mean"])) for r in data if r["law"] == law]
        check(f"type {law} final time", series[-1][0], 1e5, 0)
        check(f"type {law} final consumer mean", series[-1][1], end, 0.0005)
        if law == "III":
            tail = [(t, m, w) for t, m, w in series if 1e4 <= t <= 1e5]
            check("consumer log-log slope", slope((t, m) for t, m, w in tail), 0.504, 0.0005)
            check("resource log-log slope", slope((t, w) for t, m, w in tail), -0.502, 0.0005)
    # The CSV records full-field differences computed during the simulations.
    mesh, = (r for r in rows("checks.csv") if r["law"] == "III" and r["check"] == "space"
             and (r["N1"], r["N2"]) == ("200", "400") and float(r["final_t"]) == 1e5)
    below("type III maximum 200/400-cell difference", float(mesh["max_field_error"]), 1.13e-5)


if __name__ == "__main__":
    experiment_a()
    experiment_b()
    experiment_c()
    print("PASS | Numerical checks on saved results")
