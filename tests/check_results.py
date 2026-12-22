"""Recomputes from results/ the counts and extremes quoted in the text.
Usage: python tests/check_results.py [results folder]"""
import json, os, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rd = lambda f: [json.loads(l) for l in open(os.path.join(D, f))]


def check(what, value, expected):
    ok = value == expected
    print(("ok   " if ok else "FAIL ") + f"{what}: {value}" + ("" if ok else f" (paper: {expected})"))
    return ok


r = []
s = rd("s1.jsonl"); m = [x for x in s if x["lm"] != 1.2]
r.append(check("partitions", len({(x["feeder"], x["pid"]) for x in m}), 380))
r.append(check("s1 solutions / converged", (len(m), sum(x["converged"] for x in m)), (17760, 17760)))
r.append(check("s1 largest voltage error, p.u.", f"{max(x['err'] for x in m):.2e}", "1.04e-05"))
r.append(check("excess over the bound (9) below 0.01 VA", max(x["kcl_VA"] - x["shared"] * x["mis"] for x in m) < 0.01, True))
for me, n in (("RAW", 0), ("RAW-LC", 0), ("ZEQ", 0), ("NEQ", 0), ("DN", 40), ("JEQ", 29)):
    r.append(check(f"IEEE-8500 at x1.2, {me}: converged of 40", sum(x["converged"] for x in s if x["lm"] == 1.2 and x["method"] == me), n))
s = rd("s3.jsonl")
r.append(check("s3 solutions / converged", (len(s), sum(x["converged"] for x in s)), (10368, 10368)))
r.append(check("s3 largest voltage error, p.u.", f"{max(x['err'] for x in s):.1e}", "2.1e-05"))
s = [x for x in rd("s6.jsonl") if x["study"] == "day"]
r.append(check("s6 hourly solutions / converged", (len(s), sum(x["converged"] for x in s)), (1430, 1430)))
r.append(check("s6 largest voltage error, p.u.", f"{max(x['err'] for x in s):.1e}", "1.4e-05"))
q = [[x for x in s if x["method"] == "JEQ-L0.02" and x["division"] == d and x["scale"] == c] for d in ("subst", "feeders") for c in (1.0, 2.0)]
sk = [100 * sum(x["nskip"] for x in z) / sum(x["nskip"] + x["nsent"] for x in z) for z in q]
r.append(check("s6 matrices omitted by JEQ-L, %", (round(min(sk)), round(max(sk))), (53, 68)))
z = json.load(open(os.path.join(D, "s9.json")))
r.append(check("hour 71: last converged / first failed", (z["last_converged"], z["first_failed"]), (1.062, 1.064)))
sys.exit(0 if all(r) else 1)
