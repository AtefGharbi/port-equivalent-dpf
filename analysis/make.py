"""Tables (markdown) and figures of the manuscript from results/*.jsonl."""
import json, collections, os, sys
import numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.makedirs(f"{H}/figs", exist_ok=True)
sys.path.insert(0, os.path.join(H, "analysis"))
from style import *
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
def sci(x):
    a, b = f'{x:.0e}'.split('e')
    return f'{a} × 10' + str(int(b)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
rd = lambda f: [json.loads(l) for l in open(f"{H}/results/{f}")]
FE = list(FN)
nm = lambda m: {"DN": "JEQ-1", "JEQ-f16": "JEQ-16", "ZEQ-f16": "ZEQ-16"}.get(m, m)
T = {}
S1 = rd("s1.jsonl"); d = collections.defaultdict(list)
for r in S1: d[(r["feeder"], r["lm"], r["model"], r["method"])].append(r)
ME = ["RAW", "RAW-LC", "ZEQ", "NEQ", "DN", "JEQ"]
def cell(L):
    v = [x["rounds"] for x in L if x["converged"]]
    if not v: return "–"
    a = f"{np.median(v):g}" if min(v) == max(v) else f"{np.median(v):g} ({min(v)}–{max(v)})"
    return a
hi = {"ieee13": 1.5, "ieee34": 1.5, "ieee123": 1.5, "ckt5": 1.5, "ieee8500": 1.1}
L = ["| Feeder | Load | Model | " + " | ".join(map(nm, ME)) + " |", "|:--|:--|:--|" + "--:|" * 6]
for f in FE:
    for lm in (1.0, hi[f]):
        for mo in ("Z", "I", "PQ", "given"):
            if not d[(f, lm, mo, "RAW")]: continue
            L.append(f"| {FN[f]} | ×{lm:g} | {mo} | " + " | ".join(cell(d[(f, lm, mo, m)]) for m in ME) + " |")
T["ROUNDS"] = "\n".join(L)
L = ["| Feeder | Quantity | " + " | ".join(map(nm, ME)) + " |", "|:--|:--|" + "--:|" * 6]
for f in FE:
    mo = "PQ" if f == "ieee8500" else "given"
    g = lambda m, q: float(np.median([x[q] for x in d[(f, 1.0, mo, m)]]))
    L.append(f"| {FN[f]} | messages | " + " | ".join(f"{g(m,'msgs'):.0f}" for m in ME) + " |")
    L.append("| | payload, kB | " + " | ".join(f"{g(m,'bytes')/1e3:.1f}" for m in ME) + " |")
T["VOLUME"] = "\n".join(L)
# ---- S2
S2 = rd("s2.jsonl"); LK = {"fiber": "fiber", "cell": "cellular", "rfmesh": "RF mesh", "nbplc": "NB-PLC"}
V = ["RAW", "RAW-LC", "DN", "JEQ", "JEQ-f16"]
s2 = lambda f, m: [r for r in S2 if r["feeder"] == f and r["method"] == m and r["tag"] != "scale"]
fm = lambda t: f"{t:.2f} s" if t >= 1 else f"{1e3*t:.0f} ms"
L = ["| Feeder | Link | " + " | ".join(map(nm, V)) + " | RAW/JEQ-16 [5%, 95%] |", "|:--|:--|" + "--:|" * 6]
for f in FE:
    L.append(f"| {FN[f]} | rounds | " + " | ".join(f"{np.median([r['rounds'] for r in s2(f,m)]):g}" for m in V) + " | |")
    for k, n in LK.items():
        a = {r["tag"]: np.array(r["T_" + k]) for r in s2(f, "RAW")}; b = {r["tag"]: np.array(r["T_" + k]) for r in s2(f, "JEQ-f16")}
        q = np.concatenate([a[t] / b[t] for t in a])
        L.append(f"| | {n} | " + " | ".join(fm(np.median(np.concatenate([r["T_" + k] for r in s2(f, m)]))) for m in V) +
                 f" | {np.median(q):.2f} [{np.percentile(q,5):.2f}, {np.percentile(q,95):.2f}] |")
T["TIME"] = "\n".join(L)
L = ["| Areas | Nodes in largest area | Area-tree depth | RAW | JEQ-1 | JEQ | RAW, fiber | JEQ-1, fiber | JEQ, fiber |", "|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
sc = {(r["K"], r["method"]): r for r in S2 if r["tag"] == "scale" and r["feeder"] == "ieee8500"}
for K in sorted({k for k, _ in sc}):
    g = lambda m: sc[(K, m)]
    L.append(f"| {K} | {g('RAW')['max_area']} | {g('RAW')['depth']} | " + " | ".join(f"{1e3*g(m)['comp_path']:.1f}" for m in ("RAW", "DN", "JEQ")) + " | " +
             (" | ".join(f"{1e3*np.median(g(m)['T_fiber']):.0f}" for m in ("RAW", "DN", "JEQ")) if K > 1 else "– | – | –") + " |")
T["SCALE"] = "\n".join(L)
S5 = json.load(open(f"{H}/results/s5.json"))
L = ["| Nodes in area | Order of Jacobian | Nonzeros in Jacobian | Dense solve, ms | Sparse (KLU), ms | Ratio |", "|--:|--:|--:|--:|--:|--:|"]
for r in sorted(S5["linalg"], key=lambda r: r["n"]):
    if r["n"] == 8387: continue
    de = r["dense"]
    L.append(f"| {r['n']} | {2*r['n']} | {r['nnz']} | " + (f"{1e3*de:.1f} | {1e3*r['sparse']:.2f} | {de/r['sparse']:.0f} |" if de else f"– | {1e3*r['sparse']:.2f} | – |"))
T["DENSE"] = "\n".join(L)
L = ["| Feeder | " + " | ".join(f"η = {e:g} VA" for e in (100, 10, 1, .1)) + " |", "|:--|:--|:--|:--|:--|"]
for f in FE:
    row = []
    for e in (100., 10., 1., .1):
        x = {q["method"]: q for q in S5["eta"] if q["feeder"] == f and q["eta"] == e}
        row.append("; ".join(f"{x[m]['rounds']} ({sci(x[m]['err'])})" for m in ("RAW", "JEQ")))
    L.append(f"| {FN[f]} | " + " | ".join(row) + " |")
T["ETA"] = "\n".join(L)
L = ["| Feeder | Buses | Nodes | Loads | Peak load, MVA | Lowest voltage, p.u. | Difference from OpenDSS, p.u. | Partitions (areas) |", "|:--|--:|--:|--:|--:|--:|--:|:--|"]
for c in S5["central"]:
    f = c["feeder"]; K = [r["K"] for r in S1 if r["feeder"] == f]
    L.append(f"| {FN[f]} | {c['buses']} | {c['n']+3} | {c['loads']} | {c['kva']/1e3:.1f} | {c['vmin']:.3f} | {sci(c['err_dss'])} | {len({r['pid'] for r in S1 if r['feeder']==f})} ({min(K)}–{max(K)}) |")
T["CASES"] = "\n".join(L)
# ---- S3
S3 = rd("s3.jsonl"); e = collections.defaultdict(list)
for r in S3: e[(r["feeder"], r["level"], r["method"])].append(r)
M3 = ["RAW", "RAW-LC", "DN", "JEQ", "JEQ-L0.02", "JEQ-L0.1"]
L = ["| Feeder (PV) | Quantity | RAW | RAW-LC | JEQ-1 | JEQ | JEQ-L (2%) | JEQ-L (10%) |", "|:--|:--|" + "--:|" * 6]
for f in ("ieee34", "ieee123", "ieee8500"):
    for lv in sorted({r["level"] for r in S3}):
        if not e[(f, lv, "RAW")]: continue
        g = lambda m, q: np.mean([x[q] for x in e[(f, lv, m)]])
        L.append(f"| {FN[f]} ({100*lv:.0f}%) | rounds/step | " + " | ".join(f"{g(m,'rounds'):.2f}" for m in M3) + " |")
        L.append("| | kB/step | " + " | ".join(f"{g(m,'bytes')/1e3:.1f}" for m in M3) + " |")
        L.append("| | cellular, s | " + " | ".join(f"{g(m,'T_cell'):.2f}" for m in M3) + " |")
        L.append("| | NB-PLC, s | " + " | ".join(f"{g(m,'T_nbplc'):.2f}" for m in M3) + " |")
T["SERIES"] = "\n".join(L)
json.dump(T, open(f"{H}/results/tables.json", "w"), indent=1, ensure_ascii=False)
# ---- figures
fig, ax = plt.subplots(1, 5, figsize=(6.6, 2.35), sharey=True)
for a, f in zip(ax, FE):
    for j, lm in enumerate((1.0, hi[f])):
        for k, m in enumerate(ME):
            v = [x["rounds"] for x in d[(f, lm, "PQ", m)]]
            x = j * 1.0 + (k - 2.5) * .13
            a.plot([x, x], [min(v), max(v)], color=COL[nm(m)], lw=1.2)
            a.plot(x, np.median(v), MK[nm(m)], color=COL[nm(m)], ms=4.2, label=nm(m) if j == 0 else None)
    a.set_yscale("log"); a.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"]); a.minorticks_off(); a.set_ylim(.85, 65)
    a.set_xticks([0, 1], ["×1", f"×{hi[f]:g}"]); a.set_xlim(-.5, 1.5); a.set_title(FN[f]); a.set_xlabel("load")
ax[0].set_ylabel("rounds to convergence")
hh, ll = ax[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, .9), w_pad=.4); fig.legend(hh, ll, ncol=6, loc="upper center")
fig.savefig(f"{H}/figs/fig_rounds.png"); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.15), layout="constrained")
cm = LinearSegmentedColormap.from_list("d", ["#f5f8fc", "#2a78d6"])
for a, f in zip(ax, ("ieee123", "ckt5", "ieee8500")):
    gr = lambda m: {r["tag"]: np.array(r["grid"]) for r in s2(f, m) if "grid" in r}
    A, B = gr("RAW"), gr("JEQ-f16")
    G = np.median([A[t] / B[t] for t in A], axis=0)
    im = a.imshow(G, cmap=cm, vmin=1, vmax=5, origin="lower", aspect="auto")
    for i in range(4):
        for j in range(4): a.text(j, i, f"{G[i,j]:.1f}", ha="center", va="center", fontsize=7.5, color="w" if G[i, j] > 3.9 else "k")
    a.set_xticks(range(4), ["10k", "100k", "1M", "100M"]); a.set_yticks(range(4), ["1", "10", "50", "200"] if a is ax[0] else [""] * 4)
    a.set_title(FN[f]); a.set_xlabel("link rate (bit/s)"); a.tick_params(length=0)
    print("grid", f, G.round(2).tolist())
ax[0].set_ylabel("one-way latency (ms)"); fig.colorbar(im, ax=ax, label="T(RAW) / T(JEQ-16)", ticks=[1, 2, 3, 4, 5])
fig.savefig(f"{H}/figs/fig_grid.png"); plt.close(fig)
hs = json.load(open(f"{H}/results/hist.json"))
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
for a, f in zip(ax, ("ieee34", "ckt5", "ieee8500")):
    for m in ME:
        v = np.maximum(hs[f][m], 1e-6)
        a.semilogy(range(1, len(v) + 1), v, color=COL[nm(m)], marker=MK[nm(m)], ms=3, lw=1, label=nm(m))
    a.axhline(1, color="k", lw=.8, ls="--"); a.set_xlim(.5, 20.5); a.set_xticks([1, 5, 10, 15, 20]); a.set_title(FN[f] + f", load ×{hi[f]:g}"); a.set_xlabel("round"); a.set_ylim(1e-6, 1e7)
ax[0].set_ylabel("largest mismatch (VA)"); ax[2].text(20, .5, "η = 1 VA", fontsize=7, ha="right", va="top")
hh, ll = ax[0].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0, 1, .9), w_pad=.4); fig.legend(hh, ll, ncol=6, loc="upper center")
fig.savefig(f"{H}/figs/fig_hist.png"); plt.close(fig)
f, lv = "ieee8500", max(r["level"] for r in S3)
if e[(f, lv, "RAW")]:
    fig, ax = plt.subplots(3, 1, figsize=(4.6, 4.2), sharex=True); t = (np.arange(96) + .5) / 4
    sel = lambda m, q: [x[q] for x in sorted([x for x in e[(f, lv, m)] if x["seed"] == 0], key=lambda x: x["step"])]
    ax[0].plot(t, np.array(sel("RAW", "psub")) / 1e3, "k"); ax[0].axhline(0, color="grey", lw=.6); ax[0].set_ylabel("substation\npower (MW)")
    for m, c, n in (("RAW", COL["RAW"], "RAW"), ("RAW-LC", COL["RAW-LC"], "RAW-LC"), ("JEQ", COL["JEQ"], "JEQ"), ("JEQ-L0.02", "#009e73", "JEQ-L (2%)")):
        ax[1].step(t, sel(m, "rounds"), color=c, where="mid", lw=1.2, label=n); ax[2].step(t, np.array(sel(m, "bytes")) / 1e3, color=c, where="mid", lw=1.2)
    ax[1].set_ylabel("rounds"); ax[2].set_ylabel("payload (kB)"); ax[2].set_xlabel("hour of day"); ax[2].set_xticks([0, 6, 12, 18, 24])
    hh, ll = ax[1].get_legend_handles_labels(); fig.tight_layout(rect=(0, 0, 1, .95), h_pad=.4); fig.legend(hh, ll, ncol=4, loc="upper center", fontsize=7)
    fig.savefig(f"{H}/figs/fig_series.png"); plt.close(fig)

# ---- S6: European LV network
if os.path.exists(f"{H}/results/s6.jsonl"):
    S6 = rd("s6.jsonl")
    DN6 = {"subst": "Substations", "feeders": "LV feeders"}
    sn = {(r["division"], r["scale"], r["method"]): r for r in S6 if r["study"] == "snap"}
    M6 = ["RAW", "RAW-LC", "ZEQ", "NEQ", "DN", "JEQ", "JEQ-16"]
    L = ["| Areas | Demand | Quantity | " + " | ".join(map(nm, M6)) + " |", "|:--|:--|:--|" + "--:|" * 7]
    for dv in ("subst", "feeders"):
        for scl in (1.0, 2.0, 3.0):
            g = lambda m: sn[(dv, scl, m)]
            K = g("RAW")["K"]
            L.append(f"| {DN6[dv]} ({K}) | ×{scl:g} | rounds | " + " | ".join(str(g(m)["rounds"]) if g(m)["converged"] else "–" for m in M6) + " |")
            L.append("| | | payload, kB | " + " | ".join(f"{g(m)['bytes']/1e3:.1f}" for m in M6) + " |")
            L.append("| | | cellular, s | " + " | ".join(f"{g(m)['T_cell']:.2f}" for m in M6) + " |")
            L.append("| | | NB-PLC, s | " + " | ".join(f"{g(m)['T_nbplc']:.2f}" for m in M6) + " |")
    T["LVSNAP"] = "\n".join(L)
    dd = collections.defaultdict(list)
    for r in S6:
        if r["study"] == "day":
            dd[(r["division"], r["scale"], r["method"])].append(r)
    M7 = ["RAW", "RAW-LC", "DN", "JEQ", "JEQ-L0.02"]
    L = ["| Areas (demand) | Quantity | RAW | RAW-LC | JEQ-1 | JEQ | JEQ-L (2%) |", "|:--|:--|" + "--:|" * 5]
    for dv in ("subst", "feeders"):
        for scl in (1.0, 2.0):
            g = lambda m, q: np.mean([x[q] for x in dd[(dv, scl, m)]])
            L.append(f"| {DN6[dv]} (×{scl:g}) | rounds/hour | " + " | ".join(f"{g(m,'rounds'):.2f}" for m in M7) + " |")
            L.append("| | kB/hour | " + " | ".join(f"{g(m,'bytes')/1e3:.1f}" for m in M7) + " |")
            L.append("| | cellular, s | " + " | ".join(f"{g(m,'T_cell'):.2f}" for m in M7) + " |")
            L.append("| | NB-PLC, s | " + " | ".join(f"{g(m,'T_nbplc'):.2f}" for m in M7) + " |")
    T["LVDAY"] = "\n".join(L)
json.dump(T, open(f"{H}/results/tables.json", "w"), indent=1, ensure_ascii=False)

for k, v in T.items(): print("##", k); print(v)
