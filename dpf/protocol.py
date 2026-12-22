"""Information exchange between areas.  All methods share the same rounds
(one downstream sweep + one upstream sweep over the tree of areas) and the same
convergence test: largest nodal complex-power mismatch <= eta (VA).

  RAW     one backward/forward sweep per round; current up, voltage down
  RAW-LC  local Newton to convergence; current up, voltage down
  ZEQ     local Newton; secant border admittance up
  NEQ     local Newton; current + network-only border admittance up
  JEQ     local Newton; current + border Jacobian up            (proposed)
  DN      distributed Newton: current + border Jacobian up, ONE linear step per
          round (nested block elimination of the full Newton system)
"""
import time
import numpy as np
from .area import NodalArea, SweepArea, port_current

KIND = {"RAW-LC": "const", "ZEQ": "zeq", "NEQ": "neq", "JEQ": "jeq", "JEQ-L": "jeq"}
tick = time.perf_counter


class Log:
    def __init__(self):
        self.w = []
    def new(self, d):
        self.w.append(dict(dir=d, comp={}, bytes={}))
        return self.w[-1]


def mat_bytes(kind, n, bpr):
    k = {"const": 0, "zeq": 2 * n * n, "neq": 2 * n * n, "jeq": 4 * n * n}[kind]
    return k * bpr + (8 if bpr < 8 and k else 0)        # +8: common scale factor


def quantize(G, q):
    if q is None:
        return G
    s = np.max(np.abs(G)) or 1.0
    return (G / s).astype({"f32": np.float32, "f16": np.float16}[q]).astype(float) * s


def border_v(P, M, k):
    a = P.areas[k]
    m = M[a.parent]
    return m.x[m.cpos[k]].copy()


def gather(f, P, M, sweep=False):
    V = {f.source: (M[0].X[:M[0].r] if sweep else M[0].v).copy()}
    for m in M:
        x = m.X[m.r:] if sweep else m.x
        for b in m.owned:
            V[b] = x[m.off[b]:m.off[b] + len(f.nodes[b])].copy()
    return V


def build(f, P, V0, method, sites=()):
    cls = SweepArea if method == "RAW" else NodalArea
    return [cls(f, P, k, V0, sites) for k in range(P.K)]


def solve(f, P, method, V0=None, M=None, eta=1.0, maxit=500, quant=None, lazy=None,
          scale=1.0, extra=None, sites=(), hist=False, kw=None):
    if M is None:
        M = build(f, P, V0 or f.flat_start(), method, sites)
    for m in M:
        if V0 is not None:
            m.reset(V0)
        m.set_load(scale, extra, kw)
    if method == "RAW":
        return _raw(f, P, M, eta, maxit)
    if method == "DN":
        return _dn(f, P, M, eta, maxit)
    return _eq(f, P, M, method, eta, maxit, quant, lazy)


def commit(P, L):
    w = L.new("down")
    for a in P.areas[1:]:
        w["bytes"][(a.parent, a.id)] = 8


def _raw(f, P, M, eta, maxit):
    L, hist = Log(), []
    k, conv = 0, False
    for m in M:
        m.first = True
    while True:
        w = L.new("up")
        mis = 0.0
        for t in P.up:
            m = M[t]
            t0 = tick()
            mis = max(mis, m.backward())
            w["comp"][t] = tick() - t0
            if t:
                pt = P.areas[t].parent
                i = m.i_out()
                M[pt].ci[t] = i
                w["bytes"][(t, pt)] = 16 * len(i) + 8
        if k:
            hist.append(mis)
            if mis <= eta:
                conv = True
                break
        if k >= maxit or not np.isfinite(mis):
            break
        k += 1
        w = L.new("down")
        for t in P.down:
            m = M[t]
            t0 = tick()
            m.forward()
            w["comp"][t] = tick() - t0
            for c in P.areas[t].children:
                v = m.X[m.r + m.cpos[c]]
                M[c].X[M[c].port] = v
                w["bytes"][(t, c)] = 16 * len(v)
    commit(P, L)
    return gather(f, P, M, True), dict(method="RAW", rounds=k, converged=conv, hist=hist, waves=L.w), M


def _eq(f, P, M, method, eta, maxit, quant, lazy):
    kind = KIND[method]
    L, hist = Log(), []
    ltol = 0.01 * eta
    bpr = {None: 8, "f32": 4, "f16": 2}[quant]
    nsent = nskip = 0
    bad = False

    def up(mis):
        nonlocal nsent, nskip, bad
        w = L.new("up")
        for t in P.up:
            m = M[t]
            t0 = tick()
            if m.solve(ltol) < 0:
                bad = True
            if t:
                i0, v0, G = m.equivalent(kind)
                G = quantize(G, quant) if G is not None else None
                if kind == "zeq" and quant:                 # only the matrix is sent
                    i0 = port_current((np.zeros_like(i0), np.zeros_like(v0), G), v0)
                n = len(i0)
                nb = 8 + (0 if kind == "zeq" else 16 * n)
                if lazy is not None and getattr(m, "Gs", None) is not None and \
                        np.linalg.norm(G - m.Gs) <= lazy * np.linalg.norm(m.Gs):
                    G = m.Gs
                    nskip += 1
                else:
                    nb += mat_bytes(kind, n, bpr)
                    m.Gs = G
                    nsent += 1
                pm = (i0, v0, G)
                pt = P.areas[t].parent
                M[pt].ports[t] = pm
                m.sent = pm
                w["bytes"][(t, pt)] = nb
            w["comp"][t] = tick() - t0
        return max(mis) if mis else 0.0

    k, conv = 0, False
    up([])
    while k < maxit and not bad:
        k += 1
        w = L.new("down")
        mis, snap = [0.0], {0: M[0].x.copy()}
        for t in P.down:
            m = M[t]
            for c in P.areas[t].children:
                w["bytes"][(t, c)] = 16 * len(m.cpos[c])
            if t == 0:
                continue
            t0 = tick()
            m.v = border_v(P, M, t)
            if m.solve(ltol) < 0:
                bad = True
            mu = float(np.max(np.abs(m.v) * np.abs(m.i_out() - port_current(m.sent, m.v))))
            mis.append(mu)
            w["comp"][t] = tick() - t0
            snap[t] = m.x.copy()
        if not np.isfinite(max(mis)):
            break
        hist.append(up(mis))
        if hist[-1] <= eta:
            conv = not bad
            break
    commit(P, L)
    if k:
        for t, x in snap.items():
            M[t].x = x
    return gather(f, P, M), dict(method=method, rounds=k, converged=conv, hist=hist, waves=L.w,
                                 nsent=nsent, nskip=nskip), M


def _dn(f, P, M, eta, maxit):
    L, hist = Log(), []
    k, conv = 0, False
    mis = []
    while True:
        w = L.new("up")
        xs = [m.x.copy() for m in M]
        mloc = 0.0
        for t in P.up:
            m = M[t]
            t0 = tick()
            if k:                                   # mismatch of the present state (old border models)
                F = m.F_old_models
                mloc = max(mloc, F)
            pm = m.dn_up()
            w["comp"][t] = tick() - t0
            if t:
                pt = P.areas[t].parent
                M[pt].ports[t] = pm; m.sent = pm
                w["bytes"][(t, pt)] = 8 + 16 * len(pm[0]) + 32 * len(pm[0]) ** 2
        if k:
            hist.append(max([mloc] + mis))
            if hist[-1] <= eta:
                conv = True
                break
        if k >= maxit:
            break
        k += 1
        w = L.new("down")
        mis = []
        for t in P.down:
            m = M[t]
            t0 = tick()
            if t:
                m.dn_down(border_v(P, M, t))
                mis.append(float(np.max(np.abs(m.v) * np.abs(m.i_out() - port_current(m.sent, m.v)))))
            else:
                m.dn_down(m.v)
            m.F_old_models = float(np.max(np.abs(m.x) * np.abs(m.residual())))
            w["comp"][t] = tick() - t0
            for c in P.areas[t].children:
                w["bytes"][(t, c)] = 16 * len(m.cpos[c])
        if not np.isfinite(max(mis + [0.0])):
            break
    commit(P, L)
    return gather(f, P, M), dict(method="DN", rounds=k, converged=conv, hist=hist, waves=L.w), M


def reference(f, V0=None, scale=1.0, extra=None, sites=(), tol=0.01, kw=None):
    """Centralized solution: one area, sparse Newton."""
    from .partition import Partition
    P = Partition(f, [])
    m = NodalArea(f, P, 0, V0 or f.flat_start(), sites)
    m.set_load(scale, extra, kw)
    it = m.solve(tol)
    return gather(f, P, [m]), it
