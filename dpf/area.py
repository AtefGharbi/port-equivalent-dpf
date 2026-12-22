"""Models held by the processor of one area.

NodalArea : sparse nodal (current-injection) equations in rectangular
            coordinates, solved by Newton with KLU; builds border equivalents.
SweepArea : one backward/forward sweep (RAW), compiled with Numba.
"""
import math
import numpy as np
import scipy.sparse as sp
from numba import njit
from .klu import KLU


@njit(cache=True)
def _resid(ptr, ind, dat, x, b, i1, i2, S, Vb, ea, eb, F):
    n = len(x)
    for i in range(n):
        s = b[i]
        for k in range(ptr[i], ptr[i + 1]):
            s += dat[k] * x[ind[k]]
        F[i] = s
    for l in range(len(i1)):
        p, q = i1[l], i2[l]
        v = x[p] - (x[q] if q >= 0 else 0.0)
        r = abs(v) / Vb[l]
        c = complex(S[l].real * r ** ea[l], -S[l].imag * r ** eb[l]) / v.conjugate()
        F[p] += c
        if q >= 0:
            F[q] -= c


@njit(cache=True)
def _jac(base, x, i1, i2, S, Vb, ea, eb, pos, mode, out):
    """mode 0: Jacobian of the load currents; 1: secant admittance; 2: none."""
    out[:] = base
    if mode == 2:
        return
    for l in range(len(i1)):
        p, q = i1[l], i2[l]
        v = x[p] - (x[q] if q >= 0 else 0.0)
        m = abs(v); r = m / Vb[l]
        pr, qr = S[l].real * r ** ea[l], S[l].imag * r ** eb[l]
        cS = complex(pr, -qr)
        if mode == 0:
            D = complex(ea[l] * pr, -eb[l] * qr)
            al = D / (2 * m * m)
            vc = v.conjugate()
            be = D * v / (2 * m * m * vc) - cS / (vc * vc)
        else:
            al = cS / v.conjugate() / v
            be = 0j
        su, di = al + be, al - be
        e = (su.real, -di.imag, su.imag, di.real)
        for t in range(4):                       # (p,p) (p,q) (q,p) (q,q)
            sg = 1.0 if (t == 0 or t == 3) else -1.0
            if pos[l, t, 0] < 0:
                continue
            for w in range(4):
                out[pos[l, t, w]] += sg * e[w]


@njit(cache=True)
def _maxmis(x, F):
    m = 0.0
    for i in range(len(x)):
        a = abs(x[i]) * abs(F[i])
        if a > m:
            m = a
    return m


def _R(A):
    """Real form [[Re,-Im],[Im,Re]] of a complex matrix."""
    return np.block([[A.real, -A.imag], [A.imag, A.real]])


def load_arrays(f, a, off, extra_sites=()):
    i1, i2, S, Vb, ea, eb = [], [], [], [], [], []
    lid = []
    for b in a.owned:
        la = f.load_arr.get(b)
        if la is None:
            continue
        lid += list(f.load_id[b])
        o = off[b]
        i1 += list(o + la[0]); i2 += [o + j if j >= 0 else -1 for j in la[1]]
        S += list(la[2]); Vb += list(la[3]); ea += list(la[4]); eb += list(la[5])
    n0 = len(i1)
    site = []
    for b in extra_sites:                        # DER: constant-power injection per node
        if b in off:
            for k in range(len(f.nodes[b])):
                i1.append(off[b] + k); i2.append(-1); S.append(0j); Vb.append(1.0); ea.append(0.); eb.append(0.)
                site.append((b, k))
    return (np.array(i1, np.int64), np.array(i2, np.int64), np.array(S, complex), np.array(Vb, float),
            np.array(ea, float), np.array(eb, float), n0, site, np.array(lid, np.int64))


class _Loads:
    def _init_loads(self, f, a, off, sites):
        (self.i1, self.i2, self.S0, self.Vb, self.ea, self.eb, self.nl, self.site, self.lid) = load_arrays(f, a, off, sites)
        self.unitS = f.unitS[self.lid] if len(self.lid) else np.zeros(0, complex)
        self.S = self.S0.copy()

    def set_load(self, scale=1.0, extra=None, kw=None):
        """kw: optional demand of every load (kW, order of m["loads"]) replacing the base values."""
        self.S[:self.nl] = (self.S0[:self.nl] if kw is None else kw[self.lid] * self.unitS) * scale
        for j, (b, k) in enumerate(self.site):
            self.S[self.nl + j] = extra[b][k] if extra and b in extra else 0j


class NodalArea(_Loads):
    def __init__(self, f, part, aid, V0, sites=()):
        a = part.areas[aid]
        self.id, self.f, self.root = aid, f, a.root
        off, o = {}, 0
        for b in a.owned:
            off[b] = o; o += len(f.nodes[b])
        n = self.n = o
        self.off, self.owned = off, a.owned
        R, C, D = [], [], []
        def put(rows, cols, M):
            rr, cc = np.meshgrid(rows, cols, indexing="ij")
            R.append(rr.ravel()); C.append(cc.ravel()); D.append(M.ravel())
        if aid == 0:
            self.port = np.arange(len(f.nodes[f.source]))
        else:
            self.port = np.asarray(f.uidx[a.head])
        np_ = len(self.port)
        Yr = np.zeros((n, np_), complex); Hr = np.zeros((np_, np_), complex); Hx = np.zeros((np_, n), complex)
        for d in a.owned:
            u = f.parent[d]
            Yuu, Yud, Ydu, Ydd = f.Yg[d]
            dp = off[d] + np.arange(len(f.nodes[d]))
            put(dp, dp, Ydd)
            if u in off:
                up = off[u] + f.uidx[d]
                put(up, up, Yuu); put(up, dp, Yud); put(dp, up, Ydu)
            else:
                ui = f.uidx[d] if aid == 0 else np.arange(np_)
                Yr[np.ix_(dp, ui)] += Ydu; Hr[np.ix_(ui, ui)] += Yuu; Hx[np.ix_(ui, dp)] += Yud
            if f.bus_shunt[d] is not None:
                put(dp, dp, f.bus_shunt[d])
        Y = sp.csr_matrix((np.concatenate(D), (np.concatenate(R), np.concatenate(C))), shape=(n, n))
        Y.sum_duplicates()
        self.yp, self.yi, self.yd = Y.indptr.astype(np.int64), Y.indices.astype(np.int64), Y.data
        self.Hr = Hr
        nz = np.nonzero(np.any(Yr != 0, axis=1))[0]
        self.hb, self.Yrs, self.Hxs = nz, Yr[nz], Hx[:, nz]          # nodes next to the border
        self._init_loads(f, a, off, sites)
        self.children = a.children
        self.cpos = {c: off[part.areas[c].root] + np.asarray(f.uidx[part.areas[c].head]) for c in a.children}
        # ---- pattern of the real 2n x 2n Jacobian
        N = 2 * n
        coo = Y.tocoo()
        r0, c0, y = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data
        key = lambda r, c: c * N + r
        br = [key(r0, c0), key(r0, c0 + n), key(r0 + n, c0), key(r0 + n, c0 + n)]
        bv = [y.real, -y.imag, y.imag, y.real]
        lk = np.full((len(self.i1), 4, 4), -1, np.int64)
        for l in range(len(self.i1)):
            p, q = self.i1[l], self.i2[l]
            for t, (s, w) in enumerate(((p, p), (p, q), (q, p), (q, q))):
                if s >= 0 and w >= 0:
                    lk[l, t] = key(s, w), key(s, w + n), key(s + n, w), key(s + n, w + n)
        ck = {}
        for c, p in self.cpos.items():
            z = np.concatenate([p, p + n])
            rr, cc = np.meshgrid(z, z, indexing="ij")
            ck[c] = key(rr, cc)
        allk = np.unique(np.concatenate(br + [lk[lk >= 0].ravel()] + [k.ravel() for k in ck.values()]))
        self.base = np.zeros(len(allk))
        for k, v in zip(br, bv):
            np.add.at(self.base, np.searchsorted(allk, k), v)
        self.lpos = np.where(lk >= 0, np.searchsorted(allk, np.maximum(lk, 0)), -1)
        self.ckpos = {c: np.searchsorted(allk, k) for c, k in ck.items()}
        cols = allk // N
        indptr = np.searchsorted(cols, np.arange(N + 1))
        self.lu = KLU(N, indptr, allk % N)
        self.nnz = len(allk)
        self._rows, self._cols = allk % N, cols
        self.Jd = np.zeros(len(allk))
        self.F = np.zeros(n, complex); self.b = np.zeros(n, complex)
        self.x = np.concatenate([V0[b] for b in a.owned])
        self.v = V0[a.root][self.port].copy() if aid else V0[f.source].copy()
        self.ports = {}                        # child -> (i0, v0, G)
        self.nfac = 0
        self.x_fac = None

    def reset(self, V0):
        f = self.f
        self.x = np.concatenate([V0[b] for b in self.owned])
        self.v = V0[self.root][self.port].copy()
        self.ports = {}
        self.Gs = None
        self.nfac = 0

    # border current and equations ------------------------------------------
    def i_out(self):
        return self.Hr @ self.v + self.Hxs @ self.x[self.hb]

    def residual(self):
        b = self.b
        b[:] = 0
        b[self.hb] = self.Yrs @ self.v
        _resid(self.yp, self.yi, self.yd, self.x, b, self.i1, self.i2, self.S, self.Vb, self.ea, self.eb, self.F)
        for c, pm in self.ports.items():
            p = self.cpos[c]
            self.F[p] += port_current(pm, self.x[p])
        return self.F

    def factor(self, mode=0):
        _jac(self.base, self.x, self.i1, self.i2, self.S, self.Vb, self.ea, self.eb, self.lpos, mode, self.Jd)
        for c, pm in self.ports.items():
            if pm[2] is not None:
                self.Jd[self.ckpos[c]] += pm[2]
        self.lu.factor(self.Jd)
        self.nfac += 1

    def step(self, F):
        z = np.concatenate([-F.real, -F.imag])
        self.lu.solve(z)
        return z[:self.n] + 1j * z[self.n:]

    def solve(self, tol, maxit=25):
        """Newton until every node satisfies KCL within tol (VA)."""
        prev = np.inf
        for it in range(maxit):
            F = self.residual()
            mis = _maxmis(self.x, F)
            if mis <= tol or (mis <= 30 * tol and mis > 0.5 * prev):    # met, or at round-off level
                return it
            prev = mis
            self.factor()
            self.x = self.x + self.step(F)
        return -1

    def reduce(self):
        """Border sensitivity (Kron reduction with the current factorization)."""
        np_ = len(self.port)
        n = self.n
        B = np.zeros((2 * np_, 2 * n))
        B[:np_, self.hb] = self.Yrs.real.T; B[:np_, self.hb + n] = self.Yrs.imag.T
        B[np_:, self.hb] = -self.Yrs.imag.T; B[np_:, self.hb + n] = self.Yrs.real.T
        self.lu.solve(B)
        Xb = np.concatenate([B[:, self.hb], B[:, self.hb + n]], axis=1).T
        return _R(self.Hr) - _R(self.Hxs) @ Xb

    def equivalent(self, kind):
        i0, v0 = self.i_out(), self.v.copy()
        if kind == "const":
            return (i0, v0, None)
        self.factor({"jeq": 0, "zeq": 1, "neq": 2}[kind])
        return (i0, v0, self.reduce())

    # distributed Newton (one linear step per round) --------------------------
    def dn_up(self):
        self.Fk = self.residual().copy()
        self.factor(0)
        self.dx0 = self.step(self.Fk)
        G = self.reduce()
        i0 = self.i_out() + self.Hxs @ self.dx0[self.hb]
        return (i0, self.v.copy(), G)

    def dn_down(self, vnew):
        dv = vnew - self.v
        F = self.Fk.copy()
        F[self.hb] += self.Yrs @ dv
        self.x = self.x + self.step(F)
        self.v = vnew.copy()


def port_current(pm, v):
    i0, v0, G = pm
    if G is None:
        return i0
    d = v - v0
    k = len(d)
    z = G @ np.concatenate([d.real, d.imag])
    return i0 + z[:k] + 1j * z[k:]


# ---------------------------------------------------------------- RAW
@njit(cache=True)
def _loads(x, r, i1, i2, S, Vb, ea, eb, I):
    I[:] = 0
    for l in range(len(i1)):
        p, q = i1[l] + r, i2[l] + r
        v = x[p] - (x[q] if i2[l] >= 0 else 0.0)
        m = abs(v) / Vb[l]
        c = complex(S[l].real * m ** ea[l], -S[l].imag * m ** eb[l]) / v.conjugate()
        I[i1[l]] += c
        if i2[l] >= 0:
            I[i2[l]] -= c


@njit(cache=True)
def _backward(x, r, nb, nd, nu, o, u, mat, A, B, C, D, sh, SH, I, J, Iroot, Jloc, first):
    """x = [root nodes | owned nodes]; returns the largest nodal power
    mismatch of the present voltages (KCL with the new load currents)."""
    Iroot[:] = 0
    J[:] = I
    for k in range(nb):
        if sh[k] >= 0:
            for i in range(nd[k]):
                for j in range(nd[k]):
                    J[o[k] + i] += SH[sh[k], i, j] * x[r + o[k] + j]
    for k in range(nb):                     # local (voltage-dependent) part
        for i in range(nu[k]):
            s = 0j
            for j in range(nu[k]):
                s += C[k, i, j] * x[u[k, j]]
            t = u[k, i] - r
            if t >= 0:
                J[t] += s
            else:
                Iroot[u[k, i]] += s
    mis = 0.0
    if not first:
        for i in range(len(J)):
            m = abs(J[i] - Jloc[i]) * abs(x[r + i])
            if m > mis:
                mis = m
    Jloc[:] = J
    return mis


@njit(cache=True)
def _accumulate(x, r, nb, nd, nu, o, u, D, J, Iroot):
    for k in range(nb - 1, -1, -1):
        for i in range(nu[k]):
            s = 0j
            for j in range(nd[k]):
                s += D[k, i, j] * J[o[k] + j]
            t = u[k, i] - r
            if t >= 0:
                J[t] += s
            else:
                Iroot[u[k, i]] += s


@njit(cache=True)
def _forward(x, r, nb, nd, nu, o, u, A, B, J):
    for k in range(nb):
        for i in range(nd[k]):
            s = 0j
            for j in range(nu[k]):
                s += A[k, i, j] * x[u[k, j]]
            for j in range(nd[k]):
                s -= B[k, i, j] * J[o[k] + j]
            x[r + o[k] + i] = s


class SweepArea(_Loads):
    def __init__(self, f, part, aid, V0, sites=()):
        a = part.areas[aid]
        self.id, self.owned, self.root = aid, a.owned, a.root
        off, o = {}, 0
        for b in a.owned:
            off[b] = o; o += len(f.nodes[b])
        self.off, self.n = off, o
        rn = len(f.nodes[a.root])
        self.port = np.arange(rn) if aid == 0 else np.asarray(f.uidx[a.head])
        r = self.r = rn
        nb = self.nb = len(a.owned)
        w = max(max(len(f.nodes[b]) for b in a.owned), rn)
        z = lambda: np.zeros((nb, w, w), complex)
        self.A, self.B, self.C, self.D = z(), z(), z(), z()
        self.nd = np.zeros(nb, np.int64); self.nu = np.zeros(nb, np.int64); self.o = np.zeros(nb, np.int64)
        self.u = np.zeros((nb, w), np.int64); self.sh = np.full(nb, -1, np.int64); SH = []
        for k, d in enumerate(a.owned):
            p, ui = f.parent[d], np.asarray(f.uidx[d])
            nd, nu = len(f.nodes[d]), len(ui)
            self.nd[k], self.nu[k], self.o[k] = nd, nu, off[d]
            self.u[k, :nu] = (r + off[p] + ui) if p in off else ui
            self.A[k, :nd, :nu], self.B[k, :nd, :nd] = f.A[d], f.B[d]
            self.C[k, :nu, :nu], self.D[k, :nu, :nd] = f.C[d], f.D[d]
            if f.bus_shunt[d] is not None:
                self.sh[k] = len(SH); M = np.zeros((w, w), complex); M[:nd, :nd] = f.bus_shunt[d]; SH.append(M)
        self.SH = np.array(SH) if SH else np.zeros((1, w, w), complex)
        self._init_loads(f, a, off, sites)
        self.children = a.children
        self.cpos = {c: off[part.areas[c].root] + np.asarray(f.uidx[part.areas[c].head]) for c in a.children}
        self.X = np.concatenate([V0[a.root]] + [V0[b] for b in a.owned])
        self.ci = {c: np.zeros(len(p), complex) for c, p in self.cpos.items()}
        self.cm = {c: np.zeros(len(p), complex) for c, p in self.cpos.items()}
        self.I = np.zeros(o, complex); self.J = np.zeros(o, complex); self.Jl = np.zeros(o, complex)
        self.Iroot = np.zeros(rn, complex); self.Iroot_prev = np.zeros(rn, complex)
        self.first = True

    def reset(self, V0):
        self.X = np.concatenate([V0[self.root]] + [V0[b] for b in self.owned])
        for c in self.ci:
            self.ci[c][:] = 0
        self.first = True

    def backward(self):
        _loads(self.X, self.r, self.i1, self.i2, self.S, self.Vb, self.ea, self.eb, self.I)
        mis = _backward(self.X, self.r, self.nb, self.nd, self.nu, self.o, self.u, self.A, self.A, self.B, self.C,
                        self.D, self.sh, self.SH, self.I, self.J, self.Iroot, self.Jl, self.first)
        if not self.first:                     # border mismatch: change of the shunt part of i_out
            mis = max(mis, float(np.max(np.abs(self.X[:self.r]) * np.abs(self.Iroot - self.Iroot_prev))) if self.id else 0.0)
        self.Iroot_prev[:] = self.Iroot
        for c, p in self.cpos.items():
            self.J[p] += self.ci[c]
        _accumulate(self.X, self.r, self.nb, self.nd, self.nu, self.o, self.u, self.D, self.J, self.Iroot)
        self.first = False
        return mis

    def i_out(self):
        return self.Iroot[self.port].copy()

    def forward(self):
        _forward(self.X, self.r, self.nb, self.nd, self.nu, self.o, self.u, self.A, self.B, self.J)
