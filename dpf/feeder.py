"""Three-phase feeder model extracted from OpenDSS and a generalized
backward/forward sweep (BFS) built on Kersting-style two-port matrices.

Every series element (line, switch, transformer, regulator bank) between an
upstream bus u and a downstream bus d is reduced from its OpenDSS primitive
admittance matrix

    [I_u]   [Y_uu Y_ud] [V_u]
    [I_d] = [Y_du Y_dd] [V_d]        (currents INTO the element)

to the generalized form used by the sweep

    V_d = A V_u - B J_d ,     I_u = C V_u + D J_d

where J_d is the current leaving the element at d (towards bus d) and I_u the
current entering it at u:  A = -Y_dd^-1 Y_du,  B = Y_dd^-1,
C = Y_uu - Y_ud Y_dd^-1 Y_du (no-load/shunt admittance),  D = -Y_ud Y_dd^-1.
For a plain series line A = D = I, B = Z and C = 0, i.e. the textbook V-I BFS.
Regulator taps are frozen at the positions found by OpenDSS (control off).
Loads use the OpenDSS exponential family (model 1: P,Q const; 2: const Z;
3: const P, quadratic Q; 4: CVR exponents; 5: const |I|).
"""
from __future__ import annotations
import os, json, pickle, math
import numpy as np

_PKG_FEEDERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "feeders", "IEEETestCases")
FEEDER_DIR = os.environ.get(
    "DPF_FEEDER_DIR",
    _PKG_FEEDERS if os.path.isdir(_PKG_FEEDERS)
    else "feeders/IEEETestCases")
MASTER = {
    "ieee13": ("13Bus", "IEEE13Nodeckt.dss"),
    "ieee34": ("34Bus", "ieee34Mod1.dss"),
    "ieee123": ("123Bus", "IEEE123Master.dss"),
    "ieee8500": ("8500-Node", "Master-unbal.dss"),
    "ckt5": ("../EPRITestCircuits/ckt5", "Master_ckt5.dss"),
    "eulv": ("../EuropeanLV", "Master_pf.dss"),
}
STUB_EULV = 0.0      # ohm; line stubs of the European LV network are kept (see experiments/stubs.py)
EULV_PEAK = 45       # hour of the largest aggregate demand in the 20-day record


def eulv_profiles():
    """Hourly demand (kW) of the 8,087 loads of the European LV network."""
    fn = os.path.join(FEEDER_DIR, "..", "EuropeanLV", "profiles.npz")
    return np.load(fn)["kw"].astype(float)
OPENED = {}          # no line needs to be opened in the feeders used
CACHE = os.path.join(os.path.dirname(__file__), "..", "data")


def _bus_of(spec):
    return spec.split(".")[0].lower()


def extract(name: str, load_mult: float = 1.0):
    """Compile the OpenDSS case, solve with regulators active, freeze taps,
    re-solve, and return a plain-python model plus the OpenDSS reference."""
    import opendssdirect as dss
    sub, fn = MASTER[name]
    cwd = os.getcwd()
    os.chdir(os.path.join(FEEDER_DIR, sub))
    try:
        dss.Text.Command("clear")
        dss.Text.Command(f"compile [{fn}]")
    finally:
        os.chdir(cwd)
    if name == "eulv":                    # loads are defined at 1 kW: set the peak-hour demand
        kw = eulv_profiles()[:, EULV_PEAK]
        for nm in dss.Loads.AllNames():               # LOADk takes row k-1 of the profiles
            dss.Loads.Name(nm)
            dss.Loads.kW(float(kw[int(nm[4:]) - 1]))
    # avoid OpenDSS's silent switch to constant-Z outside [Vminpu, Vmaxpu]
    dss.Text.Command(f"batchedit load..* vminpu=0.70 vmaxpu=1.30")
    dss.Text.Command("set maxiterations=200 maxcontroliter=200 tolerance=1e-10")
    dss.Text.Command(f"set mode=snap controlmode=static loadmult={load_mult}")
    # switches: OpenDSS gives them a default 1 mOhm; use a negligible value so
    # that the reference is consistent with removing them from the model
    ok = dss.Lines.First()
    sws = []
    while ok:
        if dss.Lines.IsSwitch():
            sws.append(dss.Lines.Name())
        ok = dss.Lines.Next()
    for nm in sws:
        dss.Text.Command(f"edit Line.{nm} r1=1e-6 x1=1e-6 r0=1e-6 x0=1e-6 c1=0 c0=0 length=1 units=none")
    for nm in OPENED.get(name, []):
        dss.Text.Command(f"disable {nm}")
    dss.Solution.Solve()
    assert dss.Solution.Converged(), "OpenDSS did not converge"
    dss.Text.Command("set controlmode=off")
    dss.Solution.Solve()
    assert dss.Solution.Converged()

    # ---- bus data
    buses = {}
    for b in dss.Circuit.AllBusNames():
        if b.lower().endswith("_open"):
            continue
        dss.Circuit.SetActiveBus(b)
        nodes = [n for n in dss.Bus.Nodes() if n != 0]
        v = np.array(dss.Bus.Voltages()).reshape(-1, 2)
        v = v[:, 0] + 1j * v[:, 1]
        kvb = dss.Bus.kVBase()
        order = np.argsort(nodes)
        buses[b.lower()] = dict(nodes=[nodes[i] for i in order],
                                V=v[order], kVLN=kvb)
    vs = dss.Vsources
    vs.First()
    dss.Circuit.SetActiveElement("Vsource." + vs.Name())
    source = _bus_of(dss.CktElement.BusNames()[0])

    # ---- series (PD) elements
    elems = []
    gshunts = []          # grounding reactors (both terminals on one bus)
    for cls in ("Line", "Transformer", "Reactor"):
        names = getattr(dss, cls + "s").AllNames() if hasattr(dss, cls + "s") else []
        for nm in names:
            if nm == "NONE":
                continue
            dss.Circuit.SetActiveElement(f"{cls}.{nm}")
            if not dss.CktElement.Enabled() or dss.CktElement.NumTerminals() < 2:
                continue
            nt = dss.CktElement.NumTerminals()
            if any(dss.CktElement.IsOpen(t, 0) for t in range(1, nt + 1)):
                continue
            bn = [_bus_of(x) for x in dss.CktElement.BusNames()]
            if cls == "Reactor" and bn[0] == bn[1]:
                nc = dss.CktElement.NumConductors()
                no = dss.CktElement.NodeOrder()
                y = np.array(dss.CktElement.YPrim()).reshape(-1, 2)
                Y = (y[:, 0] + 1j * y[:, 1]).reshape(nt * nc, nt * nc)
                gshunts.append(dict(name=nm, bus=bn[0], nodes=list(no), Y=Y))
                continue
            if len(set(bn)) > 2:
                raise ValueError(f"{cls}.{nm}: more than two buses")
            if bn[0] == bn[1] or any(x.endswith("_open") for x in bn):
                continue  # open switch (DSS C-API reconnects it to a dummy bus)
            nc = dss.CktElement.NumConductors()
            no = dss.CktElement.NodeOrder()
            y = np.array(dss.CktElement.YPrim()).reshape(-1, 2)
            Y = (y[:, 0] + 1j * y[:, 1]).reshape(nt * nc, nt * nc)
            conds = [(bn[t], no[t * nc + k]) for t in range(nt) for k in range(nc)]
            bn = [bn[0], bn[1]]
            is_sw = False
            if cls == "Line":
                dss.Lines.Name(nm)
                is_sw = bool(dss.Lines.IsSwitch())
                dss.Circuit.SetActiveElement(f"{cls}.{nm}")
            kind = {"Line": "switch" if is_sw else "line",
                    "Transformer": "xfmr", "Reactor": "reactor"}[cls]
            if cls == "Transformer":
                ok_rc = dss.RegControls.Count() and dss.RegControls.First()
                regs = set()
                while ok_rc:
                    regs.add(dss.RegControls.Transformer().lower())
                    if not dss.RegControls.Next() > 0:
                        break
                if nm.lower() in regs:
                    kind = "regulator"
            elems.append(dict(name=f"{cls}.{nm}", kind=kind, buses=bn,
                              conds=conds, Y=Y))

    # ---- loads
    loads = []
    L = dss.Loads
    ok = L.First()
    while ok:
        nm = L.Name()
        dss.Circuit.SetActiveElement("Load." + nm)
        if dss.CktElement.Enabled():
            bus = _bus_of(dss.CktElement.BusNames()[0])
            no = dss.CktElement.NodeOrder()
            ph = L.Phases()
            delta = bool(L.IsDelta())
            kv = L.kV()
            model = L.Model()
            a, b = {1: (0, 0), 2: (2, 2), 3: (0, 2), 5: (1, 1),
                    4: (L.CVRwatts(), L.CVRvars())}.get(model, (None, None))
            if a is None:
                raise ValueError(f"load model {model} not supported ({nm})")
            if delta:
                br = [(no[0], no[1])] if ph == 1 else \
                     [(no[k], no[(k + 1) % ph]) for k in range(ph)]
                vb = kv * 1e3
            else:
                neu = no[ph] if len(no) > ph else 0
                br = [(no[k], neu) for k in range(ph)]
                vb = kv * 1e3 / (math.sqrt(3) if ph > 1 else 1.0)
            # actual kW in effect (includes loadmult)
            p, q = L.kW() * load_mult, L.kvar() * load_mult
            loads.append(dict(name=nm, bus=bus, branches=br, model=model,
                              S0=(p + 1j * q) * 1e3 / ph, Vb=vb, a=a, b=b,
                              delta=delta))
        ok = L.Next()

    # ---- shunt capacitors
    shunts = []
    C = dss.Capacitors
    ok = C.First()
    while ok:
        nm = C.Name()
        dss.Circuit.SetActiveElement("Capacitor." + nm)
        if dss.CktElement.Enabled():
            bn = dss.CktElement.BusNames()
            nc = dss.CktElement.NumConductors()
            no = dss.CktElement.NodeOrder()
            y = np.array(dss.CktElement.YPrim()).reshape(-1, 2)
            Y = (y[:, 0] + 1j * y[:, 1]).reshape(len(no), len(no))
            # one-terminal capacitor: conductors of terminal 1 only matter
            # (terminal 2 is ground for a shunt bank)
            Y1 = Y[:nc, :nc]
            shunts.append(dict(name=nm, bus=_bus_of(bn[0]),
                               nodes=list(no[:nc]), Y=Y1))
        ok = C.Next()

    for gsh in gshunts:   # node 0 (ground) rows/columns dropped below
        shunts.append(gsh)
    ref = {b: d["V"].copy() for b, d in buses.items()}
    model = dict(name=name, load_mult=load_mult, source=source,
                 buses={b: dict(nodes=d["nodes"], kVLN=d["kVLN"])
                        for b, d in buses.items()},
                 Vsource=ref[source], elems=elems, loads=loads,
                 shunts=shunts, ref=ref,
                 opendss_version=dss.Basic.Version())
    return model


def remove_switches(m):
    """Closed switches have (practically) zero impedance: merge their two
    buses and drop the element from the power-flow model."""
    par = {}
    def find(b):
        while par.get(b, b) != b:
            b = par[b]
        return b
    keep, n = [], 0
    nodes = m["buses"]
    for e in m["elems"]:
        # closed switches and line stubs of (practically) zero impedance
        # (kept in the European LV network, where some carry up to about 100 A)
        stub = STUB_EULV if m["name"] == "eulv" else 2e-5
        if e["kind"] == "switch" or (e["kind"] == "line" and 1 / abs(e["Y"][0, 0]) < stub):
            a, b = find(e["buses"][0]), find(e["buses"][1])
            used = {nd for _, nd in e["conds"] if nd}
            ok = (set(nodes[a]["nodes"]) == used) or (set(nodes[b]["nodes"]) == used)
            if a != b and ok:
                if m["source"] == b or not set(nodes[b]["nodes"]) <= set(nodes[a]["nodes"]):
                    a, b = b, a
                par[b] = a
                nodes[a]["nodes"] = sorted(set(nodes[a]["nodes"]) | set(nodes[b]["nodes"]))
                n += 1
                continue
        keep.append(e)
    for e in keep:
        e["buses"] = [find(b) for b in e["buses"]]
        e["conds"] = [(find(b), nd) for b, nd in e["conds"]]
    m["elems"] = [e for e in keep if e["buses"][0] != e["buses"][1]]
    for L in m["loads"] + m["shunts"]:
        L["bus"] = find(L["bus"])
    m["merged"] = {b: find(b) for b in list(nodes)}
    m["nodes_all"] = {b: list(d["nodes"]) for b, d in nodes.items()}
    m["n_switches_removed"] = n
    return m


def split_by_phase(m):
    """A bus whose phases are fed by different single-phase laterals closes a
    loop in the bus graph although every phase is radial.  Such buses are split
    into one bus per phase group (no electrical change)."""
    import networkx as nx
    m["n_split"] = 0
    for _ in range(50):
        G = nx.Graph()
        for e in m["elems"]:
            G.add_edge(*e["buses"])
        G = G.subgraph(nx.node_connected_component(G, m["source"]))
        cyc = nx.cycle_basis(G)
        if not cyc:
            return m
        done = False
        for b in [x for c in cyc for x in c]:
            gr = {n: n for n in m["buses"][b]["nodes"]}
            def fd(n):
                while gr[n] != n:
                    n = gr[n]
                return n
            sets = [[nd for bb, nd in e["conds"] if bb == b and nd] for e in m["elems"] if b in e["buses"]]
            sets += [[n for br in L["branches"] for n in br if n] for L in m["loads"] if L["bus"] == b]
            sets += [[n for n in S["nodes"] if n] for S in m["shunts"] if S["bus"] == b]
            for S in sets:
                for n in S[1:]:
                    gr[fd(n)] = fd(S[0])
            groups = {}
            for n in gr:
                groups.setdefault(fd(n), []).append(n)
            if len(groups) < 2:
                continue
            mp = {}
            full = m["buses"][b]["nodes"]
            for j, (_, ns) in enumerate(sorted(groups.items())):
                nb = b if j == 0 else f"{b}#{j}"
                m["buses"][nb] = dict(nodes=sorted(ns), kVLN=m["buses"][b]["kVLN"])
                m["ref"][nb] = m["ref"][b][[full.index(n) for n in sorted(ns)]] if j else m["ref"][b]
                for n in ns:
                    mp[n] = nb
            first = m["buses"][b]["nodes"]
            m["ref"][b] = m["ref"][b][[full.index(n) for n in first]]
            for e in m["elems"]:
                if b in e["buses"]:
                    nb = mp[[nd for bb, nd in e["conds"] if bb == b and nd][0]]
                    e["buses"] = [nb if x == b else x for x in e["buses"]]
                    e["conds"] = [(nb if bb == b else bb, nd) for bb, nd in e["conds"]]
            for L in m["loads"]:
                if L["bus"] == b:
                    L["bus"] = mp[[n for br in L["branches"] for n in br if n][0]]
            for S in m["shunts"]:
                if S["bus"] == b:
                    S["bus"] = mp[[n for n in S["nodes"] if n][0]]
            m["n_split"] += 1
            done = True
            break
        if not done:
            raise ValueError("feeder has a genuine loop")
    return m


class Feeder:
    """Radial feeder in tree form with per-element generalized matrices."""

    def __init__(self, m):
        if "merged" not in m:
            m = split_by_phase(remove_switches(m))
        self.m = m
        self.name = m["name"]
        self.source = m["source"]
        self.nodes = {b: list(d["nodes"]) for b, d in m["buses"].items()}
        self.kVLN = {b: d["kVLN"] for b, d in m["buses"].items()}
        self._build_tree()
        self._build_elements()
        self._build_loads()
        self.Vbase = {b: np.full(len(self.nodes[b]), self.kVLN[b] * 1e3)
                      for b in self.order}

    # ---------------- topology
    def _build_tree(self):
        import networkx as nx
        G = nx.MultiGraph()
        for k, e in enumerate(self.m["elems"]):
            G.add_edge(e["buses"][0], e["buses"][1], key=k)
        src = self.source
        comp = nx.node_connected_component(G, src)
        H = nx.Graph()
        for u, v, k in G.edges(keys=True):
            if u in comp:
                H.add_edge(u, v)
        if not nx.is_tree(H):
            raise ValueError("feeder is not radial after removing open switches")
        self.parent = {src: None}
        self.children = {b: [] for b in H.nodes}
        self.order = [src]
        from collections import deque
        q = deque([src])
        while q:
            u = q.popleft()
            for v in sorted(H.neighbors(u), key=str):
                if v not in self.parent:
                    self.parent[v] = u
                    self.children[u].append(v)
                    self.order.append(v)
                    q.append(v)
        self.buses = list(self.order)
        self.depth = {src: 0}
        for b in self.order[1:]:
            self.depth[b] = self.depth[self.parent[b]] + 1
        # group parallel elements by (parent, child)
        self.groups = {b: [] for b in self.order[1:]}
        for k, e in enumerate(self.m["elems"]):
            u, v = e["buses"]
            if u not in self.parent or v not in self.parent:
                continue
            if self.parent.get(v) == u:
                self.groups[v].append(k)
            elif self.parent.get(u) == v:
                self.groups[u].append(k)

    def _build_elements(self):
        self.A, self.B, self.C, self.D = {}, {}, {}, {}
        self.uidx = {}   # positions in parent bus vector used by the element
        self.kind = {}
        self.Yg = {}
        for d in self.order[1:]:
            u = self.parent[d]
            un, dn = self.nodes[u], self.nodes[d]
            # collect node set touched on each side
            us, ds = set(), set()
            for k in self.groups[d]:
                for (bus, nd) in self.m["elems"][k]["conds"]:
                    if nd == 0:
                        continue
                    (us if bus == u else ds).add(nd)
            us, ds = sorted(us), sorted(ds)
            nu, nd_ = len(us), len(ds)
            Y = np.zeros((nu + nd_, nu + nd_), complex)
            kinds = []
            for k in self.groups[d]:
                e = self.m["elems"][k]
                kinds.append(e["kind"])
                idx = []
                for (bus, ndd) in e["conds"]:
                    if ndd == 0:
                        idx.append(-1)
                    elif bus == u:
                        idx.append(us.index(ndd))
                    else:
                        idx.append(nu + ds.index(ndd))
                idx = np.array(idx)
                keep = np.where(idx >= 0)[0]
                Ye = e["Y"]
                for a_ in keep:
                    for b_ in keep:
                        Y[idx[a_], idx[b_]] += Ye[a_, b_]
            if ds != dn:
                raise ValueError(f"bus {d}: element nodes {ds} != bus nodes {dn}")
            if "xfmr" in kinds or np.linalg.cond(Y[nu:, nu:]) > 1e12:
                # e.g. a wye winding whose neutral is grounded only through a
                # reactor at bus d: the shunt is made part of the two-port
                for s in self.m["shunts"]:
                    if s["bus"] == d and not s.get("absorbed"):
                        for a_, na in enumerate(s["nodes"]):
                            for b_, nb in enumerate(s["nodes"]):
                                if na and nb:
                                    Y[nu + dn.index(na), nu + dn.index(nb)] += s["Y"][a_, b_]
                        s["absorbed"] = True
            Yuu, Yud = Y[:nu, :nu], Y[:nu, nu:]
            Ydu, Ydd = Y[nu:, :nu], Y[nu:, nu:]
            self.Yg[d] = (Yuu, Yud, Ydu, Ydd)
            Bm = np.linalg.inv(Ydd)
            self.A[d] = -Bm @ Ydu
            self.B[d] = Bm
            self.C[d] = Yuu - Yud @ Bm @ Ydu
            self.D[d] = -Yud @ Bm
            self.uidx[d] = np.array([un.index(n) for n in us])
            self.kind[d] = "+".join(sorted(set(kinds)))

    def _build_loads(self):
        # per bus: list of (n1idx, n2idx or -1, S0, Vb, a, b)
        self.bus_loads = {b: [] for b in self.order}
        self.load_id = {b: [] for b in self.order}      # index in m["loads"] of each branch
        tq = math.tan(math.acos(0.95))
        self.unitS = np.array([1e3 * (1 + 1j * (L["S0"].imag / L["S0"].real if L["S0"].real else tq))
                               / len(L["branches"]) for L in self.m["loads"]])
        for j, L in enumerate(self.m["loads"]):
            b = L["bus"]
            nd = self.nodes[b]
            for (n1, n2) in L["branches"]:
                self.load_id[b].append(j)
                i1 = nd.index(n1)
                i2 = nd.index(n2) if n2 != 0 else -1
                self.bus_loads[b].append((i1, i2, L["S0"], L["Vb"], L["a"], L["b"]))
        self.bus_shunt = {b: None for b in self.order}
        for s in self.m["shunts"]:
            if s.get("absorbed"):
                continue
            b = s["bus"]
            nd = self.nodes[b]
            n = len(nd)
            Y = np.zeros((n, n), complex)
            for a_, na in enumerate(s["nodes"]):
                if na == 0:
                    continue
                for b_, nb in enumerate(s["nodes"]):
                    if nb == 0:
                        continue
                    Y[nd.index(na), nd.index(nb)] += s["Y"][a_, b_]
            self.bus_shunt[b] = Y if self.bus_shunt[b] is None else self.bus_shunt[b] + Y
        # compact arrays per bus for speed
        self.load_arr = {}
        for b in self.order:
            if self.bus_loads[b]:
                arr = np.array(self.bus_loads[b], dtype=object)
                self.load_arr[b] = (np.array([x[0] for x in self.bus_loads[b]]),
                                    np.array([x[1] for x in self.bus_loads[b]]),
                                    np.array([x[2] for x in self.bus_loads[b]], complex),
                                    np.array([x[3] for x in self.bus_loads[b]], float),
                                    np.array([x[4] for x in self.bus_loads[b]], float),
                                    np.array([x[5] for x in self.bus_loads[b]], float))

    # ---------------- physics
    def load_current(self, b, V, scale=1.0, extra=None):
        """Current drawn from bus b (per node) by loads and shunts at voltage V.
        `scale` multiplies all load powers; `extra` (complex array per node,
        watts+jvars, positive = consumption) adds constant-power injections
        (used for PV)."""
        n = len(V)
        I = np.zeros(n, complex)
        la = self.load_arr.get(b)
        if la is not None:
            i1, i2, S0, Vb, a, bb = la
            V2 = np.where(i2 >= 0, V[np.maximum(i2, 0)], 0)
            Vbr = V[i1] - V2
            v = np.abs(Vbr) / Vb
            S = scale * (S0.real * v ** a + 1j * S0.imag * v ** bb)
            Ibr = np.conj(S / Vbr)
            np.add.at(I, i1, Ibr)
            m = i2 >= 0
            if m.any():
                np.add.at(I, i2[m], -Ibr[m])
        if self.bus_shunt[b] is not None:
            I += self.bus_shunt[b] @ V
        if extra is not None and b in extra:
            I += np.conj(extra[b] / V)
        return I

    def flat_start(self):
        """Source voltage propagated through the A matrices (no load)."""
        V = {self.source: self.m["Vsource"].copy()}
        for d in self.order[1:]:
            u = self.parent[d]
            V[d] = self.A[d] @ V[u][self.uidx[d]]
        return V

    def bfs(self, V0=None, tol=1e-9, maxit=200, scale=1.0, extra=None,
            vsrc=None):
        """Centralized generalized BFS. tol in p.u. (max |dV|/Vbase)."""
        V = {b: v.copy() for b, v in (V0 or self.flat_start()).items()}
        if vsrc is not None:
            V[self.source] = vsrc.copy()
        rev = self.order[::-1]
        for it in range(1, maxit + 1):
            J = {}
            for d in rev:
                Jd = self.load_current(d, V[d], scale, extra)
                for c in self.children[d]:
                    Ic = self.C[c] @ V[d][self.uidx[c]] + self.D[c] @ J[c]
                    np.add.at(Jd, self.uidx[c], Ic)
                J[d] = Jd
            dmax = 0.0
            for d in self.order[1:]:
                u = self.parent[d]
                Vn = self.A[d] @ V[u][self.uidx[d]] - self.B[d] @ J[d]
                dmax = max(dmax, float(np.max(np.abs(Vn - V[d]) / self.Vbase[d])))
                V[d] = Vn
            if dmax < tol:
                return V, it, J
        return V, -it, J

    # ---------------- checks
    def kcl_residual(self, V, scale=1.0, extra=None):
        """Independent physical check computed from the primitive admittance
        matrices (not from the sweep matrices): at every non-source bus, the
        current delivered by the parent element must equal the load/shunt
        current plus the currents entering the child elements (KCL).
        Returns (max |current mismatch| in A, max |power mismatch| in kVA,
        mismatch relative to the source current)."""
        worst_I, worst_S = 0.0, 0.0
        for b in self.order[1:]:
            u = self.parent[b]
            Yuu, Yud, Ydu, Ydd = self.Yg[b]
            Iin = -(Ydu @ V[u][self.uidx[b]] + Ydd @ V[b])
            out = self.load_current(b, V[b], scale, extra).astype(complex)
            for c in self.children[b]:
                cuu, cud, _, _ = self.Yg[c]
                np.add.at(out, self.uidx[c], cuu @ V[b][self.uidx[c]] + cud @ V[c])
            mis = Iin - out
            worst_I = max(worst_I, float(np.max(np.abs(mis))))
            worst_S = max(worst_S, float(np.max(np.abs(V[b] * np.conj(mis)))) / 1e3)
        return worst_I, worst_S

    def err_pu(self, V, Vref):
        e = 0.0
        for b in self.order:
            e = max(e, float(np.max(np.abs(V[b] - Vref[b]) / self.Vbase[b])))
        return e

    def kw_of_loads(self, kw_by_name):
        """Per-load demand vector (order of m["loads"]) from a {name: kW} map or
        from an array indexed by the number in the load name (LOADk -> k-1)."""
        if isinstance(kw_by_name, dict):
            return np.array([kw_by_name[L["name"]] for L in self.m["loads"]])
        return np.array([kw_by_name[int(L["name"][4:]) - 1] for L in self.m["loads"]])

    def total_load_kva(self, scale=1.0):
        return float(sum(abs(L["S0"]) * len(L["branches"]) for L in self.m["loads"])) * scale / 1e3


def load_feeder(name, load_mult=1.0, rebuild=False):
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, f"{name}_x{load_mult:g}.pkl")
    if rebuild or not os.path.exists(fn):
        m = extract(name, load_mult)
        with open(fn, "wb") as f:
            pickle.dump(m, f)
    with open(fn, "rb") as f:
        m = pickle.load(f)
    return Feeder(m)
