"""Star search: which flybys to make, and when, without being told the route.

After Landau, Campagnola and Pellegrini, "Star searches for patched-conic trajectories", J. Astronaut. Sci. 69, 1613-1648
(2022), written anew for Halo. Every encounter is a point of a grid (body, date). The arcs between two points are computed
once: every branch of Lambert's problem and, for two encounters with the same body, resonant arcs with and without a burn
near aphelion (v-infinity leveraging). Encounter by encounter, each arc that leaves a point then keeps the cheapest arc
that arrives there. The work grows with the number of flybys and not with the number of routes.

What a route costs on the grid: the launch energy at its price, the burns, and at each flyby the change of velocity that
is left after the largest turn of the planet. The dates are only as fine as the grid, so the best routes are searched
again by `workflows.design_mga` with free dates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import _kernels as K
from . import constants as C
from . import spice

F = np.asfortranarray
MU = C.GM["SUN"]
RATIOS = ((1, 1), (2, 1), (3, 1), (3, 2))            # turns of the planet : turns of the spacecraft
EARLY = np.array([-42, -36, -30, -25, -20, -15, -10, -5, 5, 10, 15, 20, 25, 30, 36, 42.0])      # days before or after the resonance
CRANKS = np.radians([0.0, 180.0, 45.0, 90.0, 135.0, 225.0, 270.0, 315.0])


@dataclass
class StarSpec:
    departure: str
    target: str
    launch: tuple                                    # (first, last) day, MJD2000
    flybys: tuple = ("VENUS", "EARTH", "MARS")       # bodies that may be used
    max_flybys: int = 3
    tof_max: float = 3650.0                          # whole flight [days]
    vinf_max: float = 4.0                            # at launch [km/s]
    dv_max: float = 1.5                              # burns before the arrival, on the grid [km/s]
    arrival: str = "flyby"                           # "flyby" | "rendezvous" | "orbit"
    rp_target: float = 0.0
    e_target: float = 0.0
    c3_price: float = 0.06                           # as in MGASpec
    altitude: float = 300.0                          # lowest flyby [km] (giants: 5 % of the radius at least)
    fine: float = 1.0                                # > 1: finer grid
    keep: int = 250                                  # arrivals kept at one point


@dataclass
class _States:
    """Arrivals: point of the grid, v-infinity [km/s], cost, launch date, and how they came about."""
    node: np.ndarray
    vin: np.ndarray
    cost: np.ndarray
    t0: np.ndarray
    parent: np.ndarray
    vout: np.ndarray
    burn: np.ndarray
    body: np.ndarray = field(default=None)


def _period(a):
    return 2 * np.pi * np.sqrt(a**3 / MU) / C.DAY


def _rp_min(name, altitude):
    r = C.RADIUS[name]
    return r + max(altitude, 0.05 * r if r > 2e4 else 0.0)


def leg_limits(a1, a2):
    """Shortest and longest flight [days] and largest number of whole turns between two bodies, from their semi-major axes."""
    hohmann = np.pi * np.sqrt((0.5 * (a1 + a2)) ** 3 / MU) / C.DAY
    if max(a1, a2) > 2.5 * C.AU:
        return 0.25 * hohmann, 1.6 * hohmann, 0
    return max(0.25 * hohmann, 30.0), 2.3 * _period(max(a1, a2)), 2


def grid(a, t0, t1, fine=1.0):
    """Dates [MJD2000] at which a body with semi-major axis a [km] can be met."""
    step = float(np.clip(_period(a) / 50.0, 4.0, 30.0)) / fine
    return np.arange(t0, t1 + step, step)


def _arrival_cost(spec, v):
    if spec.arrival == "flyby":
        return np.zeros_like(v)
    if spec.arrival == "rendezvous" or not spec.rp_target:
        return v
    mu, rp = C.GM[spec.target], spec.rp_target
    return np.sqrt(v**2 + 2 * mu / rp) - np.sqrt(mu * (1 + spec.e_target) / rp)


class StarSearch:
    def __init__(self, spec: StarSpec, progress=print, cancel=lambda: False, states=None, sma=None):
        """states(name, et) and sma(name) [km]: for targets that are not planets (`workflows.BodySet`)."""
        from .workflows import BodySet
        known = BodySet()
        states, sma = states or known.state, sma or (lambda b: known.sma_au(b) * C.AU)
        self.spec, self.progress, self.cancel = spec, progress, cancel
        s = spec
        self.bodies = list(dict.fromkeys(b.upper() for b in s.flybys))
        t0, t1 = s.launch[0], s.launch[1] + s.tof_max
        self.dep, self.tgt = (s.departure.upper(), s.target.upper()) if s.target.upper() in C.SMA else (s.departure.upper(), s.target)
        names = list(dict.fromkeys([self.dep, *self.bodies, self.tgt]))
        self.a = {b: float(sma(b)) for b in names}
        self.t, self.x = {}, {}
        for b in names:
            self.t[b] = grid(self.a[b], t0, t1, s.fine)
            self.x[b] = np.atleast_2d(states(b, spice.mjd2000_to_et(self.t[b])))
        self.legs = {}

    # ---- arcs between two different points of the grid
    def lambert_legs(self, b1, b2, last=False):
        """All arcs b1 -> b2: (first point, second point, v-infinity out, v-infinity in), sorted by the first point."""
        key = (b1, b2)
        if key in self.legs:
            return self.legs[key]
        lo, hi, revs = leg_limits(self.a[b1], self.a[b2])
        t1, t2 = self.t[b1], self.t[b2]
        i, j = np.nonzero((t2[None] - t1[:, None] >= lo) & (t2[None] - t1[:, None] <= hi))
        out = []
        nmax = 2 * revs + 1
        for a in range(0, len(i), 200_000):
            ii, jj = i[a: a + 200_000], j[a: a + 200_000]
            x1, x2 = self.x[b1][ii], self.x[b2][jj]
            v1, v2, n = K.md_lambert_all(nmax, F(x1[:, :3].T), F(x2[:, :3].T), (t2[jj] - t1[ii]) * C.DAY, MU, revs)
            for k in range(nmax):
                d1, d2 = v1[:, k].T - x1[:, 3:], v2[:, k].T - x2[:, 3:]
                ok = (n > k) & (np.sum(d1**2, 1) < 15.0**2) & (np.sum(d2**2, 1) < (22.0 if b2 == self.tgt else 15.0) ** 2)
                out.append((ii[ok], jj[ok], d1[ok], d2[ok]))
        i, j, d1, d2 = (np.concatenate([o[q] for o in out]) for q in range(4))
        o = np.argsort(i, kind="stable")
        self.legs[key] = (i[o], j[o], d1[o], d2[o], np.searchsorted(i[o], np.arange(len(t1) + 1)))
        return self.legs[key]

    # ---- arcs that come back to the same body
    def returns(self, b, node, vin, cost, launch=False):
        """Resonant arcs from the arrivals (node, vin, cost), without a burn, and arcs that come back a little earlier or later
        with one burn near aphelion. Returns index of the arrival, second point, v-infinity out and in, burn, cost."""
        t, X = self.t[b], self.x[b]
        x = X[node]
        r, vp = x[:, :3], x[:, 3:]
        R, Vp = np.linalg.norm(r, axis=1), np.linalg.norm(vp, axis=1)
        V = np.linalg.norm(vin, axis=1)
        T = _period(self.a[b])
        e1 = vp / Vp[:, None]
        e3 = np.cross(r, vp)
        e3 /= np.linalg.norm(e3, axis=1)[:, None]
        e2 = np.cross(e3, e1)
        mu, rp = C.GM[b], _rp_min(b, self.spec.altitude)
        step = t[1] - t[0]
        dmax = np.pi if launch else 2 * np.arcsin(1.0 / (1.0 + rp * V**2 / mu))
        offsets = [k for k in dict.fromkeys(np.rint(EARLY / step).astype(int)) if k]
        res = []
        for N, M in RATIOS:
            P = N * T / M
            a = (MU * (P * C.DAY / (2 * np.pi)) ** 2) ** (1 / 3)
            vs2 = MU * (2 / R - 1 / a)
            cp = (vs2 - Vp**2 - V**2) / (2 * Vp * V)
            good = np.abs(cp) <= 1
            if not good.any():
                continue
            for c, crank in enumerate(CRANKS[:2] if launch else CRANKS):
                q = np.nonzero(good)[0]
                sp = np.sqrt(1 - cp[q] ** 2)
                vout = V[q, None] * (cp[q, None] * e1[q] + sp[:, None] * (np.cos(crank) * e2[q] + np.sin(crank) * e3[q]))
                if launch:
                    dv = np.zeros(len(q))
                else:
                    cg = np.clip(np.sum(vin[q] * vout, 1) / V[q] ** 2, -1, 1)
                    dv = 2 * V[q] * np.sin(0.5 * np.clip(np.arccos(cg) - dmax[q], 0, np.pi))
                keep = cost[q] + dv < self.limit
                q, vout, dv = q[keep], vout[keep], dv[keep]
                if not len(q):
                    continue
                j0 = np.rint((t[node[q]] + N * T - t[0]) / step).astype(int)
                ok = j0 < len(t)
                res.append((q[ok], j0[ok], vout[ok], vout[ok], np.zeros(ok.sum()), cost[q][ok] + dv[ok]))
                if c > 1:
                    continue
                # with a burn: fly to aphelion, then Lambert's problem to the body at another date
                v0 = vp[q] + vout
                r0 = r[q]
                rn = R[q]
                ev = np.cross(v0, np.cross(r0, v0)) / MU - r0 / rn[:, None]
                e = np.linalg.norm(ev, axis=1)
                cE = np.clip((1 - rn / a) / np.maximum(e, 1e-9), -1, 1)
                E = np.arccos(cE) * np.sign(np.sum(r0 * v0, 1) + 1e-12)
                tA = ((np.pi - (E - e * np.sin(E))) % (2 * np.pi)) / (2 * np.pi) * P
                rA, vA, _ = K.md_kepler_batch(F(r0.T), F(v0.T), tA * C.DAY, MU)
                for off in offsets:
                    j = j0 + off
                    ok = (j < len(t)) & (j >= 0)
                    ok[ok] &= t[j[ok]] - t[node[q[ok]]] - tA[ok] > 20.0
                    if not ok.any():
                        continue
                    x2 = X[j[ok]]
                    tof = (t[j[ok]] - t[node[q[ok]]] - tA[ok]) * C.DAY
                    w1, w2, sol, burn = K.md_lambert_batch(F(rA[:, ok]), F(vA[:, ok]), F(x2[:, :3].T), F(x2[:, 3:].T), tof, MU,
                                                           M - 1, 1.0, 0.0)
                    total = cost[q][ok] + dv[ok] + burn
                    fine = (sol > 0) & (total < self.limit)
                    k = np.nonzero(ok)[0][fine]
                    res.append((q[k], j[k], vout[k], (w2.T - x2[:, 3:])[fine], burn[fine], total[fine]))
        if not res:
            return None
        return tuple(np.concatenate([o[k] for o in res]) for k in range(6))

    # ---- the search
    def _thin(self, s: _States, n_nodes):
        """At each point keep the cheapest arrivals, one for each cell of 0.4 km/s of v-infinity."""
        o = np.lexsort((s.cost, s.node))
        cell = np.rint(s.vin[o] / 0.4).astype(np.int64)
        key = (((s.node[o].astype(np.int64) * 128 + cell[:, 0] + 64) * 128) + cell[:, 1] + 64) * 128 + cell[:, 2] + 64
        _, first = np.unique(key, return_index=True)
        o = o[np.sort(first)]
        start = np.searchsorted(s.node[o], np.arange(n_nodes + 1))
        rank = np.arange(len(o)) - start[s.node[o]]
        o = o[rank < self.spec.keep]
        t = _States(s.node[o], s.vin[o], s.cost[o], s.t0[o], s.parent[o], s.vout[o], s.burn[o])
        return t, np.searchsorted(t.node, np.arange(n_nodes + 1))

    def run(self):
        s = self.spec
        dep, tgt = self.dep, self.tgt
        self.limit = s.dv_max + s.c3_price * s.vinf_max**2
        found = []                                              # (cost, stage, target point, v out, v in, burn, parent)
        self.stages = []
        # launch
        now = {}
        L = np.nonzero(self.t[dep] <= s.launch[1])[0]
        for b in dict.fromkeys([*self.bodies, tgt]):
            if b == dep:
                continue
            i, j, d1, d2, start = self.lambert_legs(dep, b)
            n = start[len(L)]
            v2 = np.sum(d1[:n] ** 2, 1)
            q = np.nonzero(v2 <= s.vinf_max**2)[0]
            st = _States(j[q], d2[q], s.c3_price * v2[q], self.t[dep][i[q]], np.full(len(q), -1), d1[q], np.zeros(len(q)))
            if b == tgt:
                self._arrive(found, 0, None, st)
            if b in self.bodies:
                now[b] = st
        if dep in self.bodies:                                 # out and back to the departure planet with one burn
            Vs = np.linspace(0.4 * s.vinf_max, s.vinf_max, 12)
            node = np.repeat(L, len(Vs))
            vin = np.zeros((len(node), 3))
            vin[:, 0] = np.tile(Vs, len(L))
            out = self.returns(dep, node, vin, s.c3_price * vin[:, 0] ** 2, launch=True)
            if out is not None:
                q, j, vo, vi, burn, cost = out
                now[dep] = _States(j, vi, cost, self.t[dep][node[q]], np.full(len(q), -1), vo, burn)
        self.progress(f"{sum(len(l[0]) for l in self.legs.values()):,} arcs from {dep.title()}")
        for stage in range(1, s.max_flybys + 1):
            if self.cancel():
                raise InterruptedError
            kept = {}
            for b, st in now.items():
                if len(st.node):
                    kept[b] = self._thin(st, len(self.t[b]))
            self.stages.append({b: k[0] for b, k in kept.items()})
            new = {}
            for b, (st, start) in kept.items():
                rp = _rp_min(b, s.altitude)
                for b2 in dict.fromkeys([*(self.bodies if stage < s.max_flybys else []), tgt]):
                    i, j, d1, d2, ls = self.lambert_legs(b, b2)
                    parts = []
                    for k in np.nonzero(np.diff(start) > 0)[0]:
                        a, z = start[k], start[k + 1]
                        p, w = ls[k], ls[k + 1]
                        if p == w:
                            continue
                        c, ib = K.md_star_step(F(st.vin[a:z].T), st.cost[a:z], F(d1[p:w].T), np.zeros(w - p), C.GM[b], rp)
                        ok = np.nonzero(c < self.limit)[0]
                        if len(ok):
                            parts.append((ok + p, c[ok], ib[ok] - 1 + a))
                    if parts:
                        l_, c, par = (np.concatenate([o[q] for o in parts]) for q in range(3))
                        n2 = _States(j[l_], d2[l_], c, st.t0[par], par, d1[l_], np.zeros(len(l_)))
                        n2.body = np.full(len(l_), b)
                        self._add(new, found, stage, b, b2, n2)
                if stage < s.max_flybys:
                    n = np.minimum(np.diff(start), 60)
                    top = np.concatenate([np.arange(a, a + k) for a, k in zip(start[:-1], n)])
                    out = self.returns(b, st.node[top], st.vin[top], st.cost[top])
                    if out is not None:
                        q, j, vo, vi, burn, cost = out
                        par = top[q]
                        n2 = _States(j, vi, cost, st.t0[par], par, vo, burn)
                        n2.body = np.full(len(q), b)
                        self._add(new, found, stage, b, b, n2)
            now = {b: _States(*(np.concatenate([getattr(q, f) for q in v]) for f in _States.__dataclass_fields__))
                   for b, v in new.items()}
            for b, st in now.items():                           # the thinned table must still know the body before
                st.vout = np.c_[st.vout, [self._code(q) for q in st.body]] if len(st.node) else st.vout
            self.progress(f"{stage} flyby{'s' if stage > 1 else ''}: {sum(len(v.node) for v in now.values()):,} ways on, "
                          f"{sum(len(f[0]) for f in found if f[1] == stage):,} arrivals at {tgt.title()}")
        return self._best(found)

    def _code(self, b):
        return float(self.bodies.index(b))

    def _add(self, new, found, stage, b, b2, st):
        ok = self.t[b2][st.node] - st.t0 <= self.spec.tof_max
        st = _States(*(getattr(st, f)[ok] for f in _States.__dataclass_fields__))
        if b2 == self.tgt:
            self._arrive(found, stage, b, st)
        if b2 in self.bodies and stage < self.spec.max_flybys:
            new.setdefault(b2, []).append(st)

    def _arrive(self, found, stage, b, st):
        ok = self.t[self.tgt][st.node] - st.t0 <= self.spec.tof_max
        v = np.linalg.norm(st.vin, axis=1)
        found.append(((st.cost + _arrival_cost(self.spec, v))[ok], stage, b, st.node[ok], st.parent[ok], st.vin[ok], st.vout[ok],
                      st.t0[ok]))

    def _trace(self, stage, b, parent):
        """Bodies and dates of the flybys, from the last one back, and the arcs into them."""
        seq, t, arcs = [], [], []
        while b is not None:
            st = self.stages[stage - 1][b]
            seq.append(b)
            t.append(float(self.t[b][st.node[parent]]))
            arcs.append((st.vout[parent, :3].copy(), st.vin[parent].copy(), float(st.burn[parent])))
            before = self.bodies[int(st.vout[parent, 3])] if stage > 1 else None
            parent, b, stage = int(st.parent[parent]), before, stage - 1
        return seq[::-1], t[::-1], arcs[::-1]

    def _best(self, found, per_table=6000, each=3, apart=60.0):
        """For each route its cheapest trajectories, up to `each`, with a date that differs by more than `apart` days."""
        rows = {}
        for cost, stage, b, node, parent, vin, vout, t0 in found:
            for k in np.argsort(cost, kind="stable")[:per_table]:
                seq, t, arcs = ([], [], []) if stage == 0 else self._trace(stage, b, int(parent[k]))
                arcs = [*arcs, (vout[k, :3], vin[k], 0.0)]
                arr = float(self.t[self.tgt][node[k]])
                rows.setdefault(tuple(seq), []).append(dict(
                    flybys=seq, cost=float(cost[k]), epochs=[float(t0[k]), *t, arr], vinf_arr=float(np.linalg.norm(vin[k])),
                    burns=sum(a[2] for a in arcs), arcs=arcs, days=arr - float(t0[k])))
        out = []
        for found_ in rows.values():
            chosen = []
            for q in sorted(found_, key=lambda r: r["cost"]):
                if len(chosen) < each and all(np.abs(np.subtract(q["epochs"], c["epochs"])).max() > apart for c in chosen):
                    chosen.append(q)
            out += chosen
        return sorted(out, key=lambda r: r["cost"])


def decision_vector(row, problem):
    """A row of `star_search` written as the variables of an "mga-1dsm" problem (`halo.mga.MGAProblem`), where a search with
    free dates can start. The burn of each leg goes to aphelion on arcs that have one, and else to where less than two
    thirds of a turn remain."""
    e = np.asarray(row["epochs"], float)
    T = np.diff(e)
    X = [problem.table().eval(b, t * C.DAY + problem.time_offset)[0] for b, t in zip(problem.sequence, e)]
    v = np.asarray(row["arcs"][0][0], float)
    V = np.linalg.norm(v)
    x = [e[0], (np.arctan2(v[1], v[0]) / (2 * np.pi)) % 1.0, 0.5 * (1.0 + np.cos(np.arcsin(np.clip(v[2] / V, -1, 1)) + np.pi / 2)), V]
    before = v
    for k, (out, into, burn) in enumerate(row["arcs"]):
        r, w = X[k][:3], X[k][3:] + out
        if k:
            a, b = np.linalg.norm(before), np.linalg.norm(out)
            ih = before / a
            jh = np.cross(ih, X[k][3:])
            jh /= np.linalg.norm(jh)
            kh = np.cross(ih, jh)
            turn = max(np.arccos(np.clip(ih @ out / b, -1, 1)), 1e-3)
            mu, R = problem.bodies[k].mu, problem.bodies[k].radius
            rp = (1.0 / np.sin(0.5 * turn) - 1.0) * mu / a**2 / R
            x += [np.arctan2(out @ kh, out @ jh), np.clip(rp, max(problem.rp[0], problem.bodies[k].safe_radius / R), problem.rp[1])]
        rn = np.linalg.norm(r)
        a = 1.0 / (2.0 / rn - w @ w / MU)
        share = 0.3
        if a > 0:
            P = _period(a)
            share = max(share, 1.0 - 0.65 * P / T[k])
            if burn > 0:
                ev = np.cross(w, np.cross(r, w)) / MU - r / rn
                q = np.linalg.norm(ev)
                E = np.arccos(np.clip((1 - rn / a) / max(q, 1e-9), -1, 1)) * np.sign(r @ w + 1e-12)
                share = ((np.pi - (E - q * np.sin(E))) % (2 * np.pi)) / (2 * np.pi) * P / T[k]
        x += [np.clip(share, 0.01, 0.99), T[k]]
        before = np.asarray(into, float)
    return np.array(x, float)


def star_search(spec: StarSpec, progress=print, cancel=lambda: False, states=None, sma=None):
    """The routes found and their dates, cheapest first: list of dict(flybys, epochs, cost, burns, days, vinf_arr)."""
    return StarSearch(spec, progress, cancel, states, sma).run()
