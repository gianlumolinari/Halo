"""A trajectory taken into another dynamical model: the trajectory of that model which is nearest to it.

    from halo import model_change, own_trajectory as OWN
    own = OWN.read("flight.csv")
    r = model_change.refine(own, "elliptic")          # or "hill", "circular", "bicircular", "inclined", "ephemeris"
    r.km.max(), r.gap_km, r.x                       # largest distance from the file; what is left open; the states

A trajectory of one model does not obey the equations of another one. It is cut into arcs. The state at the start of each
arc and the times of the joints are free, and Newton's method changes them until each arc, flown in the new model, ends
where the next one begins (multiple shooting). Among all the solutions of this it takes the nearest one to the old states and
times. The first and the last time stay.

With Z the states at the starts of the arcs and at the end, and the times, Z0 the old ones, F(Z) the gaps at the joints and
D = dF/dZ, the step to the nearest point of the linearised condition F + D dZ = 0 is

    dZ = (Z0 - Z) - D^T (D D^T)^-1 [F + D (Z0 - Z)]

Velocity changes keep their dates: at such a joint only the positions have to meet, and the size of the change is a result.

In the models with two bodies on fixed orbits the states are in the synodic frame of the pair, and the time is the angle by
which the real pair has turned. So each state of the result has a date, and the result can be seen in every frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import own_trajectory as OWN
from . import spice, synodic
from .models import BCP, BCP_SB1, ER3BP, ER4BP, Hill, Model
from .propagate import propagate, propagate_batch

NAMES = {"hill": "Hill's problem", "circular": "circular three-body problem", "elliptic": "elliptic three-body problem", "bicircular": "bicircular problem",
         "inclined": "elliptic, inclined four-body problem", "ephemeris": "Sun, Moon and planets (DE440)"}
# the further body of the bicircular and the inclined problem; next to the Sun, the Earth is taken as the Earth and the Moon
FURTHER = {"EM": "SUN", "SE": "MOON", "SM": "JUPITER_BARYCENTER", "SJ": "SATURN_BARYCENTER"}
GROWTH = 30.0                                       # an arc ends where a small change of its start has grown by this factor
MOST = 240                                          # arcs


def choices(own) -> dict:
    """{model: "" or the reason why it does not suit this trajectory}."""
    pair = OWN.pair_for(own)
    if not pair:
        why = "Halo has no pair of bodies for this trajectory"
        return {k: "" if k == "ephemeris" else why for k in NAMES}
    out = dict.fromkeys(NAMES, "")
    f = OWN.VIEWS[pair]
    mu = synodic.pair_mu(f)
    far = float(np.linalg.norm(own.thin(500).view(f)[:, :3] - [1.0 - mu, 0.0, 0.0], axis=1).max())
    limit = 2.0 * (mu / 3.0) ** (1 / 3)                               # twice the distance of L1 and L2 from the smaller body
    if far > limit:
        out["hill"] = f"Hill's problem holds only near the smaller body. This trajectory goes {far / limit * 2:.1f} times as far from it as L1 and L2 are."
    return out


# ------------------------------------------------------------------ the models on the dates of a trajectory
class _Pair:
    """A model with two bodies on fixed orbits, and the way into its coordinates: the synodic frame of the pair, with the angle
    since the first state as the time. The orbits and the place of the further body are those in the middle of the trajectory."""

    def __init__(self, own, key):
        self.own, self.f = own, OWN.VIEWS[OWN.pair_for(own)]
        self.turned = synodic.Turned(self.f, own.et[0], own.et[-1])
        base = OWN._circular(self.f)
        middle = 0.5 * (own.et[0] + own.et[-1])
        self.shift, at = 0.0, float(self.turned.angle(middle))
        further = FURTHER[self.f.key]
        if key == "circular":
            self.model: Model = base
        elif key == "hill":
            self.model = Hill.of(base)
        elif key == "elliptic":
            m = ER4BP.on_date(self.f.pair, middle)
            self.model = ER3BP(mu=base.mu, e=m.e, nu0=m.nu0 - at, lstar=m.lstar, tstar=m.tstar, primaries=base.primaries)
            self.shift = self.model.nu0
        elif key == "inclined":
            m = ER4BP.on_date(self.f.pair, middle, further, split=self.f.key == "SE")
            self.model = replace(m, mu=base.mu, nu0=m.nu0 - at)
            self.shift = self.model.nu0
        elif key == "bicircular":
            if self.f.key == "SE":                                    # the Moon seen from the barycentre of the Earth and the Moon
                p = synodic.convert(spice.state(further, middle, "SUN", "ECLIPJ2000"), middle, "ECLIPJ2000/SUN", self.f) - [1.0 - base.mu, 0, 0, 0, 0, 0]
                m = BCP_SB1(mu=base.mu)
                self.model = replace(m, theta0=float(np.arctan2(p[1], p[0]) - m.omega_em * at))
            else:
                p1 = self.f.pair[0]
                p = synodic.convert(spice.state(further, middle, p1, "ECLIPJ2000"), middle, OWN.Frame("", "", "ECLIPJ2000", p1), self.f)
                m = BCP.system(OWN.SYSTEMS[self.f.key])
                self.model = replace(m, mu=base.mu, theta_s0=float(np.arctan2(p[1], p[0]) - m.omega_s * at))
        else:
            raise KeyError(key)
        self.hill = key == "hill"

    def time(self, et):
        return self.turned.angle(et) + self.shift

    def date(self, t):
        return self.turned.time(np.asarray(t, float) - self.shift)

    def enter(self, x, et):
        X = synodic.convert_many(x, et, self.own.frame, self.f)
        return self.model.from_pair(X) if self.hill else X

    def leave(self, X, et):
        X = self.model.to_pair(X) if self.hill else X
        return OWN._where(np.asarray(X, float), lambda ok: synodic.convert_many(X[ok], np.asarray(et)[ok], self.f, self.own.frame))

    @property
    def units(self):
        """Kilometres in the unit of length and km/s in that of velocity, in the middle of the trajectory."""
        L = OWN.length_unit(self.own, self.f)
        s = spice.state(self.f.pair[1], 0.5 * (self.own.et[0] + self.own.et[-1]), self.f.pair[0])
        rate = np.linalg.norm(np.cross(s[:3], s[3:])) / (s[:3] @ s[:3])
        k = self.model.mu ** (1 / 3) if self.hill else 1.0
        return L * k, L * k * rate


class _Dates:
    """The ephemeris model: km and seconds in the axes of the file, divided by the units of the model."""

    def __init__(self, own, j2):
        self.own, self.model = own, OWN._nbody(own, j2=j2, slot=7)

    def time(self, et):
        return (np.asarray(et, float) - self.own.et[0]) / self.model.tstar

    def date(self, t):
        return self.own.et[0] + np.asarray(t, float) * self.model.tstar

    def enter(self, x, et):
        return self.model.from_dim(x)

    def leave(self, X, et):
        return self.model.to_dim(X)

    @property
    def units(self):
        return self.model.lstar, self.model.vstar


def model_for(own, key, j2=None):
    """The model `key` on the dates of the trajectory, with the way in (`enter`), out (`leave`) and its time (`time`)."""
    if key == "ephemeris":
        inertial = not (own.source is not None and own.source.synodic)
        return _Dates(own, (OWN.has_j2(own) and inertial) if j2 is None else j2)
    return _Pair(own, key)


# ------------------------------------------------------------------ the old trajectory at any time
class _Path:
    """The states of a file between its points: from the last point flown on with the model that the file follows, and through a
    velocity change from both sides."""

    def __init__(self, own, burns, key):
        self.own, self.burns, self.key = own, sorted(burns, key=lambda b: b.et), key

    def __call__(self, et):
        et = np.atleast_1d(np.asarray(et, float))
        o = self.own
        k = np.clip(np.searchsorted(o.et, et, side="right") - 1, 0, len(o) - 1)
        for b in self.burns:
            k[(et >= o.et[b.first]) & (et < b.et)] = b.first
            k[(et >= b.et) & (et <= o.et[b.last])] = b.last
        out, go = o.x[k].copy(), o.et[k] != et
        if go.any():
            out[go] = OWN._onward(o, self.key, o.x[k[go]], np.stack([o.et[k[go]], et[go]], axis=1))
        return out


# ------------------------------------------------------------------ the solver
def cut(model, X, t, keep=(), growth=GROWTH, most=MOST) -> np.ndarray:
    """Which of the states X (n, 6) at the times t begin an arc. Along an arc the largest singular value of the state-transition
    matrix stays below `growth`; the points `keep` always begin one. With more than `most` arcs the limit is raised."""
    r = propagate_batch(model, X[:-1], t[:-1], t[1:], stm=True, rtol=1e-9, atol=1e-9)
    while True:
        out, P = [0], np.eye(6)
        for k in range(1, len(X) - 1):
            P = r.stm[k - 1] @ P
            if k in keep or not np.isfinite(P).all() or np.linalg.norm(r.stm[k] @ P, 2) > growth:
                out.append(k)
                P = np.eye(6)
        if len(out) <= most + len(keep):
            return np.array([*out, len(X) - 1])
        growth *= 2.0


def _gaps(model, Z, t, free, stm=True):
    """End of each arc minus the start of the next one, with the result of the integration."""
    r = propagate_batch(model, Z[:-1], t[:-1], t[1:], stm=stm)
    if (r.status < 0).any() or not np.isfinite(r.xf).all():
        return None
    G = r.xf - Z[1:]
    G[free, 3:] = 0.0
    return G, r


def _system(model, Z, t, r, free, fixed):
    """D = dF/d(Z, t) as a sparse matrix. The arc k gives  [Phi_k, -I | -Phi_k f(Z_k, t_k), f(end, t_k+1)]  for Z_k, Z_k+1, t_k, t_k+1.
    The rows of the velocities at the joints `free` and the columns of the times `fixed` are left out."""
    from scipy.sparse import csr_matrix
    K = len(r.stm)
    i, j, v = [], [], []
    a, b = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    n = 6 * (K + 1)
    for k in range(K):
        row = 6 * k + np.arange(6)
        i += [6 * k + a.ravel(), row, row, row]
        j += [6 * k + b.ravel(), 6 * (k + 1) + np.arange(6), np.full(6, n + k), np.full(6, n + k + 1)]
        v += [r.stm[k].ravel(), -np.ones(6), -r.stm[k] @ model.f(t[k], Z[k]), model.f(t[k + 1], r.xf[k])]
    D = csr_matrix((np.concatenate(v), (np.concatenate(i), np.concatenate(j))), shape=(6 * K, n + K + 1))
    use = np.ones((K, 6), bool)
    use[free, 3:] = False
    go = np.ones(n + K + 1, bool)
    go[n + np.asarray(fixed, int)] = False
    return D[np.nonzero(use.ravel())[0]][:, np.nonzero(go)[0]], use.ravel(), go


def nearest(model, Z0, t0, free=(), *, tol=1e-11, most=60, progress=None, cancel=lambda: False) -> dict:
    """The states Z (K + 1, 6) and times t (K + 1,) which make a trajectory of the model and are nearest to Z0, t0, in units of
    the model: |Z - Z0|^2 + |t - t0|^2 is least.

    free    joints k (the end of arc k and the start of arc k + 1) at which the velocity may change. Their times stay, and so
            do the first and the last one.
    tol     largest gap at a joint

    First Newton steps of the least size close the gaps. Then steps along the solutions bring the states closer to Z0, each followed
    by Newton steps, until the distance does not fall any more. Returns Z, t, the gaps, their size after each step, the distances
    and whether it converged."""
    from scipy.sparse.linalg import splu
    Z0, t0, free = np.asarray(Z0, float), np.asarray(t0, float), np.asarray(sorted(free), int)
    n, fixed = Z0.size, [0, len(t0) - 1, *(free + 1)]

    def step(Z, t, home, state):
        G, r = state
        D, use, go = _system(model, Z, t, r, free, fixed)
        d = np.r_[(Z0 - Z).ravel(), t0 - t][go] if home else np.zeros(D.shape[1])
        lam = splu((D @ D.T).tocsc()).solve(G.ravel()[use] + D @ d)
        out = np.zeros(len(go))
        out[go] = d - D.T @ lam
        return out[:n].reshape(Z.shape), out[n:]

    def close(Z, t, state, history, most):
        """Newton steps of the least size, shortened while the gaps grow."""
        for _ in range(most):
            if float(np.abs(state[0]).max()) < tol or cancel():
                break
            (dZ, dt), s = step(Z, t, False, state), 1.0
            for _half in range(14):
                new = _gaps(model, Z + s * dZ, t + s * dt, free)
                if new is not None and np.linalg.norm(new[0]) < (1.0 - 0.1 * s) * np.linalg.norm(state[0]):
                    break
                s *= 0.5
            else:
                break
            Z, t, state = Z + s * dZ, t + s * dt, new
            history.append(float(np.abs(state[0]).max()))
            if progress:
                progress(len(history), history[-1])
        return Z, t, state

    away = lambda Z, t: float(np.sqrt(np.sum((Z - Z0) ** 2) + np.sum((t - t0) ** 2)))  # noqa: E731
    Z, t, state = Z0.copy(), t0.copy(), _gaps(model, Z0, t0, free)
    if state is None:
        return dict(Z=Z0, t=t0, gaps=np.full((len(Z0) - 1, 6), np.nan), free=free, arrive=None, history=[np.inf], distance=[0.0], converged=False)
    history = [float(np.abs(state[0]).max())]
    Z, t, state = close(Z, t, state, history, most)
    done = np.abs(state[0]).max() < 100 * tol                          # at high speeds rounding is above tol
    distance, s = [away(Z, t)], 1.0
    for _ in range(most if done else 0):
        if cancel():
            break
        dZ, dt = (s * q for q in step(Z, t, True, state))
        if np.sqrt(np.sum(dZ**2) + np.sum(dt**2)) < 1e-3 * s * max(distance[-1], 1e-12):
            break
        new = _gaps(model, Z + dZ, t + dt, free)
        if new is not None:
            part = []
            Y, u, new = close(Z + dZ, t + dt, new, part, 8)
            far = away(Y, u)
            if np.abs(new[0]).max() < 100 * tol and far < distance[-1]:
                gain, Z, t, state = distance[-1] - far, Y, u, new
                history += part
                distance.append(far)
                s = min(1.0, 2.0 * s)
                if gain < 1e-4 * far:
                    break
                continue
        s *= 0.25
        if s < 1e-3:
            break
    if done:                                                           # a joint may have moved past its neighbour: put them in order
        keep, ends = [], [0, *(free + 1), len(t) - 1]
        for a, b in zip(ends[:-1], ends[1:]):
            inner = np.arange(a + 1, b)
            inner = inner[(t[inner] > t[a]) & (t[inner] < t[b])]
            keep += [a, *inner[np.argsort(t[inner])]]
        keep = np.array([*keep, len(t) - 1])
        if len(keep) < len(t) or (np.diff(keep) < 0).any():
            Z, t, Z0, t0 = Z[keep], t[keep], Z0[keep], t0[keep]
            free = np.nonzero(np.isin(keep, free + 1))[0] - 1
            n, fixed = Z0.size, [0, len(t0) - 1, *(free + 1)]
            Z, t, state = close(Z, t, _gaps(model, Z, t, free), [], 5)
    return dict(Z=Z, t=t, free=free, gaps=state[0], arrive=state[1].xf, history=history, distance=distance, converged=bool(done))


# ------------------------------------------------------------------ the whole way
@dataclass
class Result:
    """A trajectory of another model, at the times of the file."""
    key: str
    name: str
    own: OWN.Own                                    # the old trajectory
    model: Model
    x: np.ndarray                                   # states in the frame of the file [km, km/s]
    km: np.ndarray                                  # distance from the old trajectory
    ms: np.ndarray                                  # difference of the velocities [m/s]
    converged: bool
    starts: np.ndarray                              # moments at which the arcs begin, and the end (TDB seconds past J2000)
    nodes: np.ndarray                               # their states in units of the model
    times: np.ndarray                               # their times in units of the model
    gap_km: float                                   # largest gap that is left at a joint
    gap_ms: float
    before_km: float                                # largest gap before the correction
    before_ms: float
    history: list                                   # largest gap after each step, in units of the model
    distance: list                                  # |Z - Z0| after each step along the solutions
    burns: list = field(default_factory=list)       # own_trajectory.Burn, of the new trajectory
    old_burns: list = field(default_factory=list)   # those of the old one, at the same moments

    def trajectory(self) -> OWN.Own:
        """The new trajectory as one that can be compared, turned into other frames, written, or taken into the next model."""
        return replace(self.own, x=self.x.copy(), name=f"{self.own.name}, {self.name}", notes=[f"The trajectory of the model nearest to {self.own.name}."])


def refine(own, key, *, burns=None, follows=None, growth=GROWTH, j2=None, progress=None, cancel=lambda: False) -> Result:
    """The trajectory of the model `key` (one of NAMES) that is nearest to a trajectory from a file (own_trajectory.Own).

    burns     velocity changes, as `own_trajectory.intervals` finds them (None: look for them). They keep their dates.
    follows   the model of `own_trajectory.models_for` that the file follows, used between its points
    growth    largest growth of a small change along an arc: smaller, more arcs"""
    if burns is None or follows is None:
        iv = OWN.intervals(own)
        burns, follows = iv["burns"] if burns is None else burns, follows or iv["best"]
    path, m = _Path(own, burns, follows), model_for(own, key, j2)
    a, b = float(own.et[0]), float(own.et[-1])
    fires = np.array([q.et for q in burns if a < q.et < b])
    et = np.unique(np.r_[np.linspace(a, b, 501), fires, own.et[:: max(1, len(own) // 500)], b])
    et = et[np.r_[True, np.diff(et) > 1e-9 * (b - a)] | np.isin(et, fires)]
    X = m.enter(path(et), et)
    if not np.isfinite(X).all():
        raise ValueError("the trajectory goes through a body")
    t = np.asarray(m.time(et), float)
    keep = set(np.searchsorted(et, fires).tolist())
    if hasattr(m.model, "ensure"):
        m.model.ensure()
    k = cut(m.model, X, t, keep, growth)
    free = [int(np.searchsorted(k, q)) - 1 for q in keep]
    first = _gaps(m.model, X[k], t[k], np.asarray(sorted(free), int))
    r = nearest(m.model, X[k], t[k], free, progress=progress, cancel=cancel)
    Lk, Vk = m.units
    size = lambda G: (float(np.linalg.norm(G[:, :3], axis=1).max()) * Lk, float(np.linalg.norm(G[:, 3:], axis=1).max()) * Vk * 1e3)  # noqa: E731
    # the states at the times of the file: of two states at one moment the first one is the end of an arc
    Z, u, free, fire = r["Z"], r["t"], r["free"], np.sort(fires)
    Y, tau = np.full((len(own), 6), np.nan), np.asarray(m.time(own.et), float)
    tau[own.et == own.et[-1]] = u[-1]
    arc = np.clip(np.searchsorted(u, tau, side="right") - 1, 0, len(u) - 2)
    first_of_two = np.r_[np.diff(own.et) == 0.0, False]
    for q, moment in zip(free, fire):
        at_burn = own.et == moment
        arc[at_burn] = np.where(first_of_two[at_burn], q, q + 1)
    for i in np.unique(arc):
        n = np.nonzero(arc == i)[0]
        at, back = np.unique(np.clip(tau[n], u[i], u[i + 1]), return_inverse=True)
        s = propagate(m.model, Z[i], u[i], u[i + 1], t_eval=at)
        if len(s.x) == len(at):
            Y[n] = s.x[back]
    x = m.leave(Y, own.et)
    d = x - own.x
    new, olds = [], []
    for q, moment in zip(free, fire):
        moment = np.array([moment])
        before, after = (m.leave(z[None], moment)[0] for z in (r["arrive"][q], Z[q + 1])) if r["arrive"] is not None else (np.full(6, np.nan),) * 2
        old = min(burns, key=lambda b: abs(b.et - moment[0]))
        olds.append(old)
        new.append(OWN.Burn(float(moment[0]), 1e3 * (after - before)[3:], old.first, old.last, 0.0))
    return Result(key, NAMES[key], own, m.model, x, np.linalg.norm(d[:, :3], axis=1), 1e3 * np.linalg.norm(d[:, 3:], axis=1), r["converged"], m.date(u), Z, u,
                  *size(r["gaps"]), *(size(first[0]) if first else (np.inf, np.inf)), r["history"], r["distance"], new, olds)
