"""Moon tours in the planet-moon circular restricted three-body problem.

Companion of ``halo.tours`` (patched conics) for the regime where the
patched model fails: low excess speed, and Tisserand parameter above 3, where
the spacecraft never enters a hyperbola about the moon.

Units inside the functions are the CR3BP's: planet-moon distance 1, total GM
1, moon mean motion 1 (``moon.cr3bp()`` gives lstar [km] and tstar [s]). The
planet has mass 1 - mu and the moon mu.

Contents
- Flybys far from the moon (resonant gravity assists): the first-order energy
  kick of one apsis passage, the same by direct propagation, and the
  Keplerian map that iterates it.
- Ballistic capture and escape at the moon on a periapsis map.
- Moon-to-moon transfers that patch the L1 and L2 manifold tubes of two
  planet-moon systems.
- Insertion from a ballistically captured state, for the endgame.
"""
from __future__ import annotations

import numpy as np

from . import tours
from .tours import Moon, MoonSystem, TWO_PI


# ----------------------------------------------------------- frame helpers


def planet_centred(model, x, t=0.0):
    """Rotating barycentric CR3BP state(s) -> planet-centred inertial state(s)
    (nondimensional). ``t`` is the rotation angle of the frame."""
    x = np.atleast_2d(np.asarray(x, float))
    t = np.broadcast_to(np.asarray(t, float), (x.shape[0],))
    c, s = np.cos(t), np.sin(t)
    rx, ry = x[:, 0] + model.mu, x[:, 1]
    vx, vy = x[:, 3] - ry, x[:, 4] + rx                  # v + z_hat x r
    out = np.column_stack([c * rx - s * ry, s * rx + c * ry, x[:, 2], c * vx - s * vy, s * vx + c * vy, x[:, 5]])
    return out


def from_planet_centred(model, y, t=0.0):
    """Inverse of ``planet_centred`` for one state."""
    y = np.asarray(y, float)
    c, s = np.cos(t), np.sin(t)
    rx, ry = c * y[0] + s * y[1], -s * y[0] + c * y[1]
    vx, vy = c * y[3] + s * y[4], -s * y[3] + c * y[4]
    return np.array([rx - model.mu, ry, y[2], vx + ry, vy - rx, y[5]])


def planet_elements(model, x, t=0.0):
    """Osculating planet-centred (a, e, energy, h) of rotating-frame state(s),
    with the planet's GM = 1 - mu. Planar h is signed (positive prograde)."""
    y = planet_centred(model, x, t)
    gm = 1.0 - model.mu
    r = np.linalg.norm(y[:, :3], axis=1)
    en = 0.5 * np.sum(y[:, 3:] ** 2, axis=1) - gm / r
    hvec = np.cross(y[:, :3], y[:, 3:])
    h = np.linalg.norm(hvec, axis=1) * np.where(hvec[:, 2] < 0.0, -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = -gm / (2.0 * en)
        e = np.sqrt(np.maximum(0.0, 1.0 + 2.0 * en * h * h / gm**2))
    return a, e, en, h


def ecc_from_tisserand(a, T):
    """Eccentricity of the planar prograde orbit with semi-major axis ``a``
    (moon units) and Tisserand parameter ``T``: T = 1/a + 2 sqrt(a (1 - e^2))."""
    e2 = 1.0 - (T - 1.0 / a) ** 2 / (4.0 * a)
    return float(np.sqrt(e2)) if e2 >= 0.0 else float("nan")


# ------------------------------------------------- flybys far from the moon


def kick(moon: Moon, a: float, e: float, omega, n: int = 20001):
    """First-order change of the planet-centred Keplerian energy over one
    revolution, from the apsis far from the moon's orbit to the next one.

    ``a`` (moon units) and ``e`` describe the unperturbed planar orbit;
    ``omega`` is the angle from the moon to the spacecraft's near apsis
    (periapsis for an exterior orbit a > 1, apoapsis for an interior one) at
    the time of that apsis passage, measured in the direction of motion.

    Derivation. In the planet-centred frame the equations of motion are
    r'' = -(1 - mu) r/r^3 + mu [ (r_m - r)/|r_m - r|^3 - r_m ], with the moon
    at r_m = (cos t, sin t); the last term is the frame's acceleration. With
    K = v^2/2 - (1 - mu)/r, dK/dt = v . (perturbation), so to first order in
    mu the change over one revolution is the integral of that product along
    the unperturbed ellipse (Ross and Scheeres, "Multiple gravity assists,
    capture, and escape in the restricted three-body problem", SIAM J. Appl.
    Dyn. Syst. 6(3), 2007, derive the same kick in orbital-element form).

    Returns dK with the shape of ``omega``; the change of semi-major axis is
    da = 2 a^2 dK / (1 - mu)."""
    mu = moon.gm / (moon.gm + moon.planet_gm)
    gm = 1.0 - mu
    E0 = 0.0 if a > 1.0 else np.pi
    E = E0 + np.linspace(-np.pi, np.pi, n)
    nm = np.sqrt(gm / a**3)
    t = ((E - E0) - e * (np.sin(E) - np.sin(E0))) / nm      # time from the near apsis
    b = a * np.sqrt(1.0 - e * e)
    xp, yp = a * (np.cos(E) - e), b * np.sin(E)             # perifocal position
    Edot = nm / (1.0 - e * np.cos(E))
    vxp, vyp = -a * np.sin(E) * Edot, b * np.cos(E) * Edot
    dtdE = 1.0 / Edot
    om = np.atleast_1d(np.asarray(omega, float))
    out = np.empty(om.size)
    # the near apsis points along +x (periapsis) or -x (apoapsis) of the perifocal frame
    apsis_dir = 0.0 if a > 1.0 else np.pi
    for i, w in enumerate(om):
        # moon angle measured from the perifocal x axis: the apsis is at angle w from the moon at t = 0
        th_m = apsis_dir - w + t
        mx, my = np.cos(th_m), np.sin(th_m)
        dx, dy = mx - xp, my - yp
        d3 = (dx * dx + dy * dy) ** 1.5
        f = vxp * (dx / d3 - mx) + vyp * (dy / d3 - my)
        q = f * dtdE
        out[i] = mu * (E[1] - E[0]) * (q.sum() - 0.5 * (q[0] + q[-1]))        # trapezoidal rule
    return out if np.ndim(omega) else float(out[0])


def _start_state(moon: Moon, a, e, omega):
    """Rotating-frame state at the far apsis one half revolution before the
    near apsis, and the time to the near apsis."""
    model = moon.cr3bp()
    gm = 1.0 - model.mu
    half = np.pi * np.sqrt(a**3 / gm)
    exterior = a > 1.0
    r_far = a * (1.0 + e) if exterior else a * (1.0 - e)
    v_far = np.sqrt(gm * (2.0 / r_far - 1.0 / a))
    # inertial frame with the moon on +x at the near apsis passage (t = 0); frame angle at start is -half
    ang_near = omega
    ang_far = ang_near + np.pi
    y = np.array([r_far * np.cos(ang_far), r_far * np.sin(ang_far), 0.0,
                  -v_far * np.sin(ang_far), v_far * np.cos(ang_far), 0.0])
    return model, from_planet_centred(model, y, -half), half


def kick_direct(moon: Moon, a: float, e: float, omega, rtol=1e-13):
    """The same energy change by propagation in the CR3BP (far apsis to far
    apsis of the unperturbed period), for checking ``kick``. Scalar omega or
    array."""
    from .propagate import propagate_batch
    om = np.atleast_1d(np.asarray(omega, float))
    seeds, half = [], 0.0
    for w in om:
        model, x0, half = _start_state(moon, a, e, w)
        seeds.append(x0)
    b = propagate_batch(model, np.array(seeds), 0.0, 2.0 * half, rtol=rtol, atol=rtol)
    k0 = planet_elements(model, np.array(seeds), -half)[2]
    k1 = planet_elements(model, b.xf, half)[2]
    out = k1 - k0
    return out if np.ndim(omega) else float(out[0])


def kick_function(moon: Moon, a: float, e: float | None = None, *, tisserand: float | None = None,
                  n: int = 361) -> dict:
    """The kick over a full turn of ``omega``. Give ``e`` or the Tisserand
    parameter. Returns omega, dK, da [km], the extreme values of da and where
    they occur, and the orbit's near-apsis distance from the moon's orbit in
    Hill radii (the first-order formula needs this to be well above 1)."""
    if e is None:
        e = ecc_from_tisserand(a, tisserand)
    mu = moon.gm / (moon.gm + moon.planet_gm)
    om = np.linspace(-np.pi, np.pi, n)
    dK = kick(moon, a, e, om)
    da = 2.0 * a * a * dK / (1.0 - mu) * moon.sma
    near = a * (1.0 - e) if a > 1.0 else a * (1.0 + e)
    return dict(omega=om, dK=dK, da=da, e=float(e), da_max=float(da.max()), da_min=float(da.min()),
                omega_max=float(om[np.argmax(da)]), omega_min=float(om[np.argmin(da)]),
                apsis_hill=float(abs(near - 1.0) / (mu / 3.0) ** (1.0 / 3.0)))


def keplerian_map(moon: Moon, a0: float, omega0: float, tisserand: float, n: int = 50) -> dict:
    """Iterate the Keplerian map: at each near-apsis passage the semi-major
    axis receives the kick for the current ``omega``, and ``omega`` then
    changes by the moon's motion over one period of the new orbit, the time
    to the next near apsis (Ross and Scheeres 2007, section 4). The
    eccentricity follows from the Tisserand parameter, which the map keeps.

    Returns arrays a (moon units), omega (wrapped to (-pi, pi]), period
    ratio a^1.5 and time [moon periods]. Stops early when the orbit comes
    within 1.5 Hill radii of the moon's orbit or becomes unbound."""
    mu = moon.gm / (moon.gm + moon.planet_gm)
    gm = 1.0 - mu
    hill = (mu / 3.0) ** (1.0 / 3.0)
    A, W, Tm = [a0], [(omega0 + np.pi) % TWO_PI - np.pi], [0.0]
    a, w = a0, omega0
    for _ in range(n):
        e = ecc_from_tisserand(a, tisserand)
        near = a * (1.0 - e) if a > 1.0 else a * (1.0 + e)
        if not np.isfinite(e) or abs(near - 1.0) < 1.5 * hill:
            break
        a_new = 1.0 / (1.0 / a - 2.0 * kick(moon, a, e, w) / gm)
        if not (a_new > 0.0):
            break
        dt = TWO_PI * np.sqrt(a_new**3 / gm)
        w = w - dt
        a = a_new
        A.append(a); W.append((w + np.pi) % TWO_PI - np.pi); Tm.append(Tm[-1] + dt / TWO_PI)
    A = np.array(A)
    return dict(a=A, omega=np.array(W), ratio=A**1.5 / np.sqrt(gm), time=np.array(Tm))


# ------------------------------------------------------- ballistic capture


def jacobi_levels(moon: Moon) -> dict:
    """Jacobi constants of L1 and L2 of the planet-moon system (the app's
    convention, 2 Omega - v^2 without the mu (1 - mu) term) and the Hill
    radius in moon units. The L1 neck is open for C < C_L1 and the L2 neck
    for C < C_L2."""
    model = moon.cr3bp()
    L = model.lagrange_points()
    return dict(C_L1=float(model.jacobi(np.r_[L["L1"], 0.0, 0.0, 0.0])),
                C_L2=float(model.jacobi(np.r_[L["L2"], 0.0, 0.0, 0.0])),
                hill=float((model.mu / 3.0) ** (1.0 / 3.0)), mu=float(model.mu))


def capture_map(moon: Moon, C: float, *, n_r: int = 40, n_theta: int = 72, alt_min: float = 50.0,
                r_max_hill: float = 0.9, revs: int = 3, t_max: float = 40.0, exit_hill: float = 2.0,
                prograde: bool = True) -> dict:
    """Ballistic capture set on the periapsis map of the moon at Jacobi
    constant ``C`` (planar).

    Seeds are periapses about the moon (radius from the surface plus
    ``alt_min`` km to ``r_max_hill`` Hill radii, all angles; speed from C).
    Places where the distance has a maximum instead are left out.
    Each is propagated backward and forward until it leaves the sphere of
    ``exit_hill`` Hill radii, hits the surface, or ``t_max`` passes. A seed
    is a ballistic capture when it came from outside (escapes backward),
    then makes at least ``revs`` further periapses about the moon, and does
    not leave before ``t_max``. It may reach the surface after that.

    Returns seeds (r [km], theta [rad], rotating-frame state), boolean
    arrays captured, from_outside, stays, impact_fwd, the planet-centred
    semi-major axis [km] and eccentricity of each incoming trajectory where
    it left the sphere (NaN otherwise), ``side`` (+1 came through the L2
    side, -1 the L1 side) and the fractions of the seed set."""
    from .propagate import apsis, propagate_batch, range_event
    model = moon.cr3bp()
    mu, L = model.mu, model.lstar
    hill = (mu / 3.0) ** (1.0 / 3.0)
    c = np.array([1.0 - mu, 0.0, 0.0])
    r = np.linspace((moon.radius + alt_min) / L, r_max_hill * hill, n_r)
    th = np.linspace(0.0, TWO_PI, n_theta, endpoint=False)
    R, TH = (g.ravel() for g in np.meshgrid(r, th, indexing="ij"))
    pos = c + np.column_stack([R * np.cos(TH), R * np.sin(TH), np.zeros_like(R)])
    r1 = np.linalg.norm(pos - [-mu, 0.0, 0.0], axis=1)
    v2 = 2.0 * (0.5 * (pos[:, 0] ** 2 + pos[:, 1] ** 2) + (1.0 - mu) / r1 + mu / R) - C
    ok = v2 > 0.0
    s = 1.0 if prograde else -1.0
    vel = s * np.column_stack([-np.sin(TH), np.cos(TH), np.zeros_like(TH)]) * np.sqrt(np.where(ok, v2, 0.0))[:, None]
    seeds = np.hstack([pos, vel])
    # d²(r²/2)/dt² = v² + r . a is positive at a closest point and negative at a farthest one
    acc = np.array([model.f(0.0, y)[3:] for y in seeds])
    ok &= np.einsum("ij,ij->i", vel, vel) + np.einsum("ij,ij->i", pos - c, acc) > 0.0
    seeds, R, TH = seeds[ok], R[ok], TH[ok]
    events = [apsis(center=c, direction=1, name="periapsis"),
              range_event(center=c, radius=moon.radius / L, direction=-1, terminal=1, name="impact"),
              range_event(center=c, radius=exit_hill * hill, direction=1, terminal=1, name="exit")]

    def run(tf):
        b = propagate_batch(model, seeds, 0.0, tf, events=events, max_events=revs + 6)
        m = len(seeds)
        nper = np.zeros(m, int)
        fate = np.zeros(m, int)                       # 0 inside at the end, 1 impact, 2 exit
        for i in range(m):
            nper[i] = sum(b.ev_index[i, j] == 0 and abs(b.ev_t[i, j]) > 1e-9 for j in range(b.nev[i]))
        # the list of events may be full before the end, so the end is read from the last state
        ended = np.abs(b.tf) < abs(tf) * (1.0 - 1e-12)
        far = np.linalg.norm(b.xf[:, :3] - c, axis=1) > exit_hill * hill * (1.0 - 1e-6)
        fate[ended] = np.where(far[ended], 2, 1)
        return b, nper, fate

    bb, _, fate_b = run(-t_max)
    bf, nper_f, fate_f = run(t_max)
    from_outside = fate_b == 2
    stays = (fate_f != 2) & (nper_f >= revs)
    captured = from_outside & stays
    a = np.full(len(seeds), np.nan)
    e = np.full(len(seeds), np.nan)
    side = np.zeros(len(seeds), int)
    if from_outside.any():
        aa, ee, _, _ = planet_elements(model, bb.xf[from_outside], bb.tf[from_outside])
        a[from_outside], e[from_outside] = aa * L, ee
        side[from_outside] = np.where(bb.xf[from_outside, 0] > 1.0 - mu, 1, -1)
    n = max(1, len(seeds))
    return dict(r=R * L, theta=TH, seeds=seeds, captured=captured, from_outside=from_outside, stays=stays,
                impact_fwd=fate_f == 1, a_in=a, e_in=e, side=side, C=float(C),
                fraction_captured=float(captured.sum() / n), fraction_from_outside=float(from_outside.sum() / n))


def capture_insertion_dv(moon: Moon, C: float, altitude: float, e_orbit: float = 0.0, vinf: float | None = None) -> dict:
    """Insertion burn at a periapsis ``altitude`` [km] about the moon for a
    trajectory at Jacobi constant ``C`` (ballistically captured, prograde),
    into an orbit of eccentricity ``e_orbit``.

    The rotating-frame speed follows from C at the periapsis position; the
    moon-centred inertial speed of a prograde periapsis is that plus r (the
    frame's rotation). The value depends slightly on where the periapsis is
    around the moon, so the mean and the range over the angle are returned,
    with the two-body values for comparison: from a parabola, and from a
    hyperbola of excess speed ``vinf`` [km/s] when given. All in km/s."""
    model = moon.cr3bp()
    mu = model.mu
    vstar = model.lstar / model.tstar
    r = (moon.radius + altitude) / model.lstar
    th = np.linspace(0.0, TWO_PI, 181)
    x, y = 1.0 - mu + r * np.cos(th), r * np.sin(th)
    r1 = np.hypot(x + mu, y)
    v_rot = np.sqrt(2.0 * (0.5 * (x * x + y * y) + (1.0 - mu) / r1 + mu / r) - C)
    v_in = (v_rot + r) * vstar
    rk = moon.radius + altitude
    v_orb = np.sqrt(moon.gm * (1.0 + e_orbit) / rk)
    dv = v_in - v_orb
    out = dict(dv=float(dv.mean()), dv_min=float(dv.min()), dv_max=float(dv.max()),
               dv_parabola=float(np.sqrt(2.0 * moon.gm / rk) - v_orb))
    if vinf is not None:
        out["dv_hyperbola"] = float(np.sqrt(vinf**2 + 2.0 * moon.gm / rk) - v_orb)
    return out


# ---------------------------------------------- manifold tubes between moons


def lyapunov_at(moon: Moon, L: str, C: float | None = None, n: int = 40):
    """Planar Lyapunov orbit of the planet-moon system about ``L``: the family
    member nearest the Jacobi constant ``C`` (default: a small orbit)."""
    from . import cr3bp
    model = moon.cr3bp()
    if C is None:
        return cr3bp.lyapunov_seed(model, L, cr3bp._cap(model, 2000.0, 0.0326))
    fam = cr3bp.lyapunov_family(model, L, n=n)
    return fam[int(np.argmin(np.abs(fam.jacobi - C)))]


def tube_orbits(moon: Moon, L: str, *, C: float | None = None, stable: bool, n: int = 120, apses: int = 4,
                t_max: float = 60.0, eps_km: float | None = None) -> dict:
    """Planet-centred orbits carried by a manifold tube of the Lyapunov orbit
    about ``L`` of the planet-moon system: the branch that leaves the moon's
    neighbourhood (toward the planet for L1, away from it for L2).

    The unstable manifold is followed forward and the stable one backward;
    the osculating planet-centred elements are sampled at the first
    ``apses`` far apses (periapses for the L1 tube, apoapses for the L2
    tube), away from the moon. Returns a [km], e, rp [km], ra [km] (arrays
    over trajectories and apses, NaN where missing), the orbit's Jacobi
    constant and period, and the Tisserand parameter of the samples."""
    from . import cr3bp
    from .propagate import apsis
    po = lyapunov_at(moon, L, C)
    model = po.model
    mu = model.mu
    interior = L == "L1"
    ev = [apsis(center=(-mu, 0.0, 0.0), direction=1 if interior else -1, name="far apsis")]
    eps = eps_km if eps_km is not None else min(50.0, 1e-5 * model.lstar)
    best = None
    for branch in (1, -1):
        W = cr3bp.manifold(po, stable=stable, branch=branch, n=n, eps_km=eps, t_max=t_max, events=ev,
                           max_events=apses + 2)
        A, E = np.full((n, apses), np.nan), np.full((n, apses), np.nan)
        T_ap = np.full((n, apses), np.nan)
        X_ap = np.full((n, apses, 6), np.nan)
        for k in range(1, apses + 1):
            t, x = W.result.crossings(0, k)
            okk = np.isfinite(t)
            if okk.any():
                a, e, _, _ = planet_elements(model, x[okk], t[okk])
                # keep samples taken away from the moon, where the elements are meaningful:
                # more than 3 Hill radii from it and with Tisserand parameter close to the Jacobi constant
                d = np.linalg.norm(x[okk, :3] - [1.0 - mu, 0.0, 0.0], axis=1)
                with np.errstate(invalid="ignore"):
                    tis = 1.0 / a + 2.0 * np.sqrt(a * (1.0 - e * e))
                    far = (d > 3.0 * (mu / 3.0) ** (1.0 / 3.0)) & (np.abs(tis - po.jacobi) < 0.01) & (e < 1.0)
                A[okk, k - 1] = np.where(far, a, np.nan)
                E[okk, k - 1] = np.where(far, e, np.nan)
                T_ap[okk, k - 1] = np.where(far, t[okk], np.nan)
                idx_ok = np.nonzero(okk)[0]
                X_ap[idx_ok[far], k - 1] = x[okk][far]
        with np.errstate(invalid="ignore"):
            good = (A < 1.0) if interior else (A > 1.0)
        score = np.nansum(good)
        if best is None or score > best[0]:
            best = (score, np.where(good, A, np.nan), np.where(good, E, np.nan), branch,
                    W.seeds.copy(), np.where(good, T_ap, np.nan), X_ap)
    _, A, E, branch, seeds, T_ap, X_ap = best
    with np.errstate(invalid="ignore"):
        T = 1.0 / A + 2.0 * np.sqrt(A * (1.0 - E * E))
    Lk = model.lstar
    return dict(a=A * Lk, e=E, rp=A * (1.0 - E) * Lk, ra=A * (1.0 + E) * Lk, tisserand=T, jacobi=po.jacobi,
                period=po.period * model.tstar, branch=branch, L=L, stable=stable, moon=moon.name,
                seeds=seeds, t_apsis=T_ap, x_apsis=X_ap)


def tube_paths(moon: Moon, L: str, *, C: float | None = None, stable: bool, branch: int | None = None,
               n: int = 36, samples: int = 260, apses: int = 2, t_max: float = 60.0,
               eps_km: float | None = None) -> dict:
    """Trajectories of a manifold tube, for drawing: the same tube as
    ``tube_orbits`` (same Lyapunov orbit, offset and branch), followed from
    the orbit to the median time of its ``apses``-th far apsis.

    Returns dict with ``inertial`` (n, samples, 2): planet-centred inertial
    positions [km], the moon on the +x axis at the time the trajectory is at
    the Lyapunov orbit; ``rotating`` (n, samples, 2): positions in the frame
    turning with the moon, planet at the origin and moon at (sma, 0) [km];
    ``orbit`` (m, 2): the Lyapunov orbit in the rotating frame [km]; ``t``
    [s] (negative along a stable tube); branch, jacobi, L, stable, moon."""
    from . import cr3bp
    from .propagate import apsis, propagate_batch
    po = lyapunov_at(moon, L, C)
    model = po.model
    mu = model.mu
    if branch is None:
        branch = tube_orbits(moon, L, C=C, stable=stable, n=max(n, 40), t_max=t_max, eps_km=eps_km)["branch"]
    eps = eps_km if eps_km is not None else min(50.0, 1e-5 * model.lstar)
    ev = [apsis(center=(-mu, 0.0, 0.0), direction=1 if L == "L1" else -1, name="far apsis")]
    W = cr3bp.manifold(po, stable=stable, branch=branch, n=n, eps_km=eps, t_max=t_max, events=ev,
                       max_events=apses + 2)
    tk, _ = W.result.crossings(0, apses)
    T = float(np.nanmedian(np.abs(tk))) if np.isfinite(tk).any() else t_max
    ts = np.linspace(0.0, -T if stable else T, samples)
    X = np.empty((n, samples, 6))
    X[:, 0] = W.seeds
    alive = np.ones(n, bool)
    for k in range(1, samples):                       # march all trajectories from one sample time to the next
        res = propagate_batch(model, X[:, k - 1], ts[k - 1], ts[k])
        X[:, k] = res.xf
        alive &= (res.status == 0) & np.all(np.isfinite(res.xf), axis=1)
        X[~alive, k] = np.nan
    rot = np.stack([X[:, :, 0] + mu, X[:, :, 1]], axis=2) * model.lstar
    c, sn = np.cos(ts)[None, :], np.sin(ts)[None, :]
    ine = np.stack([c * rot[:, :, 0] - sn * rot[:, :, 1], sn * rot[:, :, 0] + c * rot[:, :, 1]], axis=2)
    tau = np.linspace(0.0, po.period, 200)
    orb = propagate_batch(model, np.tile(po.x0, (200, 1)), 0.0, tau).xf
    orb[0] = po.x0
    return dict(inertial=ine, rotating=rot, orbit=np.c_[orb[:, 0] + mu, orb[:, 1]] * model.lstar,
                t=ts * model.tstar, branch=branch, jacobi=po.jacobi, L=L, stable=stable, moon=moon.name)


def _speeds(gm, a, e, r):
    """Transverse and radial speed magnitudes at radius r on the ellipse (a, e)."""
    h = np.sqrt(gm * a * (1.0 - e * e))
    vt = h / r
    vr2 = gm * (2.0 / r - 1.0 / a) - vt * vt
    return vt, np.sqrt(np.maximum(0.0, vr2))


def _rot2(xy: np.ndarray, phi: float) -> np.ndarray:
    c, s = float(np.cos(phi)), float(np.sin(phi))
    return np.column_stack([c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]])


def _propagate_inertial_arc(moon: Moon, seed: np.ndarray, t_end: float, samples: int = 320) -> np.ndarray:
    """Propagate a single CR3BP manifold seed from 0 to ``t_end`` (negative if stable)
    and return planet-centred inertial (x, y) [km] in forward flight order."""
    from .propagate import propagate
    model = moon.cr3bp()
    mu = model.mu
    ts = np.linspace(0.0, float(t_end), samples)
    sol = propagate(model, seed, 0.0, float(t_end), t_eval=ts, rtol=1e-11, atol=1e-11)
    rot = np.column_stack([sol.x[:, 0] + mu, sol.x[:, 1]]) * model.lstar
    c, s = np.cos(sol.t), np.sin(sol.t)
    ine = np.column_stack([c * rot[:, 0] - s * rot[:, 1], s * rot[:, 0] + c * rot[:, 1]])
    return ine[::-1].copy() if t_end < 0.0 else ine


def _kepler_arc_to_radius(r_vec: np.ndarray, a_km: float, e: float, r_target: float,
                          *, from_peri: bool, forward: bool, n: int = 120) -> tuple[np.ndarray, float]:
    """Kepler ellipse arc starting (forward=True) or ending (forward=False) at apsis
    ``r_vec`` and reaching ``r_target`` along a prograde planet-centred ellipse."""
    p = a_km * (1.0 - e * e)
    cos_nu = float(np.clip((p / max(r_target, 1e-6) - 1.0) / max(e, 1e-12), -1.0, 1.0))
    nu_abs = float(np.arccos(cos_nu))
    th_ap = float(np.arctan2(r_vec[1], r_vec[0]))
    if from_peri:
        omega = th_ap
        if forward:
            nus = np.linspace(0.0, nu_abs, n)
        else:
            nus = np.linspace(-nu_abs, 0.0, n)
    else:
        omega = th_ap - np.pi
        if forward:
            nus = np.linspace(np.pi, 2.0 * np.pi - nu_abs, n)
        else:
            nus = np.linspace(nu_abs, np.pi, n)
    rr = p / (1.0 + e * np.cos(nus))
    th = omega + nus
    xy = np.column_stack([rr * np.cos(th), rr * np.sin(th)])
    th_end = float(th[-1] if forward else th[0])
    return xy, th_end


def _build_patched_geometry(m1: Moon, m2: Moon, t1: dict, t2: dict, idx1: tuple[int, int],
                            idx2: tuple[int, int], *, inward: bool, one_impulse: bool,
                            r_patch: float, ell1: dict, ell2: dict,
                            dv1_kms: float, dv2_kms: float) -> dict:
    """Build continuous planet-centred inertial geometry for the optimal patched-Δv transfer."""
    i1, k1 = idx1
    i2, k2 = idx2
    arc_from = _propagate_inertial_arc(m1, t1["seeds"][i1], float(t1["t_apsis"][i1, k1]), samples=360)
    arc_to_raw = _propagate_inertial_arc(m2, t2["seeds"][i2], float(t2["t_apsis"][i2, k2]), samples=360)
    p1_end = arc_from[-1]
    p2_start = arc_to_raw[0]

    if one_impulse and np.isfinite(r_patch):
        # Extend each arc from its far apsis along its osculating ellipse to the intersection radius r_patch
        ext1, th1 = _kepler_arc_to_radius(p1_end, ell1["a"], ell1["e"], r_patch,
                                          from_peri=inward, forward=True, n=100)
        ext2, th2 = _kepler_arc_to_radius(p2_start, ell2["a"], ell2["e"], r_patch,
                                          from_peri=not inward, forward=False, n=100)
        delta_phi = float(th1 - th2)
        from_xy = np.vstack([arc_from, ext1[1:]])
        to_xy = _rot2(np.vstack([ext2[:-1], arc_to_raw]), delta_phi)
        bridge_xy = np.empty((0, 2), float)
        burn1_xy = from_xy[-1].copy()
        burn2_xy = None
    else:
        # Two tangential impulses at facing far apsides connected by a 180-deg Hohmann bridge ellipse
        r1 = float(np.hypot(p1_end[0], p1_end[1]))
        r2 = float(np.hypot(p2_start[0], p2_start[1]))
        th1 = float(np.arctan2(p1_end[1], p1_end[0]))
        th2 = float(np.arctan2(p2_start[1], p2_start[0]))
        at = 0.5 * (r1 + r2)
        et = abs(r1 - r2) / max(r1 + r2, 1e-6)
        pt = at * (1.0 - et * et)
        if r1 >= r2:
            # Start at apoapsis of bridge (nu = pi -> 2*pi), end at periapsis at th1 + pi
            nus = np.linspace(np.pi, 2.0 * np.pi, 160)
            omega_b = th1 - np.pi
        else:
            # Start at periapsis of bridge (nu = 0 -> pi), end at apoapsis at th1 + pi
            nus = np.linspace(0.0, np.pi, 160)
            omega_b = th1
        rb = pt / (1.0 + et * np.cos(nus))
        thb = omega_b + nus
        bridge_xy = np.column_stack([rb * np.cos(thb), rb * np.sin(thb)])
        delta_phi = float((th1 + np.pi) - th2)
        from_xy = arc_from
        to_xy = _rot2(arc_to_raw, delta_phi)
        burn1_xy = from_xy[-1].copy()
        burn2_xy = to_xy[0].copy()

    return dict(
        from_xy=from_xy,
        bridge_xy=bridge_xy,
        to_xy=to_xy,
        burn1_xy=burn1_xy,
        burn2_xy=burn2_xy,
        delta_phi=delta_phi,
        moon1_xy=np.array([m1.sma, 0.0]),
        moon2_xy=np.array([m2.sma * np.cos(delta_phi), m2.sma * np.sin(delta_phi)]),
        dv1_kms=float(dv1_kms),
        dv2_kms=float(dv2_kms),
    )


def tube_transfer(system: MoonSystem, moon_from: str, moon_to: str, *, C_from: float | None = None,
                  C_to: float | None = None, n: int = 120, apses: int = 4, t_max: float = 60.0) -> dict:
    """Moon-to-moon transfer that patches two three-body tubes (Koon, Lo,
    Marsden and Ross, "Constructing a low energy transfer between Jovian
    moons", Contemp. Math. 292, 2002): leave the first moon on the unstable
    manifold of a Lyapunov orbit and arrive at the second on the stable
    manifold of one of its Lyapunov orbits, with manoeuvres between the two
    planet-centred ellipses.

    Going inward the tubes are L1 of the outer moon and L2 of the inner one;
    going outward, L2 of the inner and L1 of the outer. For every pair of
    sampled ellipses the cheapest link is taken: two tangential burns at the
    facing apsides, or one impulse where the ellipses can be made to cross
    (their relative orientation is free, since it is set by the phase of the
    two moons) and that is cheaper. The phasing of the moons is not solved
    here, and the model is planar and circular.

    Returns dv [km/s], the kind of link, the two ellipses, the transfer
    time between the burns for the two-impulse link, the complete aligned
    inertial patched trajectory geometry (``patched``), and for reference the
    excess speeds of the Hohmann transfer between the two moons' orbits."""
    m1, m2 = system[moon_from], system[moon_to]
    inward = m2.sma < m1.sma
    t1 = tube_orbits(m1, "L1" if inward else "L2", C=C_from, stable=False, n=n, apses=apses, t_max=t_max)
    t2 = tube_orbits(m2, "L2" if inward else "L1", C=C_to, stable=True, n=n, apses=apses, t_max=t_max)
    gm = system.gm

    def flat(t):
        ok = np.isfinite(t["a"]) & (t["e"] < 1.0)
        rc = np.argwhere(ok)
        return t["a"][ok], t["e"][ok], rc

    a1, e1, rc1 = flat(t1)
    a2, e2, rc2 = flat(t2)
    if not len(a1) or not len(a2):
        raise ValueError("a manifold tube gave no planet-centred orbits; raise t_max")
    A1, A2 = np.meshgrid(a1, a2, indexing="ij")
    E1, E2 = np.meshgrid(e1, e2, indexing="ij")
    hi = A1 if inward else A2                                   # the outer ellipse of each pair
    lo = A2 if inward else A1
    ehi = E1 if inward else E2
    elo = E2 if inward else E1
    rp_hi, ra_lo = hi * (1.0 - ehi), lo * (1.0 + elo)
    # two tangential burns: periapsis of the outer ellipse to apoapsis of the inner one
    at = 0.5 * (rp_hi + ra_lo)
    dv_out = np.abs(np.sqrt(gm * (2.0 / rp_hi - 1.0 / hi)) - np.sqrt(gm * (2.0 / rp_hi - 1.0 / at)))
    dv_in = np.abs(np.sqrt(gm * (2.0 / ra_lo - 1.0 / at)) - np.sqrt(gm * (2.0 / ra_lo - 1.0 / lo)))
    dv2 = dv_out + dv_in
    # one impulse where the radial ranges overlap
    dv1 = np.full(dv2.shape, np.inf)
    r1 = np.full(dv2.shape, np.nan)
    ii, jj = np.nonzero(rp_hi <= ra_lo)
    for i, j in zip(ii, jj):
        rr = np.linspace(rp_hi[i, j], ra_lo[i, j], 60)
        vta, vra = _speeds(gm, hi[i, j], ehi[i, j], rr)
        vtb, vrb = _speeds(gm, lo[i, j], elo[i, j], rr)
        d = np.hypot(vta - vtb, vra - vrb)
        k = int(np.argmin(d))
        dv1[i, j], r1[i, j] = d[k], rr[k]
    use1 = dv1 < dv2
    dv = np.where(use1, dv1, dv2)
    i, j = np.unravel_index(int(np.argmin(dv)), dv.shape)
    ho = tours.hohmann_vinf(system, moon_from, moon_to)
    ell = lambda a, e: dict(a=float(a), e=float(e), rp=float(a * (1 - e)), ra=float(a * (1 + e)),
                            period=float(TWO_PI * np.sqrt(a**3 / gm)))
    ell_from = ell(A1[i, j], E1[i, j])
    ell_to = ell(A2[i, j], E2[i, j])
    one_imp = bool(use1[i, j])
    dv_first = float(dv1[i, j]) if one_imp else float(dv_out[i, j] if inward else dv_in[i, j])
    dv_second = 0.0 if one_imp else float(dv_in[i, j] if inward else dv_out[i, j])
    patched = _build_patched_geometry(
        m1, m2, t1, t2, (int(rc1[i, 0]), int(rc1[i, 1])), (int(rc2[j, 0]), int(rc2[j, 1])),
        inward=inward, one_impulse=one_imp, r_patch=float(r1[i, j]) if one_imp else float("nan"),
        ell1=ell_from, ell2=ell_to, dv1_kms=dv_first, dv2_kms=dv_second,
    )
    return dict(dv=float(dv[i, j]), link="one impulse" if one_imp else "two impulses",
                r_patch=float(r1[i, j]) if one_imp else float("nan"),
                dv_first=dv_first,
                dv_second=dv_second,
                tof_bridge=float(np.pi * np.sqrt(at[i, j] ** 3 / gm)) if not one_imp else 0.0,
                orbit_from=ell_from, orbit_to=ell_to,
                jacobi_from=t1["jacobi"], jacobi_to=t2["jacobi"],
                hohmann_vinf_sum=float(ho["vinf1"] + ho["vinf2"]), hohmann_tof=ho["tof"],
                tube_from=t1, tube_to=t2, patched=patched)


# ------------------------------------------------------- low-energy endgame


def jacobi_change_dv(moon: Moon, a: float, e: float, dC: float) -> dict:
    """Tangential burn at the far apsis of the planet-centred orbit (a [km],
    e) that changes the Jacobi constant by ``dC``.

    A burn dv along the rotating-frame velocity w changes C = 2 Omega - w^2 by
    -2 w dv - dv^2, so it is cheapest where the rotating-frame speed is largest:
    at the apsis far from the moon's orbit, where v_rot = |v - r| (inertial
    speed minus the frame's rotation speed, in CR3BP units). This is v_inf
    leveraging written in three-body terms. Returns dv [km/s, signed along
    the inertial velocity], v_rot [km/s] and the apsis radius [km].
    ValueError if C cannot rise so far there (dC > w^2)."""
    model = moon.cr3bp()
    vstar = model.lstar / model.tstar
    an = a / model.lstar
    gm = 1.0 - model.mu
    r = an * (1.0 + e) if an > 1.0 else an * (1.0 - e)
    v = np.sqrt(gm * (2.0 / r - 1.0 / an))
    w = v - r                                   # rotating-frame transverse velocity (signed)
    if dC > w * w:
        raise ValueError(f"a burn at this apsis raises the Jacobi constant by {w * w:.4g} at most")
    dv = np.copysign(np.sqrt(w * w - dC), w) - w                   # (w + dv)^2 = w^2 - dC
    return dict(dv=float(dv * vstar), v_rot=float(abs(w) * vstar), r=float(r * model.lstar))


def low_energy_endgame(moon: Moon, vinf_start: float, steps, *, altitude: float = 200.0, e_orbit: float = 0.0,
                       capture_level: float = 0.97, **kw) -> dict:
    """Endgame that ends in a ballistic capture instead of a hyperbolic
    arrival: the leveraging chain of ``tours.endgame`` (``steps`` of
    (n, m, vinf_after)), then one more far-apsis burn that raises the Jacobi
    constant from the last leg's Tisserand value to the capture band just
    below the L2 energy (3 + ``capture_level`` (C_L1 - 3), where
    ``capture_map`` finds the most captures), then insertion from the
    captured state.

    Returns the classical chain (``classical``), dv_leveraging, dv_to_capture,
    dv_insertion, dv_total, and for comparison dv_classical (the same chain
    with a hyperbolic insertion) and dv_direct (insertion from
    ``vinf_start``). The last transfer and the capture itself are not
    targeted here: this is an energy budget, to be confirmed by propagation
    from a point of the capture set."""
    cl = tours.endgame(moon, vinf_start, steps, altitude=altitude, e_orbit=e_orbit, **kw)
    last = cl["legs"][-1]
    lv = jacobi_levels(moon)
    C_target = 3.0 + capture_level * (lv["C_L1"] - 3.0)
    T_last = 3.0 - (last["vinf_out"] / moon.speed) ** 2
    o = last["orbit2"]
    burn = jacobi_change_dv(moon, o["a"], o["e"], C_target - T_last)
    ins = capture_insertion_dv(moon, C_target, altitude, e_orbit)
    total = cl["dv_leveraging"] + abs(burn["dv"]) + ins["dv"]
    return dict(classical=cl, dv_leveraging=cl["dv_leveraging"], dv_to_capture=abs(burn["dv"]),
                dv_insertion=ins["dv"], dv_total=float(total), dv_classical=cl["dv_total"],
                dv_direct=cl["dv_direct"], C_target=float(C_target), tisserand_last=float(T_last),
                total_time=cl["total_time"])
