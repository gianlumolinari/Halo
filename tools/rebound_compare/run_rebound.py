"""The cases of make_cases.py computed by REBOUND. Runs in an environment with rebound and numpy; Halo is not needed."""
import hashlib
import json
from pathlib import Path

import numpy as np
import rebound

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
AU, DAY = 149597870.7, 86400.0


def simulation(kind, **options):
    s = rebound.Simulation()
    s.G = 1.0
    s.integrator = kind
    for k, v in options.items():
        setattr(s.integrator, k, v)
    return s


def three_bodies(s, c):
    """The two heavy bodies on circles about their centre of mass, and a body without mass. x0 is relative to body 1 in axes that
    turn at the rate 1; at the start these agree with the axes in space."""
    m1, m2, x = c["gm1"], c["gm2"], np.array(c["x0"])
    s.add(m=m1, x=-m2, vy=-m2)
    s.add(m=0.0, x=x[0] - m2, y=x[1], z=x[2], vx=x[3] - x[1], vy=x[4] + x[0] - m2, vz=x[5])
    s.add(m=m2, x=m1, vy=m1)                                       # after the light body: WHFast moves each body about those before it


def turning(s):
    """The light body relative to body 1, in the turning axes."""
    a, b = s.particles[0], s.particles[1]
    r, v = np.subtract(b.xyz, a.xyz), np.subtract(b.vxyz, a.vxyz)
    c, q = np.cos(s.t), np.sin(s.t)
    R = np.array([[c, q, 0], [-q, c, 0], [0, 0, 1]])
    r, v = R @ r, R @ v
    return [*r, v[0] + r[1], v[1] - r[0], v[2]]


def fixed(s, h, steps, revolutions, read):
    """A fixed number of equal steps, not a time to be reached, so that no step is cut."""
    s.dt, out = h, []
    for _ in range(revolutions):
        s.steps(steps)
        out.append(read(s))
    return out


def run(c):
    if c["kind"] == "leapfrog":
        s = simulation("leapfrog", order=c["order"])
        s.add(m=c["gm1"])
        x = c["x0"]
        s.add(m=0.0, x=x[0], y=x[1], z=x[2], vx=x[3], vy=x[4], vz=x[5])
        return fixed(s, c["period"] / c["steps"], c["steps"], c["revolutions"], lambda s: [*s.particles[1].xyz, *s.particles[1].vxyz])
    if c["kind"] == "whfast":
        s = simulation("whfast")
        three_bodies(s, c)
        return fixed(s, c["period"] / c["steps"], c["steps"], c["revolutions"], turning)
    if c["kind"] == "ias15":
        s = simulation("ias15")
        three_bodies(s, c)
        out = []
        for k in range(1, c["revolutions"] + 1):
            s.integrate(k * c["period"])
            out.append(turning(s))
        return out
    s = simulation("ias15")                                                     # astronomical units and days
    gm, v = DAY**2 / AU**3, DAY / AU
    s.add(m=c["gm_sun"] * gm)
    for b in c["planets"].values():
        x = b["x"]
        s.add(m=b["gm"] * gm, x=x[0] / AU, y=x[1] / AU, z=x[2] / AU, vx=x[3] * v, vy=x[4] * v, vz=x[5] * v)
    x = c["x0"]
    s.add(m=0.0, x=x[0] / AU, y=x[1] / AU, z=x[2] / AU, vx=x[3] * v, vy=x[4] * v, vz=x[5] * v)
    s.move_to_com()
    out = []
    for y in c["years"]:
        s.integrate(y * 365.25)
        a, b = s.particles[0], s.particles[len(c["planets"]) + 1]
        out.append([*(np.subtract(b.xyz, a.xyz) * AU), *(np.subtract(b.vxyz, a.vxyz) / v)])
    return out


if __name__ == "__main__":
    text = (DATA / "rebound_cases.json").read_bytes()
    out = {c["name"]: [[float(q) for q in row] for row in run(c)] for c in json.loads(text)}
    (DATA / "rebound_reference.json").write_text(json.dumps(dict(version=rebound.__version__, cases_sha256=hashlib.sha256(text).hexdigest(), cases=out), indent=1), encoding="utf-8")
