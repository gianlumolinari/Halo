"""Scripts that carry a periodic orbit of the CR3BP into the ephemeris: Python with SpiceyPy, MATLAB with Mice."""

EPHEMERIS_PY = '''# <<title>>
# Transition of an orbit from the circular restricted three-body problem (CR3BP) to an ephemeris model.
# The orbit is divided into arcs, each arc is transformed to its epoch with the instantaneous positions of the primaries, and
# multiple shooting corrects the arcs until they are continuous in position, velocity and time.
# Needs: pip install numpy scipy matplotlib spiceypy, and the ephemeris files below.
import numpy as np
import spiceypy as spice
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

# 1. The orbit of the CR3BP: one state on it and its period ("Animation" gives the script that finds them)
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L = <<lstar>>        # unit of length [km]
T_s = <<tstar>>      # unit of time of the CR3BP [s], for the epochs: 1/mean motion of the primaries
state = np.array(<<x0>>)
period = <<period>>
revs = <<revs>>                  # number of periods
per_rev = <<per_rev>>              # arcs per period

# 2. The ephemeris model<<kernel_note>>
for file in <<kernels>>:
    spice.furnsh(file)
et0 = <<et0>>        # initial epoch, <<date>> [seconds after J2000, TDB]
centre, first, second = "<<centre>>", "<<first>>", "<<second>>"        # NAIF codes of the origin, <<p1>> and <<p2>>
GM = <<gm>>          # [km^3/s^2] of the origin, <<centre_name>><<centre_alone>>
others = <<others>>  # code: GM of <<others_names>>
mu_real = <<mu_real>>        # mass ratio with these GM
TU = np.sqrt(L**3 / GM)      # unit of time of the correction [s]
<<j2>>

def body(code, et, of=None):
    """Position of a body at one or many times [km]; the axes are those of J2000."""
    return spice.spkpos(code, et, "J2000", "NONE", of or centre)[0]


# 3. From the rotating-pulsating frame of the primaries to the inertial frame
def turning_axes(et):
    s = spice.spkezr(second, et, "J2000", "NONE", first)[0]
    x, h = s[:3] / np.linalg.norm(s[:3]), np.cross(s[:3], s[3:])
    z = h / np.linalg.norm(h)
    return np.column_stack([x, np.cross(z, x), z]), s, np.linalg.norm(h)


def place(q, et):
    """The state q of the CR3BP at the epoch et, transformed with the instantaneous distance and orientation of the primaries."""
    C, s, h = turning_axes(et)
    distance = np.linalg.norm(s[:3])
    rate, turn = s[:3] @ s[3:] / distance, h / distance**2          # rate of the distance, angular rate
    dt = np.clip(1e-4 / turn, 1, 3600)
    dC = (turning_axes(et + dt)[0] - turning_axes(et - dt)[0]) / (2 * dt)
    r = mu_real * s[:3] + distance * C @ q[:3]
    v = mu_real * s[3:] + rate * C @ q[:3] + distance * dC @ q[:3] + distance * turn * C @ q[3:]
    origin = spice.spkezr(first, et, "J2000", "NONE", centre)[0]
    return (np.concatenate([r, v]) + origin) / np.r_[[L] * 3, [L / TU] * 3]


# 4. Gravitational acceleration of all bodies, vectorised over the arcs
def gravity(t, r):
    """Accelerations at the positions r (3, N) and times t (N), and how they change with the position (3, 3, N)."""
    I = np.eye(3)[:, :, None]
    d = np.sqrt((r * r).sum(0))
    a, G = -r / d**3, 3 * r[:, None] * r[None] / d**5 - I / d**3
    et = et0 + t * TU
    rest = t * TU - (et - et0)                                      # epochs are rounded to 1e-7 s; the positions are extrapolated over the remainder,
    for code, gm in others.items():                                 # otherwise they are discontinuous and the step size becomes very small
        y = np.array(spice.spkezr(code, et, "J2000", "NONE", centre)[0]).T
        s = (y[:3] + y[3:] * rest) / L
        q, m = r - s, strength.get(code, 1.0) * gm / GM
        d = np.sqrt((q * q).sum(0))
        a = a - m * (q / d**3 + s / np.sqrt((s * s).sum(0))**3)     # second term: acceleration of the origin
        G = G + m * (3 * q[:, None] * q[None] / d**5 - I / d**3)<<j2_body>>
<<j2_centre>>    return a, G


count, limit = 0, np.inf       # evaluations of the vector field in one integration, and their limit


def fly(X, t, T, points=2):
    """All the arcs, each from t[i] for a time T[i]; the time runs from 0 to 1 on every one."""
    global count
    n, count = len(T), 0

    def rate(s, y):
        global count
        count += 1
        if count > limit:
            raise OverflowError("an arc comes too close to a body")
        y = y.reshape(6, 7, n)                                      # first column the state, the others Phi
        a, G = gravity(t + s * T, y[:3, 0])
        dy = np.empty_like(y)
        dy[:3], dy[3:, 0] = y[3:], a
        dy[3:, 1:] = np.einsum("ijn,jkn->ikn", G, y[:3, 1:])
        return (dy * T).ravel()
    y0 = np.zeros((6, 7, n))
    y0[:, 0], y0[:, 1:] = X.T, np.eye(6)[:, :, None]
    sol = solve_ivp(rate, (0, 1), y0.ravel(), method="DOP853", rtol=1e-12, atol=1e-12, t_eval=np.linspace(0, 1, points))
    return sol.y.reshape(6, 7, n, -1)


# 5. Initial approximation: the consecutive arcs of the periodic orbit
def cr3bp(_, y):
    r, v = y[:3], y[3:]
    d1, d2 = r + [mu, 0, 0], r - [1 - mu, 0, 0]
    return np.concatenate([v, [r[0] + 2 * v[1], r[1] - 2 * v[0], 0]
                           - (1 - mu) * d1 / np.linalg.norm(d1)**3 - mu * d2 / np.linalg.norm(d2)**3])


orbit = solve_ivp(cr3bp, (0, period), state, method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True).sol
N = revs * per_rev
tau = np.arange(N) * period / per_rev
X = np.array([place(orbit(q % period), et0 + q * T_s) for q in tau])
t = tau * T_s / TU                                                  # initial time of each arc
T = np.full(N, period / per_rev * T_s / TU)                         # its duration


# 6. Newton's method. Unknowns: all states, durations and epochs (the first epoch is fixed).
#    Constraints: continuity in position, velocity and time between consecutive arcs.
def gaps(X, t, T):
    try:
        end = fly(X, t, T)[..., -1]
    except OverflowError:
        return None, None, np.inf                                   # such a step is rejected
    F = np.column_stack([end[:, 0, :-1].T - X[1:], t[:-1] + T[:-1] - t[1:]])
    return end, F, np.sqrt((F * F).sum())


def matrix(X, t, T, end):
    """Jacobian matrix of the constraints (sparse: each arc is coupled only with the next one)."""
    n = N - 1
    f1 = np.vstack([end[3:, 0], gravity(t + T, end[:3, 0])[0]])     # vector field at the final and at the initial state
    f0 = np.vstack([X.T[3:], gravity(t, X.T[:3])[0]])
    k = np.arange(n)
    B = np.zeros((n, 7, 16))                                        # columns: X_i, X_i+1, T_i, t_i, t_i+1 (one spare)
    B[:, :6, :6] = end[:, 1:, :-1].transpose(2, 0, 1)
    B[:, :6, 6:12] = -np.eye(6)
    B[:, :6, 12] = f1[:, :-1].T
    B[:, :6, 13] = (f1 - np.einsum("ijn,jn->in", end[:, 1:], f0))[:, :-1].T
    B[:, 6, 12:15] = [1, 1, -1]
    column = np.column_stack([6 * k[:, None] + np.arange(12), 6 * N + k, 7 * N + k, 7 * N + k + 1, 0 * k])
    row = 7 * k[:, None] + np.arange(7)
    J = coo_matrix((B.ravel(), (np.repeat(row, 16), np.repeat(column[:, None], 7, 1).ravel())), (7 * n, 8 * N)).tocsr()
    keep = np.ones(8 * N)
    keep[7 * N] = 0                                                 # the first epoch is fixed
    return J.multiply(keep).tocsr()


for step in <<steps>>:                                              # factor of the masses of the perturbing bodies (continuation)
    strength = dict.fromkeys(<<extra>>, step)
    end, F, size = gaps(X, t, T)
    limit = min(limit, 10 * count)                                  # ten times the evaluations of the initial approximation
    for iteration in range(40):
        print(f"  iteration {iteration}: gap {size:.1e}")
        if size < 1e-9:
            break
        J = matrix(X, t, T, end)
        change = J.T @ spsolve((J @ J.T).tocsc(), -F.ravel())       # underdetermined system: minimum-norm correction
        part = 1.0
        while True:                                                 # step size control: the step is reduced if the residual grows
            Xn = X + part * change[:6 * N].reshape(N, 6)
            Tn, tn = T + part * change[6 * N:7 * N], t + part * change[7 * N:]
            end, F, new = gaps(Xn, tn, Tn)
            if new < (1 - 1e-4 * part) * size or (part < 1 / 64 and np.isfinite(new)):
                break
            part /= 2
        X, t, T, size = Xn, tn, Tn, new

def distance(points, curve):
    """Distance of each point from a curve that is straight between its samples."""
    i = cKDTree(curve).query(points)[1].clip(1, len(curve) - 2)     # the nearest sample, then the two pieces next to it
    d = np.full(len(points), np.inf)
    for a, b in ((curve[i - 1], curve[i]), (curve[i], curve[i + 1])):
        s = np.clip(((points - a) * (b - a)).sum(1) / ((b - a)**2).sum(1), 0, 1)
        d = np.minimum(d, np.linalg.norm(points - a - s[:, None] * (b - a), axis=1))
    return d


# 7. The trajectory in the inertial and in the rotating-pulsating frame (lengths over the distance of the primaries)
samples, limit = <<samples>>, np.inf
path = fly(X, t, T, samples)[:, 0]                                  # (6, arcs, points)
et = (et0 + TU * (t[:, None] + T[:, None] * np.linspace(0, 1, samples))).ravel()
r = path[:3].reshape(3, -1).T * L
to_1, to_2 = r - body(first, et), r - body(second, et)
turning = np.empty_like(r)
for i, e in enumerate(et):
    C, s, _ = turning_axes(e)
    turning[i] = to_1[i] @ C / np.linalg.norm(s[:3]) - [mu, 0, 0]
ideal = orbit(np.linspace(0, period, <<base>>))[:3].T
away = distance(turning, ideal) * L
joints = np.linalg.norm(path[:3, :-1, -1] - path[:3, 1:, 0], axis=0)
print(f"flight_days = {(et[-1] - et[0]) / 86400:.6f}")
print(f"farthest_from_cr3bp_km = {away.max():.2f}")
print(f"lowest_over_first_km = {np.linalg.norm(to_1, axis=1).min() - <<radius1>>:.2f}")
print(f"lowest_over_second_km = {np.linalg.norm(to_2, axis=1).min() - <<radius2>>:.2f}")
print(f"largest_gap_m = {joints.max() * L * 1e3:.6f}")

fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(121, projection="3d", title="Rotating frame")
ax.plot(*ideal.T, label="CR3BP")
ax.plot(*turning.T, lw=0.8, label="ephemeris model")
ax.scatter([-mu, 1 - mu], [0, 0], [0, 0], color="black")
ax.legend(), ax.set_aspect("equal")
ax = fig.add_subplot(122, projection="3d", title="Inertial frame centred on <<p1>> [km]")
ax.plot(*to_1.T, lw=0.8, label="spacecraft")
ax.plot(*body(second, et, first).T, lw=0.8, label="<<p2>>")
ax.legend(), ax.set_aspect("equal")
plt.show()
'''
J2_PY = '''J2, R_p = <<j2_value>>, <<j2_radius>> / L        # oblateness of <<centre_name>> and its equatorial radius
pole = np.array(<<pole>>)       # its axis of rotation


def oblate(r):
    """Acceleration due to the zonal harmonic J2, and its gradient."""
    p, I = pole[:, None], np.eye(3)[:, :, None]
    k, d, z = 1.5 * J2 * R_p**2, np.sqrt((r * r).sum(0)), pole @ r
    a = -k * (r / d**5 - 5 * z**2 * r / d**7 + 2 * z * p / d**5)
    rr, rp, pr, pp = r[:, None] * r[None], r[:, None] * p[None], p[:, None] * r[None], p[:, None] * p[None]
    G = -k * (I / d**5 - 5 * rr / d**7 - 5 * z**2 * I / d**7 - 10 * z * rp / d**7 + 35 * z**2 * rr / d**9
              + 2 * pp / d**5 - 10 * z * pr / d**7)
    return a, G

'''
J2_BODY_PY = '''
        a = a + m * oblate(s)[0]                                    # attraction of the body on the oblate origin'''
J2_CENTRE_PY = '''    a, G = a + oblate(r)[0], G + oblate(r)[1]
'''

EPHEMERIS_M = '''%% <<title>>
% Transition of an orbit from the circular restricted three-body problem (CR3BP) to an ephemeris model.
% The orbit is divided into arcs, each arc is transformed to its epoch with the instantaneous positions of the primaries, and
% multiple shooting corrects the arcs until they are continuous in position, velocity and time.
% Needs Mice, the SPICE toolkit for MATLAB (naif.jpl.nasa.gov/naif/toolkit_MATLAB.html), and the files below.
clear; close all
addpath('mice/src/mice', 'mice/lib')          % where Mice is

%% 1. The orbit of the CR3BP: one state on it and its period ("Animation" gives the script that finds them)
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L = <<lstar>>;       % unit of length [km]
T_s = <<tstar>>;     % unit of time of the CR3BP [s], for the epochs: 1/mean motion of the primaries
state = <<x0>>';
period = <<period>>;
revs = <<revs>>;                 % number of periods
per_rev = <<per_rev>>;             % arcs per period

%% 2. The ephemeris model<<kernel_note>>
files = <<kernels>>;
for k = 1:numel(files), cspice_furnsh(files{k}); end
p.et0 = <<et0>>;     % initial epoch, <<date>> [seconds after J2000, TDB]
p.centre = '<<centre>>';  p.first = '<<first>>';  p.second = '<<second>>';      % NAIF codes of the origin, <<p1>> and <<p2>>
p.GM = <<gm>>;       % [km^3/s^2] of the origin, <<centre_name>><<centre_alone>>
p.codes = <<codes>>;   % <<others_names>>
p.gms = <<gms>>;     % their GM
p.extra = <<extra_mask>>;              % 1 for the perturbing bodies, which are not in the CR3BP
p.mu = <<mu_real>>;          % mass ratio with these GM
p.L = L;  p.TU = sqrt(L^3/p.GM);      % units of the correction [km], [s]
p.J2 = <<j2_value>>;  p.R = <<j2_radius>>/L;  p.pole = <<pole>>';      % oblateness of the origin (0: left out), radius, axis

%% 3. Initial approximation: the consecutive arcs of the periodic orbit
opt = odeset('RelTol', 1e-12, 'AbsTol', 1e-12);
orbit = ode89(@(t, y) cr3bp(y, mu), [0 period], state, opt);
N = revs*per_rev;
tau = (0:N-1)*period/per_rev;
X = zeros(6, N);
for i = 1:N
    X(:, i) = place(deval(orbit, mod(tau(i), period)), p.et0 + tau(i)*T_s, p);
end
t = tau*T_s/p.TU;                              % initial time of each arc
T = ones(1, N)*period/per_rev*T_s/p.TU;        % its duration

%% 4. Newton's method. Unknowns: all states, durations and epochs (the first epoch is fixed).
%  Constraints: continuity in position, velocity and time between consecutive arcs.
global count limit                              % evaluations of the vector field in one integration, and their limit
limit = inf;
gm_full = p.gms;
for step = <<steps>>                            % factor of the masses of the perturbing bodies (continuation)
    p.gms = gm_full.*(1 - p.extra + step*p.extra);
    [last, Phi, F] = gaps(X, t, T, p);
    limit = min(limit, 10*count);               % ten times the evaluations of the initial approximation
    for iteration = 0:39
        fprintf('  iteration %d: gap %.1e\\n', iteration, norm(F(:)));
        if norm(F(:)) < 1e-9, break, end
        J = matrix(X, t, T, last, Phi, p);
        change = J'*((J*J')\\(-F(:)));          % underdetermined system: minimum-norm correction
        part = 1;
        while true                              % step size control: the step is reduced if the residual grows
            Xn = X + part*reshape(change(1:6*N), 6, N);
            Tn = T + part*change(6*N+1:7*N)';  tn = t + part*change(7*N+1:8*N)';
            [last, Phi, Fn] = gaps(Xn, tn, Tn, p);
            if norm(Fn(:)) < (1 - 1e-4*part)*norm(F(:)) || (part < 1/64 && all(isfinite(Fn(:)))), break, end
            part = part/2;
        end
        X = Xn;  T = Tn;  t = tn;  F = Fn;
    end
end

%% 5. The trajectory in the inertial and in the rotating-pulsating frame (lengths over the distance of the primaries)
samples = <<samples>>;  limit = inf;
path = fly(X, t, T, samples, p);               % 6 x arcs x points
et = p.et0 + p.TU*(t' + T'.*linspace(0, 1, samples));
r = reshape(path(1:3, :, :), 3, [])*L;
et = et(:)';
to_1 = r - cspice_spkpos(p.first, et, 'J2000', 'NONE', p.centre);
to_2 = r - cspice_spkpos(p.second, et, 'J2000', 'NONE', p.centre);
turning = zeros(size(r));
for i = 1:numel(et)
    [C, s] = turning_axes(et(i), p);
    turning(:, i) = C'*to_1(:, i)/norm(s(1:3)) - [mu; 0; 0];
end
ideal = deval(orbit, linspace(0, period, <<base>>));  ideal = ideal(1:3, :);
away = 0;
for i = 1:numel(et)
    a = ideal(:, 1:end-1);  b = diff(ideal, 1, 2);                 % the orbit in straight pieces
    s = min(max(sum((turning(:, i) - a).*b, 1)./sum(b.^2, 1), 0), 1);
    away = max(away, min(vecnorm(turning(:, i) - a - s.*b))*L);
end
joints = vecnorm(path(1:3, 1:end-1, end) - path(1:3, 2:end, 1));
fprintf('flight_days = %.6f\\n', (max(et) - min(et))/86400);
fprintf('farthest_from_cr3bp_km = %.2f\\n', away);
fprintf('lowest_over_first_km = %.2f\\n', min(vecnorm(to_1)) - <<radius1>>);
fprintf('lowest_over_second_km = %.2f\\n', min(vecnorm(to_2)) - <<radius2>>);
fprintf('largest_gap_m = %.6f\\n', max(joints)*L*1e3);

[~, order] = sort(et);
figure('Position', [100 100 1100 500])
subplot(1, 2, 1); hold on; axis equal; grid on; view(3); title('Rotating frame')
plot3(ideal(1, :), ideal(2, :), ideal(3, :))
plot3(turning(1, order), turning(2, order), turning(3, order))
plot3([-mu, 1 - mu], [0 0], [0 0], 'k.', 'MarkerSize', 18); legend('CR3BP', 'ephemeris model')
subplot(1, 2, 2); hold on; axis equal; grid on; view(3); title('Inertial frame centred on <<p1>> [km]')
moon = to_1 - to_2;
plot3(to_1(1, order), to_1(2, order), to_1(3, order))
plot3(moon(1, order), moon(2, order), moon(3, order)); legend('spacecraft', '<<p2>>')
cspice_kclear

%% Functions
function dy = cr3bp(y, mu)
d1 = y(1:3) + [mu; 0; 0];  d2 = y(1:3) - [1 - mu; 0; 0];
dy = [y(4:6); [y(1) + 2*y(5); y(2) - 2*y(4); 0] - (1 - mu)*d1/norm(d1)^3 - mu*d2/norm(d2)^3];
end

function [C, s, h] = turning_axes(et, p)
s = cspice_spkezr(p.second, et, 'J2000', 'NONE', p.first);
x = s(1:3)/norm(s(1:3));  w = cross(s(1:3), s(4:6));  h = norm(w);  z = w/h;
C = [x, cross(z, x), z];
end

function X = place(q, et, p)
% The state q of the CR3BP at the epoch et, transformed with the instantaneous distance and orientation of the primaries
[C, s, h] = turning_axes(et, p);
distance = norm(s(1:3));
rate = s(1:3)'*s(4:6)/distance;  turn = h/distance^2;              % rate of the distance, angular rate
dt = min(max(1e-4/turn, 1), 3600);
dC = (turning_axes(et + dt, p) - turning_axes(et - dt, p))/(2*dt);
r = p.mu*s(1:3) + distance*C*q(1:3);
v = p.mu*s(4:6) + rate*C*q(1:3) + distance*dC*q(1:3) + distance*turn*C*q(4:6);
X = ([r; v] + cspice_spkezr(p.first, et, 'J2000', 'NONE', p.centre))./[p.L*ones(3, 1); p.L/p.TU*ones(3, 1)];
end

function [a, G] = gravity(t, r, p)
% Accelerations at the positions r (3 x N) and times t (1 x N), and their gradients (3 x 3 x N)
[a, G] = point(r);
et = p.et0 + t*p.TU;
rest = t*p.TU - (et - p.et0);                                      % epochs are rounded to 1e-7 s; the positions are extrapolated over the remainder,
for k = 1:numel(p.codes)                                           % otherwise they are discontinuous and the step size becomes very small
    s = cspice_spkezr(p.codes{k}, et, 'J2000', 'NONE', p.centre);
    s = (s(1:3, :) + s(4:6, :).*rest)/p.L;
    m = p.gms(k)/p.GM;
    [b, H] = point(r - s);
    a = a + m*(b + point(s));                                      % second term: acceleration of the origin
    G = G + m*H;
    if p.J2, a = a + m*oblate(s, p); end                           % attraction of the body on the oblate origin
end
if p.J2, [b, H] = oblate(r, p);  a = a + b;  G = G + H; end
end

function [a, G] = point(r)
d = vecnorm(r);
a = -r./d.^3;
e = reshape(d, 1, 1, []);
G = 3*reshape(r, 3, 1, []).*reshape(r, 1, 3, [])./e.^5 - eye(3)./e.^3;
end

function [a, G] = oblate(r, p)
% Acceleration due to the zonal harmonic J2, and its gradient
k = 1.5*p.J2*p.R^2;  d = vecnorm(r);  z = p.pole'*r;  w = p.pole;
a = -k*(r./d.^5 - 5*z.^2.*r./d.^7 + 2*z.*w./d.^5);
d = reshape(d, 1, 1, []);  z = reshape(z, 1, 1, []);  c = reshape(r, 3, 1, []);  q = reshape(r, 1, 3, []);  I = eye(3);
G = -k*(I./d.^5 - 5*c.*q./d.^7 - 5*z.^2.*I./d.^7 - 10*z.*c.*w'./d.^7 + 35*z.^2.*c.*q./d.^9 + 2*(w*w')./d.^5 - 10*z.*w.*q./d.^7);
end

function dy = rates(s, y, t, T, p)
global count limit
count = count + 1;
if count > limit, error('fly:close', 'An arc comes too close to a body.'); end
n = numel(T);
y = reshape(y, 6, 7, n);                                           % first column the state, the others Phi
[a, G] = gravity(t + s*T, reshape(y(1:3, 1, :), 3, n), p);
dy = zeros(6, 7, n);
dy(1:3, :, :) = y(4:6, :, :);
dy(4:6, 1, :) = a;
dy(4:6, 2:7, :) = pagemtimes(G, y(1:3, 2:7, :));
dy = reshape(dy.*reshape(T, 1, 1, []), [], 1);
end

function [path, Phi] = fly(X, t, T, points, p)
% Integration of all arcs from t(i) over the duration T(i), with the independent variable scaled to [0, 1]
n = numel(T);
y0 = zeros(6, 7, n);  y0(:, 1, :) = X;  y0(:, 2:7, :) = repmat(eye(6), 1, 1, n);
[~, Y] = ode89(@(s, y) rates(s, y, t, T, p), linspace(0, 1, max(points, 3)), y0(:), odeset('RelTol', 1e-11, 'AbsTol', 1e-11));
Z = reshape(Y', 6, 7, n, []);
path = reshape(Z(:, 1, :, :), 6, n, []);  Phi = Z(:, 2:7, :, end);
end

function [last, Phi, F] = gaps(X, t, T, p)
global count
count = 0;
try
    [path, Phi] = fly(X, t, T, 3, p);
catch problem
    if ~strcmp(problem.identifier, 'fly:close'), rethrow(problem), end
    last = [];  Phi = [];  F = inf;  return                        % such a step is rejected
end
last = path(:, :, end);
F = [last(:, 1:end-1) - X(:, 2:end); t(1:end-1) + T(1:end-1) - t(2:end)];
end

function J = matrix(X, t, T, last, Phi, p)
% Jacobian matrix of the constraints (sparse: each arc is coupled only with the next one)
N = numel(T);  n = N - 1;
f1 = [last(4:6, :); gravity(t + T, last(1:3, :), p)];              % vector field at the final and at the initial state
f0 = [X(4:6, :); gravity(t, X(1:3, :), p)];
B = zeros(7, 15, n);  col = zeros(1, 15, n);                       % columns: X_i, X_i+1, T_i, t_i, t_i+1
for i = 1:n
    B(1:6, :, i) = [Phi(:, :, i), -eye(6), f1(:, i), f1(:, i) - Phi(:, :, i)*f0(:, i), zeros(6, 1)];
    B(7, 13:15, i) = [1 1 -1];
    col(1, :, i) = [6*(i-1) + (1:12), 6*N + i, 7*N + i, 7*N + i + 1];
end
row = repmat(reshape(1:7*n, 7, 1, n), 1, 15, 1);
J = sparse(row(:), reshape(repmat(col, 7, 1, 1), [], 1), B(:), 7*n, 8*N);
J(:, 7*N + 1) = 0;                                                 % the first epoch is fixed
end
'''
