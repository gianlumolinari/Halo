"""The scripts behind "Code": Python and MATLAB texts with <<placeholders>> for the numbers on the page.

Every script stands on its own (NumPy, SciPy and Matplotlib, or plain MATLAB without toolboxes), follows the steps
of the page and prints lines "name = value" that can be compared with the screen. `code_export` fills them in and
tests/test_code_export.py runs them.
"""

# ============================================================================ Orbit basics
ORBIT_PY = '''# <<title>>
# From the six orbital elements to position and velocity.
import numpy as np
import matplotlib.pyplot as plt

# 1. The central body: <<body>>
mu = <<mu>>        # gravitational parameter GM [km^3/s^2]
R = <<R>>          # equatorial radius [km]

# 2. The six orbital elements
a = <<a>>                      # semi-major axis [km]
e = <<e>>                      # eccentricity
i = np.radians(<<i>>)          # inclination
Omega = np.radians(<<raan>>)   # right ascension of the ascending node
omega = np.radians(<<argp>>)   # argument of periapsis
nu = np.radians(<<nu>>)        # true anomaly

# 3. Size, period and speeds
T = 2 * np.pi * np.sqrt(a**3 / mu)                 # Kepler's third law
r_p, r_a = a * (1 - e), a * (1 + e)                # periapsis and apoapsis radius
v_p = np.sqrt(mu * (2 / r_p - 1 / a))              # vis-viva equation
v_a = np.sqrt(mu * (2 / r_a - 1 / a))


# 4. Position and velocity in the plane of the orbit (perifocal frame: x points to the periapsis)
def perifocal(nu):
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    position = r * np.array([np.cos(nu), np.sin(nu), 0.0])
    velocity = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    return position, velocity


# 5. Rotation from the perifocal frame to the inertial frame of the <<frame>>
def R1(t):
    return np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]])


def R3(t):
    return np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]])


Q = R3(-Omega) @ R1(-i) @ R3(-omega)
<<axes>>position, velocity = (Q @ s for s in perifocal(nu))

print(f"period_min = {T / 60:.6f}")
print(f"periapsis_altitude_km = {r_p - R:.6f}")
print(f"apoapsis_altitude_km = {r_a - R:.6f}")
print(f"v_periapsis_km_s = {v_p:.8f}")
print(f"v_apoapsis_km_s = {v_a:.8f}")
for name, value in zip("xyz", position):
    print(f"{name}_km = {value:.6f}")
for name, value in zip("xyz", velocity):
    print(f"v{name}_km_s = {value:.9f}")
<<j2>>
# <<last>>. The orbit
orbit = np.array([Q @ perifocal(t)[0] for t in np.linspace(0, 2 * np.pi, 400)])
ax = plt.figure(figsize=(7, 7)).add_subplot(projection="3d")
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
ax.plot_surface(R * np.cos(u) * np.sin(v), R * np.sin(u) * np.sin(v), R * np.cos(v), color="steelblue", alpha=0.6)
ax.plot(*orbit.T, color="darkorange")
ax.scatter(*position, color="black")
ax.set_xlabel("x [km]"), ax.set_ylabel("y [km]"), ax.set_zlabel("z [km]")
ax.set_box_aspect([1, 1, 1])
w = np.abs(orbit).max()
ax.set_xlim(-w, w), ax.set_ylim(-w, w), ax.set_zlim(-w, w)
plt.show()
'''
ORBIT_PY_AXES = '''# the equator of <<body>> is not the Earth's: its axes in the J2000 frame, at the epoch on the page
Q = np.array(<<R_eq>>) @ Q
'''
ORBIT_PY_J2 = '''
# 6. The oblateness of the body (J2) causes a secular motion of the node and of the periapsis
J2 = <<J2>>        # oblateness coefficient
R_ref = <<R_ref>>  # reference radius of J2 [km]
n = 2 * np.pi / T
k = n * J2 * (R_ref / (a * (1 - e**2)))**2
raan_rate = -1.5 * k * np.cos(i)                       # [rad/s]
argp_rate = 0.75 * k * (5 * np.cos(i)**2 - 1)          # [rad/s]
print(f"raan_rate_deg_day = {np.degrees(raan_rate) * 86400:.8f}")
print(f"argp_rate_deg_day = {np.degrees(argp_rate) * 86400:.8f}")
'''
ORBIT_M = '''%% <<title>>
% From the six orbital elements to position and velocity.
clear; close all

%% 1. The central body: <<body>>
mu = <<mu>>;       % gravitational parameter GM [km^3/s^2]
R = <<R>>;         % equatorial radius [km]

%% 2. The six orbital elements
a = <<a>>;                  % semi-major axis [km]
e = <<e>>;                  % eccentricity
i = deg2rad(<<i>>);         % inclination
Omega = deg2rad(<<raan>>);  % right ascension of the ascending node
omega = deg2rad(<<argp>>);  % argument of periapsis
nu = deg2rad(<<nu>>);       % true anomaly

%% 3. Size, period and speeds
T = 2*pi*sqrt(a^3/mu);              % Kepler's third law
r_p = a*(1 - e);  r_a = a*(1 + e);  % periapsis and apoapsis radius
v_p = sqrt(mu*(2/r_p - 1/a));       % vis-viva equation
v_a = sqrt(mu*(2/r_a - 1/a));

%% 4. Position and velocity in the plane of the orbit (perifocal frame: x points to the periapsis)
p = a*(1 - e^2);
r_pf = @(nu) p./(1 + e*cos(nu)).*[cos(nu); sin(nu); 0*nu];
v_pf = @(nu) sqrt(mu/p)*[-sin(nu); e + cos(nu); 0*nu];

%% 5. Rotation from the perifocal frame to the inertial frame of the <<frame>>
R1 = @(t) [1 0 0; 0 cos(t) sin(t); 0 -sin(t) cos(t)];
R3 = @(t) [cos(t) sin(t) 0; -sin(t) cos(t) 0; 0 0 1];
Q = R3(-Omega)*R1(-i)*R3(-omega);
<<axes>>position = Q*r_pf(nu);
velocity = Q*v_pf(nu);

fprintf('period_min = %.6f\\n', T/60);
fprintf('periapsis_altitude_km = %.6f\\n', r_p - R);
fprintf('apoapsis_altitude_km = %.6f\\n', r_a - R);
fprintf('v_periapsis_km_s = %.8f\\n', v_p);
fprintf('v_apoapsis_km_s = %.8f\\n', v_a);
fprintf('x_km = %.6f\\ny_km = %.6f\\nz_km = %.6f\\n', position);
fprintf('vx_km_s = %.9f\\nvy_km_s = %.9f\\nvz_km_s = %.9f\\n', velocity);
<<j2>>
%% <<last>>. The orbit
orbit = Q*r_pf(linspace(0, 2*pi, 400));
figure; hold on; axis equal; grid on; view(35, 25)
[X, Y, Z] = sphere(40);
surf(R*X, R*Y, R*Z, 'FaceColor', [0.27 0.51 0.71], 'EdgeColor', 'none', 'FaceAlpha', 0.6)
plot3(orbit(1,:), orbit(2,:), orbit(3,:), 'Color', [0.9 0.5 0], 'LineWidth', 1.5)
plot3(position(1), position(2), position(3), 'k.', 'MarkerSize', 20)
xlabel('x [km]'); ylabel('y [km]'); zlabel('z [km]')
'''
ORBIT_M_AXES = '''% the equator of <<body>> is not the Earth's: its axes in the J2000 frame, at the epoch on the page
Q = <<R_eq>>*Q;
'''
ORBIT_M_J2 = '''
%% 6. The oblateness of the body (J2) causes a secular motion of the node and of the periapsis
J2 = <<J2>>;        % oblateness coefficient
R_ref = <<R_ref>>;  % reference radius of J2 [km]
n = 2*pi/T;
k = n*J2*(R_ref/(a*(1 - e^2)))^2;
raan_rate = -1.5*k*cos(i);              % [rad/s]
argp_rate = 0.75*k*(5*cos(i)^2 - 1);    % [rad/s]
fprintf('raan_rate_deg_day = %.8f\\n', rad2deg(raan_rate)*86400);
fprintf('argp_rate_deg_day = %.8f\\n', rad2deg(argp_rate)*86400);
'''

# ============================================================================ three-body: shared parts
CR3BP_PY = '''def cr3bp(t, y):
    """Motion in the rotating frame, with the state transition matrix Phi (derivative of the final state with respect to the initial state)."""
    r, v, Phi = y[:3], y[3:6], y[6:].reshape(6, 6)
    d1, d2 = r + [mu, 0, 0], r - [1 - mu, 0, 0]               # from <<p1>> and from <<p2>>
    r1, r2 = np.linalg.norm(d1), np.linalg.norm(d2)
    a = np.array([r[0] + 2 * v[1], r[1] - 2 * v[0], 0]) - (1 - mu) * d1 / r1**3 - mu * d2 / r2**3
    U = (np.diag([1.0, 1.0, 0.0]) - (1 - mu) * (np.eye(3) / r1**3 - 3 * np.outer(d1, d1) / r1**5)
         - mu * (np.eye(3) / r2**3 - 3 * np.outer(d2, d2) / r2**5))
    A = np.zeros((6, 6))
    A[:3, 3:], A[3:, :3], A[3, 4], A[4, 3] = np.eye(3), U, 2, -2
    return np.concatenate([v, a, (A @ Phi).ravel()])


def flow(state, time, n=None):
    """State and Phi after `time`; with n, the trajectory at n points."""
    y0 = np.concatenate([state, np.eye(6).ravel()])
    grid = None if n is None else np.linspace(0, time, n)
    s = solve_ivp(cr3bp, (0, time), y0, method="DOP853", rtol=1e-12, atol=1e-12, t_eval=grid)
    return s.y[:6] if n else (s.y[:6, -1], s.y[6:, -1].reshape(6, 6))


def jacobi(s):
    r1, r2 = np.linalg.norm(s[:3] + [mu, 0, 0]), np.linalg.norm(s[:3] - [1 - mu, 0, 0])
    return s[0]**2 + s[1]**2 + 2 * (1 - mu) / r1 + 2 * mu / r2 - s[3:6] @ s[3:6]
'''
CR3BP_M = '''function dy = cr3bp(~, y, mu)
% Motion in the rotating frame, with the state transition matrix Phi (derivative of the final state with respect to the initial state)
r = y(1:3);  v = y(4:6);  Phi = reshape(y(7:42), 6, 6);
d1 = r + [mu; 0; 0];  d2 = r - [1 - mu; 0; 0];            % from <<p1>> and from <<p2>>
r1 = norm(d1);  r2 = norm(d2);
a = [r(1) + 2*v(2); r(2) - 2*v(1); 0] - (1 - mu)*d1/r1^3 - mu*d2/r2^3;
U = diag([1 1 0]) - (1 - mu)*(eye(3)/r1^3 - 3*(d1*d1')/r1^5) - mu*(eye(3)/r2^3 - 3*(d2*d2')/r2^5);
A = [zeros(3), eye(3); U, [0 2 0; -2 0 0; 0 0 0]];
dy = [v; a; reshape(A*Phi, 36, 1)];
end

function [s, Phi, path] = flow(state, time, mu)
% State and Phi after `time`, and the trajectory
opt = odeset('RelTol', 1e-12, 'AbsTol', 1e-12);
[~, Y] = ode89(@(t, y) cr3bp(t, y, mu), [0 time], [state; reshape(eye(6), 36, 1)], opt);
s = Y(end, 1:6)';  Phi = reshape(Y(end, 7:42), 6, 6);  path = Y(:, 1:6)';
end

function C = jacobi(s, mu)
r1 = norm(s(1:3) + [mu; 0; 0]);  r2 = norm(s(1:3) - [1 - mu; 0; 0]);
C = s(1)^2 + s(2)^2 + 2*(1 - mu)/r1 + 2*mu/r2 - s(4:6)'*s(4:6);
end
'''

# ============================================================================ periodic orbits and cyclers
PERIODIC_PY = '''# <<title>>
# A periodic orbit of the circular restricted three-body problem (CR3BP), by differential correction.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]: the period of the primaries is 2 pi


# 2. Equations of motion
<<model>>

# 3. Rounded initial guess of the state and of the time
state = np.array(<<guess>>)
time = <<time>>
<<why>>
free = <<free>>       # components of the initial state that are varied
zero = <<zero>>       # components that must vanish after `time`<<zero_note>>

# 4. Newton's method: Phi maps a variation of the initial state to that of the final state
arcs = []
for k in range(25):
    end, Phi = flow(state, time)
    arcs.append(flow(state, time, 200))
    error = <<error>>
    print(f"  step {k}: error {np.abs(error).max():.1e}")
    if np.abs(error).max() < <<tol>>:
        break
    speed = cr3bp(0, np.concatenate([end, np.eye(6).ravel()]))[:6]
    J = np.column_stack([<<jac>>, speed[zero]])
    # more unknowns than conditions, because the orbits form a family: the correction of minimum norm
    change = np.linalg.lstsq(J, -error, rcond=1e-9)[0]
    state[free] += change[:-1]
    time += change[-1]
period = <<factor>>time

# 5. Stability: the eigenvalues of Phi after one period (monodromy matrix)
eigenvalues = np.linalg.eigvals(flow(state, period)[1])
largest = np.abs(eigenvalues).max()
print(f"period_days = {period * T_s / 86400:.8f}")
print(f"jacobi_constant = {jacobi(state):.10f}")
print(f"stability_index = {(largest + 1 / largest) / 2:.6f}")

# 6. The orbit, and the arcs of the iteration in grey
path = flow(state, period, <<n_plot>>)
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(<<proj>>)
for arc in arcs[:-1]:
    ax.plot(*arc[:<<dim>>], color="0.75", lw=0.8)
ax.plot(*path[:<<dim>>], color="darkorange")
ax.scatter(*([1 - mu] + [0] * (<<dim>> - 1)), color="black", label="<<p2>>")
if np.abs(path[0]).min() < 0.3 or path[0].min() < 0:
    ax.scatter(*([-mu] + [0] * (<<dim>> - 1)), color="steelblue", s=60, label="<<p1>>")
ax.set_xlabel("x"), ax.set_ylabel("y")
ax.set_aspect("equal"), ax.legend()
plt.show()
'''
PERIODIC_M = '''%% <<title>>
% A periodic orbit of the circular restricted three-body problem (CR3BP), by differential correction.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]: the period of the primaries is 2 pi

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. Rounded initial guess of the state and of the time
state = <<guess>>';
time = <<time>>;
<<why>>
free = <<free>>;     % components of the initial state that are varied
zero = <<zero>>;     % components that must vanish after `time`<<zero_note>>

%% 4. Newton's method: Phi maps a variation of the initial state to that of the final state
arcs = {};
for k = 0:24
    [stop, Phi, arcs{end+1}] = flow(state, time, mu); %#ok<SAGROW>
    err = <<error>>;
    fprintf('  step %d: error %.1e\\n', k, max(abs(err)));
    if max(abs(err)) < <<tol>>, break, end
    speed = cr3bp(0, [stop; reshape(eye(6), 36, 1)], mu);
    J = [<<jac>>, speed(zero)];
    % more unknowns than conditions, because the orbits form a family: the correction of minimum norm
    change = -pinv(J, 1e-9*norm(J))*err;
    state(free) = state(free) + change(1:end-1);
    time = time + change(end);
end
period = <<factor>>time;

%% 5. Stability: the eigenvalues of Phi after one period (monodromy matrix)
[~, M, path] = flow(state, period, mu);
largest = max(abs(eig(M)));
fprintf('period_days = %.8f\\n', period*T_s/86400);
fprintf('jacobi_constant = %.10f\\n', jacobi(state, mu));
fprintf('stability_index = %.6f\\n', (largest + 1/largest)/2);

%% 6. The orbit, and the arcs of the iteration in grey
figure; hold on; axis equal; grid on
for k = 1:numel(arcs) - 1
    plot3(arcs{k}(1,:), arcs{k}(2,:), arcs{k}(3,:), 'Color', [0.75 0.75 0.75])
end
plot3(path(1,:), path(2,:), path(3,:), 'Color', [0.9 0.5 0], 'LineWidth', 1.5)
plot3(1 - mu, 0, 0, 'k.', 'MarkerSize', 20)
text(1 - mu, 0, 0, '  <<p2>>')
xlabel('x'); ylabel('y'); zlabel('z')
<<view>>
%% Functions
<<model>>'''

# ============================================================================ manifolds and connections
CONNECT_PY = '''# <<title>>
# A trajectory that leaves one periodic orbit along its unstable manifold and
# reaches <<second>> along the stable one.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]


# 2. Equations of motion
<<model>>

# 3. The periodic orbits: initial state and period (the Code of "Periodic orbits" computes them)
orbit_A = np.array(<<xa>>)
period_A = <<ta>>
orbit_B = np.array(<<xb>>)
period_B = <<tb>>
eps = <<eps_km>> / L_km        # displacement of the initial states of the manifold from the orbit


# 4. Manifolds: displacement from the orbit along an eigenvector of its monodromy matrix
def direction(orbit, period, stable, tau, towards):
    """Eigenvector of the largest eigenvalue (unstable) or the smallest (stable) at the initial state of the orbit."""
    values, vectors = np.linalg.eig(flow(orbit, period)[1])
    k = np.argmin(np.abs(values)) if stable else np.argmax(np.abs(values))
    v = np.real(vectors[:, k])
    at_tau = flow(orbit, tau)[1] @ v                      # transport along the orbit by Phi
    return v if at_tau[:3] @ towards > 0 else -v          # one of the two branches


def seed(orbit, v, tau):
    """Initial state on the manifold, displaced from the orbit at the time tau."""
    s, Phi = flow(orbit, tau) if tau > 0 else (orbit, np.eye(6))
    d = Phi @ v
    return s + eps * d / np.linalg.norm(d[:3])


# rounded values from the page: time along A, time of flight to the section, time along B, time of flight (backwards)
tau_A, t_A, tau_B, t_B = <<x0>>
v_A = direction(orbit_A, period_A, False, tau_A, <<side_a>>)
v_B = direction(orbit_B, period_B, True, tau_B, <<side_b>>)


# 5. Join the two manifolds on the section <<section_name>>
def ends(q):
    return flow(seed(orbit_A, v_A, q[0]), q[1])[0], flow(seed(orbit_B, v_B, q[2]), q[3])[0]


def mismatch(q):
    A, B = ends(q)
    return np.array([A[<<idx>>] - <<val>>, B[<<idx>>] - <<val>><<conds>>])


q = np.array([tau_A, t_A, tau_B, t_B])
free = <<free>><<free_note>>
for k in range(20):
    F = mismatch(q)
    print(f"  step {k}: mismatch {np.abs(F).max():.1e}")
    if np.abs(F).max() < 1e-9:
        break
    J = np.empty((len(F), len(free)))
    for c, j in enumerate(free):
        h = np.zeros(4)
        h[j] = 1e-7
        J[:, c] = (mismatch(q + h) - mismatch(q - h)) / 2e-7
    q[free] -= np.linalg.solve(J, F)
A, B = ends(q)
V_ms = L_km / T_s * 1000                                  # unit of velocity [m/s]
print(f"jacobi_constant_A = {jacobi(orbit_A):.8f}")
print(f"jacobi_constant_B = {jacobi(orbit_B):.8f}")
print(f"time_of_flight_days = {(abs(q[1]) + abs(q[3])) * T_s / 86400:.6f}")
print(f"manoeuvre_m_s = {np.linalg.norm(A[3:] - B[3:]) * V_ms:.4f}")

# 6. The two tubes, and the connection
fig, ax = plt.subplots(figsize=(8, 7))
for orbit, period, v, t, color in ((orbit_A, period_A, v_A, q[1], "tab:red"), (orbit_B, period_B, v_B, q[3], "tab:blue")):
    for tau in np.linspace(0, period, 25)[1:]:
        ax.plot(*flow(seed(orbit, v, tau), t, 300)[:2], color=color, lw=0.4, alpha=0.6)
    ax.plot(*flow(orbit, period, 300)[:2], color="black", lw=1.2)
ax.plot(*flow(seed(orbit_A, v_A, q[0]), q[1], 800)[:2], color="gold", lw=2.5)
ax.plot(*flow(seed(orbit_B, v_B, q[2]), q[3], 800)[:2], color="gold", lw=2.5)
ax.scatter([1 - mu], [0], color="black", s=25)
ax.set_aspect("equal"), ax.set_xlabel("x"), ax.set_ylabel("y")
plt.show()
'''
CONNECT_M = '''%% <<title>>
% A trajectory that leaves one periodic orbit along its unstable manifold and
% reaches <<second>> along the stable one.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. The periodic orbits: initial state and period (the Code of "Periodic orbits" computes them)
orbit_A = <<xa>>';
period_A = <<ta>>;
orbit_B = <<xb>>';
period_B = <<tb>>;
epsilon = <<eps_km>>/L_km;     % displacement of the initial states of the manifold from the orbit

%% 4. Manifolds: displacement from the orbit along an eigenvector of its monodromy matrix (functions direction and seed)
% rounded values from the page: time along A, time of flight to the section, time along B, time of flight (backwards)
q = <<x0>>';
v_A = direction(orbit_A, period_A, false, q(1), <<side_a>>', mu);
v_B = direction(orbit_B, period_B, true, q(3), <<side_b>>', mu);

%% 5. Join the two manifolds on the section <<section_name>>
ends = @(q) [flow(seed(orbit_A, v_A, q(1), epsilon, mu), q(2), mu), flow(seed(orbit_B, v_B, q(3), epsilon, mu), q(4), mu)];
conditions = @(E) [E(<<idx>>, 1) - <<val>>; E(<<idx>>, 2) - <<val>><<conds>>];
free = <<free>>;<<free_note>>
for k = 0:19
    F = conditions(ends(q));
    fprintf('  step %d: mismatch %.1e\\n', k, max(abs(F)));
    if max(abs(F)) < 1e-9, break, end
    J = zeros(numel(F), numel(free));
    for c = 1:numel(free)
        h = zeros(4, 1);  h(free(c)) = 1e-7;
        J(:, c) = (conditions(ends(q + h)) - conditions(ends(q - h)))/2e-7;
    end
    q(free) = q(free) - J\\F;
end
E = ends(q);
V_ms = L_km/T_s*1000;                                     % unit of velocity [m/s]
fprintf('jacobi_constant_A = %.8f\\n', jacobi(orbit_A, mu));
fprintf('jacobi_constant_B = %.8f\\n', jacobi(orbit_B, mu));
fprintf('time_of_flight_days = %.6f\\n', (abs(q(2)) + abs(q(4)))*T_s/86400);
fprintf('manoeuvre_m_s = %.4f\\n', norm(E(4:6, 1) - E(4:6, 2))*V_ms);

%% 6. The two tubes, and the connection
figure; hold on; axis equal; grid on
draw = @(s, t, varargin) drawPath(s, t, mu, varargin{:});
for tau = linspace(0, period_A, 25)
    draw(seed(orbit_A, v_A, tau, epsilon, mu), q(2), 'Color', [0.84 0.15 0.16 0.5]);
end
for tau = linspace(0, period_B, 25)
    draw(seed(orbit_B, v_B, tau, epsilon, mu), q(4), 'Color', [0.12 0.47 0.71 0.5]);
end
draw(orbit_A, period_A, 'k', 'LineWidth', 1.2);
draw(orbit_B, period_B, 'k', 'LineWidth', 1.2);
draw(seed(orbit_A, v_A, q(1), epsilon, mu), q(2), 'Color', [0.9 0.7 0], 'LineWidth', 2.5);
draw(seed(orbit_B, v_B, q(3), epsilon, mu), q(4), 'Color', [0.9 0.7 0], 'LineWidth', 2.5);
plot(1 - mu, 0, 'k.', 'MarkerSize', 18); xlabel('x'); ylabel('y')

%% Functions
function v = direction(orbit, period, stable, tau, towards, mu)
% Eigenvector of the largest eigenvalue (unstable) or the smallest (stable) at the initial state of the orbit
[~, M] = flow(orbit, period, mu);
[V, D] = eig(M);
if stable, [~, k] = min(abs(diag(D))); else, [~, k] = max(abs(diag(D))); end
v = real(V(:, k));
Phi = eye(6);
if tau > 0, [~, Phi] = flow(orbit, tau, mu); end          % transport along the orbit by Phi
d = Phi*v;
if d(1:3)'*towards < 0, v = -v; end                       % one of the two branches
end

function s = seed(orbit, v, tau, epsilon, mu)
% Initial state on the manifold, displaced from the orbit at the time tau
s = orbit;  Phi = eye(6);
if tau > 0, [s, Phi] = flow(orbit, tau, mu); end
d = Phi*v;
s = s + epsilon*d/norm(d(1:3));
end

function drawPath(s, t, mu, varargin)
[~, ~, p] = flow(s, t, mu);
plot(p(1,:), p(2,:), varargin{:})
end

<<model>>'''

# ============================================================================ model fidelity
FIDELITY_PY = '''# <<title>>
# The same initial state propagated in three models of the motion near <<p1>> and <<p2>>.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system
mu = <<mu>>              # mass of <<p2_all>> over the total mass
L_km = <<lstar>>         # unit of length [km]
T_s = <<tstar>>          # unit of time [s]
start = np.array(<<x0>>)   # state in the rotating frame
days = <<days>>
tau = np.linspace(0, days * 86400 / T_s, <<n>>)


def attraction(r):
    """Gravitational attraction of the primaries plus the centrifugal term."""
    d1, d2 = r + [mu, 0, 0], r - [1 - mu, 0, 0]
    return (np.array([r[0], r[1], 0]) - (1 - mu) * d1 / np.linalg.norm(d1)**3 - mu * d2 / np.linalg.norm(d2)**3)


# 2. CR3BP: circular orbits of the primaries
def cr3bp(t, y):
    r, v = y[:3], y[3:]
    return np.concatenate([v, attraction(r) + [2 * v[1], -2 * v[0], 0]])


# 3. ER3BP: elliptic orbits of the primaries. Lengths are divided by their instantaneous distance
#    and the true anomaly nu is the independent variable.
e = <<e>>                         # eccentricity
nu0 = np.radians(<<nu0>>)         # initial true anomaly


def er3bp(nu, y):
    r, v = y[:3], y[3:]
    g = attraction(r)
    g[2] -= e * np.cos(nu) * r[2]
    return np.concatenate([v, g / (1 + e * np.cos(nu)) + [2 * v[1], -2 * v[0], 0]])


def true_anomaly(t):
    """True anomaly after the time t (Kepler's equation)."""
    E0 = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu0 / 2))
    M = E0 - e * np.sin(E0) + t
    E = M
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    beta = e / (1 + np.sqrt(1 - e**2))
    return E + 2 * np.arctan2(beta * np.sin(E), 1 - beta * np.cos(E))


# 4. BCR4BP: circular orbits, and the attraction of <<fourth>> on a third circle
m4 = <<ms>>                       # mass of <<fourth>> divided by the mass of the primaries
a4 = <<as_>>                      # its distance divided by the distance between the primaries
w4 = <<ws>>                       # its angular rate in the rotating frame
theta0 = np.radians(<<th0>>)      # its initial angle


def bcr4bp(t, y):
    r, v = y[:3], y[3:]
    u = np.array([np.cos(theta0 + w4 * t), np.sin(theta0 + w4 * t), 0])
    d = r - a4 * u
    tide = -m4 * (d / np.linalg.norm(d)**3 + u / a4**2)        # acceleration of the spacecraft minus that of the barycentre
    return np.concatenate([v, attraction(r) + [2 * v[1], -2 * v[0], 0] + tide])


# 5. Propagation in the three models and comparison with <<ref_name>>
def fly(f, grid):
    return solve_ivp(f, (grid[0], grid[-1]), start, method="DOP853", rtol=1e-12, atol=1e-12, t_eval=grid).y


paths = {"cr3bp": fly(cr3bp, tau), "er3bp": fly(er3bp, true_anomaly(tau)), "bcr4bp": fly(bcr4bp, tau)}
t = tau * T_s / 86400
fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6))
for name, X in paths.items():
    left.plot((X[0] - 1 + mu) * L_km, X[1] * L_km, label=name.upper(), lw=1.2)
    if name != "<<ref>>":
        apart = np.linalg.norm(X[:3] - paths["<<ref>>"][:3], axis=0) * L_km
        print(f"{name}_largest_separation_km = {apart.max():.3f}")
        right.semilogy(t[1:], apart[1:], label=name.upper())
left.set_aspect("equal"), left.set_xlabel("x from <<p2>> [km]"), left.set_ylabel("y [km]"), left.legend()
right.set_xlabel("time [days]"), right.set_ylabel("distance from the <<ref_up>> path [km]"), right.legend()
plt.show()
'''
FIDELITY_M = '''%% <<title>>
% The same initial state propagated in three models of the motion near <<p1>> and <<p2>>.
clear; close all

%% 1. The system
mu = <<mu>>;             % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;        % unit of length [km]
T_s = <<tstar>>;         % unit of time [s]
start = <<x0>>';         % state in the rotating frame
days = <<days>>;
tau = linspace(0, days*86400/T_s, <<n>>);

%% 2. ER3BP: the bodies move on ellipses, and the true anomaly nu takes the place of time
e = <<e>>;                    % eccentricity
nu0 = deg2rad(<<nu0>>);       % initial true anomaly

%% 3. BCR4BP: circles, and the pull of <<fourth>> on a third circle
m4 = <<ms>>;                  % mass of <<fourth>> divided by the mass of the primaries
a4 = <<as_>>;                 % its distance divided by the distance between the primaries
w4 = <<ws>>;                  % its angular rate in the rotating frame
theta0 = deg2rad(<<th0>>);    % its initial angle

%% 4. Fly the three (the equations are in the functions at the end)
path.cr3bp = fly(@(t, y) cr3bp(t, y, mu), tau, start);
path.er3bp = fly(@(nu, y) er3bp(nu, y, mu, e), trueAnomaly(tau, e, nu0), start);
path.bcr4bp = fly(@(t, y) bcr4bp(t, y, mu, m4, a4, w4, theta0), tau, start);

%% 5. Compare with <<ref_name>>
t = tau*T_s/86400;
figure
for name = ["cr3bp", "er3bp", "bcr4bp"]
    X = path.(name);
    subplot(1, 2, 1); hold on
    plot((X(1,:) - 1 + mu)*L_km, X(2,:)*L_km, 'DisplayName', upper(name))
    if name ~= "<<ref>>"
        apart = vecnorm(X(1:3,:) - path.<<ref>>(1:3,:))*L_km;
        fprintf('%s_largest_separation_km = %.3f\\n', name, max(apart));
        subplot(1, 2, 2); semilogy(t(2:end), apart(2:end), 'DisplayName', upper(name)); hold on
    end
end
subplot(1, 2, 1); axis equal; grid on; legend; xlabel('x from <<p2>> [km]'); ylabel('y [km]')
subplot(1, 2, 2); grid on; legend; xlabel('time [days]'); ylabel('distance from the <<ref_up>> path [km]')

%% Functions
function g = attraction(r, mu)
% Gravitational attraction of the primaries plus the centrifugal term
d1 = r + [mu; 0; 0];  d2 = r - [1 - mu; 0; 0];
g = [r(1); r(2); 0] - (1 - mu)*d1/norm(d1)^3 - mu*d2/norm(d2)^3;
end

function dy = cr3bp(~, y, mu)
v = y(4:6);
dy = [v; attraction(y(1:3), mu) + [2*v(2); -2*v(1); 0]];
end

function dy = er3bp(nu, y, mu, e)
v = y(4:6);
g = attraction(y(1:3), mu);
g(3) = g(3) - e*cos(nu)*y(3);
dy = [v; g/(1 + e*cos(nu)) + [2*v(2); -2*v(1); 0]];
end

function dy = bcr4bp(t, y, mu, m4, a4, w4, theta0)
v = y(4:6);
u = [cos(theta0 + w4*t); sin(theta0 + w4*t); 0];
d = y(1:3) - a4*u;
tide = -m4*(d/norm(d)^3 + u/a4^2);          % acceleration of the spacecraft minus that of the barycentre
dy = [v; attraction(y(1:3), mu) + [2*v(2); -2*v(1); 0] + tide];
end

function nu = trueAnomaly(t, e, nu0)
% True anomaly after the time t (Kepler's equation)
E0 = 2*atan(sqrt((1 - e)/(1 + e))*tan(nu0/2));
M = E0 - e*sin(E0) + t;
E = M;
for k = 1:30
    E = E - (E - e*sin(E) - M)./(1 - e*cos(E));
end
beta = e/(1 + sqrt(1 - e^2));
nu = E + 2*atan2(beta*sin(E), 1 - beta*cos(E));
end

function X = fly(f, grid, start)
[~, Y] = ode89(f, grid, start, odeset('RelTol', 1e-12, 'AbsTol', 1e-12));
X = Y';
end
'''

# ============================================================================ interplanetary
LAMBERT_PY = '''def lambert(r1, r2, tof, mu, turns=0, branch=1, prograde=True):
    """Initial and final velocity on the conic from r1 to r2 in the time tof (Lancaster and Blanchard, Izzo)."""
    c, n1, n2 = np.linalg.norm(r2 - r1), np.linalg.norm(r1), np.linalg.norm(r2)
    s = (n1 + n2 + c) / 2
    h = np.cross(r1, r2) / np.linalg.norm(np.cross(r1, r2))
    lam = np.sqrt(1 - c / s)
    if (h[2] < 0) == prograde:                      # transfer angle larger than 180 degrees
        lam, h = -lam, -h
    T = np.sqrt(2 * mu / s**3) * tof                # nondimensional time of flight

    def time(x):
        y, w = np.sqrt(1 - lam**2 * (1 - x**2)), 1 - x**2
        if abs(w) < 1e-9:
            return 2 / 3 * (1 - lam**3)
        q = x * y + lam * w
        angle = np.arccos(np.clip(q, -1, 1)) + turns * np.pi if w > 0 else np.arccosh(q)
        return (angle / np.sqrt(abs(w)) - x + lam * y) / w

    if turns == 0:
        x = brentq(lambda x: time(x) - T, -0.9999, 50, xtol=1e-14)
    else:                                           # two solutions, on both sides of the minimum time of flight
        x_min = minimize_scalar(time, bounds=(-0.99, 0.99), method="bounded", options=dict(xatol=1e-10)).x
        x = brentq(lambda x: time(x) - T, *((-0.99999, x_min) if branch == 1 else (x_min, 0.99999)), xtol=1e-14)
    y = np.sqrt(1 - lam**2 * (1 - x**2))
    g, rho = np.sqrt(mu * s / 2), (n1 - n2) / c
    sig = np.sqrt(1 - rho**2)
    u1, u2 = r1 / n1, r2 / n2
    v1 = g / n1 * ((lam * y - x - rho * (lam * y + x)) * u1 + sig * (y + lam * x) * np.cross(h, u1))
    v2 = g / n2 * (-(lam * y - x + rho * (lam * y + x)) * u2 + sig * (y + lam * x) * np.cross(h, u2))
    return v1, v2
'''
LAMBERT_M = '''function [v1, v2] = lambert(r1, r2, tof, mu, turns, branch, prograde)
% Initial and final velocity on the conic from r1 to r2 in the time tof (Lancaster and Blanchard, Izzo)
c = norm(r2 - r1);  n1 = norm(r1);  n2 = norm(r2);  s = (n1 + n2 + c)/2;
h = cross(r1, r2)/norm(cross(r1, r2));
lam = sqrt(1 - c/s);
if (h(3) < 0) == prograde, lam = -lam;  h = -h; end      % transfer angle larger than 180 degrees
T = sqrt(2*mu/s^3)*tof;                                  % nondimensional time of flight
f = @(x) flightTime(x, lam, turns) - T;
opt = optimset('TolX', 1e-14);
if turns == 0
    x = fzero(f, [-0.9999, 50], opt);
else                                                     % two solutions, on both sides of the minimum time of flight
    x_min = fminbnd(@(x) flightTime(x, lam, turns), -0.99, 0.99, optimset('TolX', 1e-10));
    if branch == 1, x = fzero(f, [-0.99999, x_min], opt); else, x = fzero(f, [x_min, 0.99999], opt); end
end
y = sqrt(1 - lam^2*(1 - x^2));
g = sqrt(mu*s/2);  rho = (n1 - n2)/c;  sig = sqrt(1 - rho^2);
u1 = r1/n1;  u2 = r2/n2;
v1 = g/n1*((lam*y - x - rho*(lam*y + x))*u1 + sig*(y + lam*x)*cross(h, u1));
v2 = g/n2*(-(lam*y - x + rho*(lam*y + x))*u2 + sig*(y + lam*x)*cross(h, u2));
end

function t = flightTime(x, lam, turns)
y = sqrt(1 - lam^2*(1 - x^2));  w = 1 - x^2;
if abs(w) < 1e-9, t = 2/3*(1 - lam^3); return, end
q = x*y + lam*w;
if w > 0, angle = acos(max(min(q, 1), -1)) + turns*pi; else, angle = acosh(q); end
t = (angle/sqrt(abs(w)) - x + lam*y)/w;
end
'''
TRANSFER_PY = '''# <<title>>
# The trajectory with patched conics: a conic about the Sun between each pair of points (Lambert's problem).
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
import matplotlib.pyplot as plt

mu_sun = <<mu_sun>>        # GM of the Sun [km^3/s^2]
AU = 149597870.7           # [km]


# 1. Lambert's problem
<<lambert>>

# 2. The bodies at the dates of the page: position [km] and velocity [km/s] about the Sun (JPL ephemeris, J2000 ecliptic)
bodies = [
<<bodies>>
]
# 3. The arcs: from, to, days, complete revolutions, branch. The points are the bodies above<<or_dsm>>
arcs = [
<<arcs>>
]

# 4. Solution of Lambert's problem for each arc
velocities = [lambert(np.array(r1), np.array(r2), days * 86400, mu_sun, turns, branch)
              for r1, r2, days, turns, branch in arcs]
onboard = 0.0
first, last = <<first>>, <<last>>      # arcs that depart from and arrive at each body
v_inf = velocities[0][0] - bodies[0][2]
print(f"C3_km2_s2 = {v_inf @ v_inf:.5f}")<<launch>>

# 5. Manoeuvres between two arcs away from the bodies
<<dsm>>
# 6. Flybys: the turn angle of the relative velocity determines the periapsis
for k, (name, mu_body, radius, lowest) in enumerate(<<flybys>>, start=1):      # GM, radius and minimum periapsis radius of a flyby [km]
    v_in = velocities[last[k]][1] - bodies[k][2]
    v_out = velocities[first[k]][0] - bodies[k][2]
    a, b = np.linalg.norm(v_in), np.linalg.norm(v_out)
    turn = np.arccos(v_in @ v_out / (a * b))
    half = lambda rp, v: np.arcsin(1 / (1 + rp * v**2 / mu_body))
    rp = brentq(lambda rp: half(rp, a) + half(rp, b) - turn, 1.0, 1e12)
    dv = abs(np.sqrt(a**2 + 2 * mu_body / rp) - np.sqrt(b**2 + 2 * mu_body / rp))      # impulsive manoeuvre at the periapsis
    if rp < lowest:                                         # below the minimum radius: maximum turn angle at the minimum radius,
        rp = lowest                                         # and a manoeuvre at a large distance for the remaining turn and the change of speed
        rest = max(turn - 2 * half(rp, a), 0.0)
        dv = np.sqrt(a**2 + b**2 - 2 * a * b * np.cos(rest))
    onboard += dv
    print(f"flyby_{k}_altitude_km = {rp - radius:.1f}")
    print(f"flyby_{k}_turn_deg = {np.degrees(turn):.3f}")

# 7. Arrival
v_arr = np.linalg.norm(velocities[-1][1] - bodies[-1][2])
print(f"arrival_v_inf_km_s = {v_arr:.5f}")
<<arrival>>
print(f"onboard_dv_km_s = {onboard:.5f}")


# 8. Plot
def two_body(t, y):
    return np.concatenate([y[3:], -mu_sun * y[:3] / np.linalg.norm(y[:3])**3])


def path(r, v, seconds):
    s = solve_ivp(two_body, (0, seconds), np.concatenate([r, v]), rtol=1e-10, atol=1e-6, t_eval=np.linspace(0, seconds, 400))
    return s.y[:2] / AU


fig, ax = plt.subplots(figsize=(8, 8))
for name, r, v in bodies:
    a = 1 / (2 / np.linalg.norm(r) - np.dot(v, v) / mu_sun)
    if a > 0:
        ax.plot(*path(r, v, 2 * np.pi * np.sqrt(a**3 / mu_sun)), color="0.8", lw=1)
    ax.scatter(r[0] / AU, r[1] / AU, s=25, color="black")
    ax.annotate(name, (r[0] / AU, r[1] / AU), xytext=(6, 6), textcoords="offset points")
for (r1, r2, days, *_), (v1, _) in zip(arcs, velocities):
    ax.plot(*path(np.array(r1), v1, days * 86400), color="darkorange")
ax.scatter(0, 0, color="gold", s=120)
ax.set_aspect("equal"), ax.set_xlabel("x [AU]"), ax.set_ylabel("y [AU]")
plt.show()
'''
TRANSFER_M = '''%% <<title>>
% The trajectory with patched conics: a conic about the Sun between each pair of points (Lambert's problem).
clear; close all
mu_sun = <<mu_sun>>;       % GM of the Sun [km^3/s^2]
AU = 149597870.7;          % [km]

%% 1. Lambert's problem is solved by the function lambert at the end of the file

%% 2. The bodies at the dates of the page: position [km] and velocity [km/s] about the Sun (JPL ephemeris, J2000 ecliptic)
names = <<names>>;
r_body = <<r_body>>';
v_body = <<v_body>>';

%% 3. The arcs: from (3), to (3), days, full turns, branch. The points are the bodies above<<or_dsm>>
arcs = <<arcs>>;

%% 4. Solution of Lambert's problem for each arc
n = size(arcs, 1);
v1 = zeros(3, n);  v2 = zeros(3, n);
for k = 1:n
    [v1(:, k), v2(:, k)] = lambert(arcs(k, 1:3)', arcs(k, 4:6)', arcs(k, 7)*86400, mu_sun, arcs(k, 8), arcs(k, 9), true);
end
onboard = 0;
first = <<first>>;  last = <<last>>;      % arcs that depart from and arrive at each body
v_inf = v1(:, 1) - v_body(:, 1);
fprintf('C3_km2_s2 = %.5f\\n', v_inf'*v_inf);<<launch>>

%% 5. Manoeuvres between two arcs away from the bodies
<<dsm>>
%% 6. Flybys: the turn angle of the relative velocity determines the periapsis
mu_flyby = <<mu_flyby>>;  radius = <<rad_flyby>>;  lowest = <<low_flyby>>;      % GM, radius and minimum periapsis radius of a flyby [km]
for k = 1:numel(mu_flyby)
    v_in = v2(:, last(k+1)) - v_body(:, k+1);
    v_out = v1(:, first(k+1)) - v_body(:, k+1);
    a = norm(v_in);  b = norm(v_out);
    turn = acos(v_in'*v_out/(a*b));
    half = @(rp, v) asin(1/(1 + rp*v^2/mu_flyby(k)));
    rp = fzero(@(rp) half(rp, a) + half(rp, b) - turn, [1, 1e12]);
    dv = abs(sqrt(a^2 + 2*mu_flyby(k)/rp) - sqrt(b^2 + 2*mu_flyby(k)/rp));   % impulsive manoeuvre at the periapsis
    if rp < lowest(k)                                        % below the minimum radius: maximum turn angle at the minimum radius,
        rp = lowest(k);                                      % and a manoeuvre at a large distance for the remaining turn and the change of speed
        rest = max(turn - 2*half(rp, a), 0);
        dv = sqrt(a^2 + b^2 - 2*a*b*cos(rest));
    end
    onboard = onboard + dv;
    fprintf('flyby_%d_altitude_km = %.1f\\n', k, rp - radius(k));
    fprintf('flyby_%d_turn_deg = %.3f\\n', k, rad2deg(turn));
end

%% 7. Arrival
v_arr = norm(v2(:, end) - v_body(:, end));
fprintf('arrival_v_inf_km_s = %.5f\\n', v_arr);
<<arrival>>
fprintf('onboard_dv_km_s = %.5f\\n', onboard);

%% 8. Plot
figure; hold on; axis equal; grid on
for k = 1:size(r_body, 2)
    a = 1/(2/norm(r_body(:, k)) - norm(v_body(:, k))^2/mu_sun);
    if a > 0
        X = conic(r_body(:, k), v_body(:, k), 2*pi*sqrt(a^3/mu_sun), mu_sun)/AU;
        plot(X(:, 1), X(:, 2), 'Color', [0.8 0.8 0.8])
    end
    plot(r_body(1, k)/AU, r_body(2, k)/AU, 'k.', 'MarkerSize', 16)
    text(r_body(1, k)/AU, r_body(2, k)/AU, "  " + names(k))
end
for k = 1:n
    X = conic(arcs(k, 1:3)', v1(:, k), arcs(k, 7)*86400, mu_sun)/AU;
    plot(X(:, 1), X(:, 2), 'Color', [0.9 0.5 0], 'LineWidth', 1.5)
end
plot(0, 0, 'y.', 'MarkerSize', 40); xlabel('x [AU]'); ylabel('y [AU]')

%% Functions
function X = conic(r, v, seconds, mu)
f = @(t, y) [y(4:6); -mu*y(1:3)/norm(y(1:3))^3];
[~, X] = ode113(f, linspace(0, seconds, 400), [r; v], odeset('RelTol', 1e-10, 'AbsTol', 1e-6));
end

<<lambert>>'''

# ============================================================================ to the Moon
MOON_PY = '''# <<title>>
# From low Earth orbit to the Moon, with the gravitational attraction of the Earth, the Moon and the Sun.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

mu_earth, mu_moon, mu_sun = <<mu_e>>, <<mu_m>>, <<mu_s>>      # GM [km^3/s^2]
R_earth, R_moon = <<R_e>>, <<R_m>>                            # radii [km]

# 1. Initial state, on <<launch>>: positions [km] and velocities [km/s] from the centre of the Earth (J2000)
spacecraft = <<sc>>
moon = <<moon>>
sun = <<sun>>


# 2. Equations of motion relative to the Earth: point masses, with the acceleration of the origin subtracted
def pull(mu, d):
    return mu * d / np.linalg.norm(d)**3


def motion(t, y):
    r, m, s = y[0:3], y[6:9], y[12:15]
    earth = pull(mu_moon, m) + pull(mu_sun, s)
    a_craft = -pull(mu_earth, r) + pull(mu_moon, m - r) + pull(mu_sun, s - r) - earth
    a_moon = -pull(mu_earth, m) + pull(mu_sun, s - m) - earth
    a_sun = -pull(mu_earth, s) + pull(mu_moon, m - s) - earth
    return np.concatenate([y[3:6], a_craft, y[9:12], a_moon, y[15:18], a_sun])


# 3. Integrate until the closest approach to the Moon, where the distance stops decreasing
def closest(t, y):
    return (y[0:3] - y[6:9]) @ (y[3:6] - y[9:12])


closest.direction, closest.terminal = 1, True
sol = solve_ivp(motion, (0, 9 * 86400), np.concatenate([spacecraft, moon, sun]), method="DOP853", rtol=1e-12, atol=1e-9,
                events=closest, dense_output=True)
t_end, y = sol.t[-1], sol.y[:, -1]
r0, v0 = np.linalg.norm(spacecraft[:3]), np.linalg.norm(spacecraft[3:])
r1, v1 = np.linalg.norm(y[0:3] - y[6:9]), np.linalg.norm(y[3:6] - y[9:12])

# 4. The two manoeuvres, from and to a circular orbit
print(f"C3_km2_s2 = {v0**2 - 2 * mu_earth / r0:.5f}")
print(f"injection_dv_km_s = {v0 - np.sqrt(mu_earth / r0):.5f}")
print(f"flight_time_days = {t_end / 86400:.5f}")
print(f"altitude_over_moon_km = {r1 - R_moon:.1f}")
print(f"capture_dv_km_s = {v1 - np.sqrt(mu_moon / r1):.4f}")

# 5. Plot
Y = sol.sol(np.linspace(0, t_end, 600))
fig, ax = plt.subplots(figsize=(9, 7))
ax.plot(Y[0], Y[1], color="darkorange", label="spacecraft")
ax.plot(Y[6], Y[7], color="0.5", label="Moon")
ax.add_patch(plt.Circle((0, 0), R_earth, color="steelblue"))
ax.set_aspect("equal"), ax.set_xlabel("x [km]"), ax.set_ylabel("y [km]"), ax.legend()
plt.show()
'''
MOON_M = '''%% <<title>>
% From low Earth orbit to the Moon, with the gravitational attraction of the Earth, the Moon and the Sun.
clear; close all
mu = [<<mu_e>>, <<mu_m>>, <<mu_s>>];       % GM of the Earth, the Moon and the Sun [km^3/s^2]
R_earth = <<R_e>>;  R_moon = <<R_m>>;      % radii [km]

%% 1. Initial state, on <<launch>>: positions [km] and velocities [km/s] from the centre of the Earth (J2000)
spacecraft = <<sc>>';
moon = <<moon>>';
sun = <<sun>>';

%% 2. and 3. Integrate until the closest approach to the Moon, where the distance stops decreasing
opt = odeset('RelTol', 1e-12, 'AbsTol', 1e-9, 'Events', @closest);
[t, Y] = ode89(@(t, y) motion(t, y, mu), [0, 9*86400], [spacecraft; moon; sun], opt);
y = Y(end, :)';
r0 = norm(spacecraft(1:3));  v0 = norm(spacecraft(4:6));
r1 = norm(y(1:3) - y(7:9));  v1 = norm(y(4:6) - y(10:12));

%% 4. The two manoeuvres, from and to a circular orbit
fprintf('C3_km2_s2 = %.5f\\n', v0^2 - 2*mu(1)/r0);
fprintf('injection_dv_km_s = %.5f\\n', v0 - sqrt(mu(1)/r0));
fprintf('flight_time_days = %.5f\\n', t(end)/86400);
fprintf('altitude_over_moon_km = %.1f\\n', r1 - R_moon);
fprintf('capture_dv_km_s = %.4f\\n', v1 - sqrt(mu(2)/r1));

%% 5. Plot
figure; hold on; axis equal; grid on
plot(Y(:, 1), Y(:, 2), 'Color', [0.9 0.5 0], 'LineWidth', 1.5)
plot(Y(:, 7), Y(:, 8), 'Color', [0.5 0.5 0.5])
rectangle('Position', R_earth*[-1 -1 2 2], 'Curvature', [1 1], 'FaceColor', [0.27 0.51 0.71])
legend('spacecraft', 'Moon'); xlabel('x [km]'); ylabel('y [km]')

%% Functions
function a = pull(mu, d)
a = mu*d/norm(d)^3;
end

function dy = motion(~, y, mu)
% Equations of motion relative to the Earth: point masses, with the acceleration of the origin subtracted
r = y(1:3);  m = y(7:9);  s = y(13:15);
earth = pull(mu(2), m) + pull(mu(3), s);
a_craft = -pull(mu(1), r) + pull(mu(2), m - r) + pull(mu(3), s - r) - earth;
a_moon = -pull(mu(1), m) + pull(mu(3), s - m) - earth;
a_sun = -pull(mu(1), s) + pull(mu(2), m - s) - earth;
dy = [y(4:6); a_craft; y(10:12); a_moon; y(16:18); a_sun];
end

function [value, terminal, direction] = closest(~, y)
value = (y(1:3) - y(7:9))'*(y(4:6) - y(10:12));
terminal = 1;  direction = 1;
end
'''

# ============================================================================ gravity assist
GRAVITY_PY = r'''# <<title>>
# A gravity assist: from the arrival velocity at the planet to the new heliocentric orbit (patched conics).
import numpy as np
import matplotlib.pyplot as plt

# 1. The encounter: states of the planet and the spacecraft in ecliptic J2000 axes [km, km/s]
mu_sun = <<mu_sun>>
mu = <<mu>>                  # GM of the planet [km^3/s^2]
R = <<R>>                    # its radius [km]
r_planet = np.array(<<r_planet>>)
v_planet = np.array(<<v_planet>>)
v_inf_in = np.array(<<vinf_in>>)     # velocity of the spacecraft relative to the planet

# 2. Design parameters
altitude = <<altitude>>      # of the periapsis [km]
theta = np.radians(<<theta>>)     # direction of B in the B-plane, from T towards R

# 3. The hyperbola about the planet
v_inf = np.linalg.norm(v_inf_in)
rp = R + altitude
e = 1 + rp * v_inf**2 / mu
turn = 2 * np.arcsin(1 / e)
B = rp * np.sqrt(1 + 2 * mu / (rp * v_inf**2))
B_impact = R * np.sqrt(1 + 2 * mu / (R * v_inf**2))
print(f"turn_deg = {np.degrees(turn):.6f}")
print(f"B_km = {B:.4f}")
print(f"B_impact_km = {B_impact:.4f}")

# 4. The axes of the B-plane and the aiming point
S = v_inf_in / v_inf
T = np.cross(S, [0, 0, 1])
T = T / np.linalg.norm(T)
Rh = np.cross(S, T)
B_hat = np.cos(theta) * T + np.sin(theta) * Rh
print(f"B_dot_T_km = {B * np.cos(theta):.4f}")
print(f"B_dot_R_km = {B * np.sin(theta):.4f}")

# 5. After the flyby: equal magnitude of the relative velocity, different direction
v_inf_out = v_inf * (np.cos(turn) * S - np.sin(turn) * B_hat)
v_after = v_planet + v_inf_out
r = np.linalg.norm(r_planet)
a = 1 / (2 / r - v_after @ v_after / mu_sun)          # negative for a hyperbolic heliocentric orbit
h = np.cross(r_planet, v_after)
au = 149597870.7
print(f"energy_change_km2_s2 = {v_planet @ (v_inf_out - v_inf_in):.6f}")
print(f"a_after_au = {a / au:.8f}")
print(f"e_after = {np.sqrt(1 - h @ h / (mu_sun * a)):.8f}")
print(f"i_after_deg = {np.degrees(np.arccos(h[2] / np.linalg.norm(h))):.6f}")

# 6. The energy for every direction of B at this altitude
angles = np.radians(np.arange(0, 361))
gain = [v_planet @ (v_inf * (np.cos(turn) * S - np.sin(turn) * (np.cos(q) * T + np.sin(q) * Rh)) - v_inf_in) for q in angles]
plt.plot(np.degrees(angles), gain)
plt.plot(np.degrees(theta) % 360, v_planet @ (v_inf_out - v_inf_in), "o")
plt.xlabel("theta [deg]"), plt.ylabel("change of the energy about the Sun [km^2/s^2]")
plt.show()
'''
GRAVITY_M = r'''%% <<title>>
% A gravity assist: from the arrival velocity at the planet to the new heliocentric orbit (patched conics).
clear; close all

%% 1. The encounter: states of the planet and the spacecraft in ecliptic J2000 axes [km, km/s]
mu_sun = <<mu_sun>>;
mu = <<mu>>;                 % GM of the planet [km^3/s^2]
R = <<R>>;                   % its radius [km]
r_planet = <<r_planet>>';
v_planet = <<v_planet>>';
v_inf_in = <<vinf_in>>';     % velocity of the spacecraft relative to the planet

%% 2. Design parameters
altitude = <<altitude>>;     % of the periapsis [km]
theta = deg2rad(<<theta>>);  % direction of B in the B-plane, from T towards R

%% 3. The hyperbola about the planet
v_inf = norm(v_inf_in);
rp = R + altitude;
e = 1 + rp*v_inf^2/mu;
turn = 2*asin(1/e);
B = rp*sqrt(1 + 2*mu/(rp*v_inf^2));
B_impact = R*sqrt(1 + 2*mu/(R*v_inf^2));
fprintf('turn_deg = %.6f\n', rad2deg(turn));
fprintf('B_km = %.4f\n', B);
fprintf('B_impact_km = %.4f\n', B_impact);

%% 4. The axes of the B-plane and the aiming point
S = v_inf_in/v_inf;
T = cross(S, [0; 0; 1]);
T = T/norm(T);
Rh = cross(S, T);
B_hat = cos(theta)*T + sin(theta)*Rh;
fprintf('B_dot_T_km = %.4f\n', B*cos(theta));
fprintf('B_dot_R_km = %.4f\n', B*sin(theta));

%% 5. After the flyby: equal magnitude of the relative velocity, different direction
v_inf_out = v_inf*(cos(turn)*S - sin(turn)*B_hat);
v_after = v_planet + v_inf_out;
r = norm(r_planet);
a = 1/(2/r - dot(v_after, v_after)/mu_sun);           % negative for a hyperbolic heliocentric orbit
h = cross(r_planet, v_after);
au = 149597870.7;
fprintf('energy_change_km2_s2 = %.6f\n', dot(v_planet, v_inf_out - v_inf_in));
fprintf('a_after_au = %.8f\n', a/au);
fprintf('e_after = %.8f\n', sqrt(1 - dot(h, h)/(mu_sun*a)));
fprintf('i_after_deg = %.6f\n', acosd(h(3)/norm(h)));

%% 6. The energy for every direction of B at this altitude
q = deg2rad(0:360);
out = v_inf*(cos(turn)*S - sin(turn)*(T*cos(q) + Rh*sin(q)));
plot(rad2deg(q), v_planet'*(out - v_inf_in)); hold on
plot(mod(rad2deg(theta), 360), dot(v_planet, v_inf_out - v_inf_in), 'o')
xlabel('theta [deg]'); ylabel('change of the energy about the Sun [km^2/s^2]')
'''

# ============================================================================ integrators
INTEGRATORS_PY = r'''# <<title>>
# Three integrators with an equal number of evaluations of the vector field: leapfrog and Yoshida 4 (symplectic) and Runge-Kutta 4.
import math
import matplotlib.pyplot as plt

# 1. The problem. The larger primary is at the origin and the smaller one (if any) at (1, 0, 0), in axes that rotate with the angular velocity w
gm1, gm2, w = <<gm1>>, <<gm2>>, <<w>>
x0 = <<x0>>        # position and velocity in these axes
period = <<period>>
revolutions = <<revs>>
evaluations = <<evals>>                 # of the force, per revolution


def force(q):
    r3 = math.dist(q, (0, 0, 0)) ** 3
    f = [-gm1 * c / r3 for c in q]
    if gm2:
        d = (q[0] - 1, q[1], q[2])
        d3 = math.dist(d, (0, 0, 0)) ** 3
        f = [a - gm2 * c / d3 for a, c in zip(f, d)]
        f[0] -= gm2                     # acceleration of the larger primary
    return f


def energy(q, p):
    H = 0.5 * sum(c * c for c in p) - w * (q[0] * p[1] - q[1] * p[0]) - gm1 / math.dist(q, (0, 0, 0))
    return H + (gm2 * q[0] - gm2 / math.dist(q, (1, 0, 0)) if gm2 else 0)


# 2. The two parts of the Hamiltonian with exact solutions
def drift(q, p, h):
    q = [a + h * b for a, b in zip(q, p)]
    c, s = math.cos(w * h), math.sin(w * h)            # rotation of the axes by w h
    return [c * q[0] + s * q[1], -s * q[0] + c * q[1], q[2]], [c * p[0] + s * p[1], -s * p[0] + c * p[1], p[2]]


def kick(q, p, h):
    return q, [a + h * b for a, b in zip(p, force(q))]


def leapfrog(q, p, h):
    q, p = drift(q, p, h / 2)
    q, p = kick(q, p, h)
    return drift(q, p, h / 2)


w1 = 1 / (2 - 2 ** (1 / 3))


def yoshida4(q, p, h):
    for c in (w1, 1 - 2 * w1, w1):
        q, p = leapfrog(q, p, c * h)
    return q, p


# 3. Runge-Kutta of order 4, for comparison
def rates(q, p):
    f = force(q)
    return [p[0] + w * q[1], p[1] - w * q[0], p[2]], [f[0] + w * p[1], f[1] - w * p[0], f[2]]


def rk4(q, p, h):
    def at(k, c):
        return [a + c * h * b for a, b in zip(q, k[0])], [a + c * h * b for a, b in zip(p, k[1])]
    k1 = rates(q, p)
    k2 = rates(*at(k1, 0.5))
    k3 = rates(*at(k2, 0.5))
    k4 = rates(*at(k3, 1.0))
    return tuple([a + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(s, k1[i], k2[i], k3[i], k4[i])] for i, s in enumerate((q, p)))


# 4. Equal number of evaluations for each method: with several evaluations per step, the step is longer
for name, step, cost in (("leapfrog", leapfrog, 1), ("yoshida4", yoshida4, 3), ("rk4", rk4, 4)):
    n = max(1, round(evaluations / cost))
    q, p = list(x0[:3]), [x0[3] - w * x0[1], x0[4] + w * x0[0], x0[5]]
    H0, largest, t, e = energy(q, p), 0.0, [], []
    for k in range(1, n * revolutions + 1):
        q, p = step(q, p, period / n)
        largest = max(largest, abs(energy(q, p) / H0 - 1))
        if k % max(1, n // 20) == 0:
            t.append(k / n), e.append(largest)
    print(f"{name}_energy_error = {largest:.8e}")
    plt.loglog(t, e, label=name)
plt.xlabel("revolutions"), plt.ylabel("largest error of the energy so far"), plt.legend()
plt.show()
'''
INTEGRATORS_M = r'''%% <<title>>
% Three integrators with an equal number of evaluations of the vector field: leapfrog and Yoshida 4 (symplectic) and Runge-Kutta 4.
clear; close all

%% 1. The problem. The larger primary is at the origin and the smaller one (if any) at (1, 0, 0), in axes that rotate with the angular velocity w
gm1 = <<gm1>>;  gm2 = <<gm2>>;  w = <<w>>;
x0 = <<x0>>';      % position and velocity in these axes
period = <<period>>;
revolutions = <<revs>>;
evaluations = <<evals>>;                % of the force, per revolution

%% 2. The same work for each: a method with several evaluations per step gets longer steps
names = {'leapfrog', 'yoshida4', 'rk4'};
steps = {@(q, p, h) leapfrog(q, p, h, gm1, gm2, w), @(q, p, h) yoshida4(q, p, h, gm1, gm2, w), @(q, p, h) rk4(q, p, h, gm1, gm2, w)};
cost = [1 3 4];                         % evaluations in one step
per_rev = <<per_rev>>;            % steps per revolution: evaluations/cost, rounded
figure; hold on
for j = 1:3
    n = per_rev(j);
    q = x0(1:3);  p = x0(4:6) + w*[-q(2); q(1); 0];
    H0 = energy(q, p, gm1, gm2, w);
    e = zeros(1, n*revolutions);  largest = 0;
    for k = 1:n*revolutions
        [q, p] = steps{j}(q, p, period/n);
        largest = max(largest, abs(energy(q, p, gm1, gm2, w)/H0 - 1));
        e(k) = largest;
    end
    fprintf('%s_energy_error = %.8e\n', names{j}, largest);
    plot((1:n*revolutions)/n, e, 'DisplayName', names{j})
end
set(gca, 'XScale', 'log', 'YScale', 'log'); legend show
xlabel('revolutions'); ylabel('largest error of the energy so far')

%% 3. The two motions that are known exactly
function [q, p] = drift(q, p, h, w)
q = q + h*p;
R = [cos(w*h) sin(w*h) 0; -sin(w*h) cos(w*h) 0; 0 0 1];      % rotation of the axes by w h
q = R*q;  p = R*p;
end

function f = force(q, gm1, gm2)
f = -gm1*q/norm(q)^3;
if gm2 > 0
    d = q - [1; 0; 0];
    f = f - gm2*d/norm(d)^3 - [gm2; 0; 0];                   % acceleration of the larger primary
end
end

function H = energy(q, p, gm1, gm2, w)
H = (p'*p)/2 - w*(q(1)*p(2) - q(2)*p(1)) - gm1/norm(q);
if gm2 > 0
    H = H - gm2/norm(q - [1; 0; 0]) + gm2*q(1);
end
end

function [q, p] = leapfrog(q, p, h, gm1, gm2, w)
[q, p] = drift(q, p, h/2, w);
p = p + h*force(q, gm1, gm2);
[q, p] = drift(q, p, h/2, w);
end

function [q, p] = yoshida4(q, p, h, gm1, gm2, w)
w1 = 1/(2 - 2^(1/3));
for c = [w1, 1 - 2*w1, w1]
    [q, p] = leapfrog(q, p, c*h, gm1, gm2, w);
end
end

%% 4. Runge-Kutta of order 4, for comparison
function [q, p] = rk4(q, p, h, gm1, gm2, w)
f = @(s) [s(4:6) + w*[s(2); -s(1); 0]; force(s(1:3), gm1, gm2) + w*[s(5); -s(4); 0]];
s = [q; p];
k1 = f(s);  k2 = f(s + h/2*k1);  k3 = f(s + h/2*k2);  k4 = f(s + h*k3);
s = s + h/6*(k1 + 2*k2 + 2*k3 + k4);
q = s(1:3);  p = s(4:6);
end
'''

# ============================================================================ moon tours
HOPPING_PY = '''# <<title>>
# Resonance hopping: flybys of <<moon>> that change the period of an orbit about <<planet>> without propellant.
from math import gcd
import numpy as np
import matplotlib.pyplot as plt

# 1. The planet and the moon
mu_planet = <<mu_p>>         # GM [km^3/s^2]
R_planet = <<R_p>>           # radius [km]
mu_moon = <<mu_m>>           # GM [km^3/s^2]
R_moon = <<R_m>>             # radius [km]
a_moon = <<a_m>>             # radius of its orbit [km]
v_moon = np.sqrt(mu_planet / a_moon)
T_moon = 2 * np.pi * np.sqrt(a_moon**3 / mu_planet)

# 2. The problem on the page
v_inf = <<vinf>>             # speed relative to the moon [km/s], which an unpowered flyby conserves
start = <<p0>> * 86400       # period of the first orbit [s]
target = <<p1>> * 86400      # target period [s]
lowest = <<alt>>             # minimum flyby altitude [km]


# 3. The pump angle, between v_inf and the velocity of the moon, determines the period
def pump_angle(period):
    a = (mu_planet * (period / (2 * np.pi))**2)**(1 / 3)
    v2 = mu_planet * (2 / a_moon - 1 / a)                    # speed^2 at the moon (vis-viva)
    c = (v2 - v_moon**2 - v_inf**2) / (2 * v_moon * v_inf)   # law of cosines
    return np.arccos(c) if v2 > 0 and abs(c) <= 1 else None


def orbit(pump):
    """Periapsis and apoapsis radius [km]."""
    v2 = v_moon**2 + v_inf**2 + 2 * v_moon * v_inf * np.cos(pump)
    a = 1 / (2 / a_moon - v2 / mu_planet)
    h = a_moon * (v_moon + v_inf * np.cos(pump))             # angular momentum
    e = np.sqrt(max(0, 1 - h**2 / (mu_planet * a)))
    return a * (1 - e), a * (1 + e)


# 4. The maximum turn angle of v_inf in one flyby, at the lowest altitude
turn_max = 2 * np.arcsin(1 / (1 + (R_moon + lowest) * v_inf**2 / mu_moon))

# 5. Resonant orbits n:m meet the moon again after n of its revolutions and m of the spacecraft
down = target < start
nodes = [dict(n=0, m=0, pump=pump_angle(start), period=start)]
for n in range(1, 9):
    for m in range(1, 9):
        period = n / m * T_moon
        if gcd(n, m) > 1 or (period >= start if down else period <= start):
            continue
        pump = pump_angle(period)
        if pump is not None and orbit(pump)[0] >= R_planet:
            nodes.append(dict(n=n, m=m, pump=pump, period=period))

# 6. The sequence of minimum duration in which no turn angle exceeds turn_max (Dijkstra's algorithm)
time, before, open_ = [0.0] + [np.inf] * (len(nodes) - 1), [None] * len(nodes), set(range(len(nodes)))
goal = None
while open_:
    i = min(open_, key=lambda k: time[k])
    open_.remove(i)
    if time[i] == np.inf:
        break
    if i > 0 and (nodes[i]["period"] <= 1.002 * target if down else nodes[i]["period"] >= 0.998 * target):  # 0.2 % for rounding
        goal = i
        break
    for j in open_:
        later = time[i] + nodes[j]["n"] * T_moon + 1e-3      # 1 ms per flyby: of two sequences with equal duration, the one with fewer flybys is chosen
        if abs(nodes[j]["pump"] - nodes[i]["pump"]) <= turn_max and later < time[j]:
            time[j], before[j] = later, i
chain = []
k = goal
while k is not None:
    chain.insert(0, k)
    k = before[k]

# 7. The result
print(f"largest_turn_deg = {np.degrees(turn_max):.4f}")
print(f"flybys = {max(len(chain) - 1, 0)}")
if chain:
    print(f"total_days = {time[goal] / 86400:.4f}")
for i, j in zip(chain[:-1], chain[1:]):
    turn = abs(nodes[j]["pump"] - nodes[i]["pump"])
    altitude = mu_moon / v_inf**2 * (1 / np.sin(turn / 2) - 1) - R_moon
    print(f"  {nodes[j]['n']}:{nodes[j]['m']}  period {nodes[j]['period'] / 86400:.3f} d, "
          f"turn {np.degrees(turn):.2f} deg, altitude {altitude:.0f} km")

# 8. The orbits with this v_inf form one contour of the Tisserand graph
curve = []
for p in np.linspace(0.001, np.pi - 0.001, 800):
    if v_moon**2 + v_inf**2 + 2 * v_moon * v_inf * np.cos(p) < 1.98 * mu_planet / a_moon:
        curve.append(orbit(p))
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(*(np.array(curve).T[::-1] / R_planet), color="0.6", label=f"v_inf = {v_inf} km/s")
points = np.array([orbit(nodes[k]["pump"]) for k in chain or [0]]) / R_planet
ax.plot(points[:, 1], points[:, 0], "o-", color="darkorange", label="the chain")
ax.set_xscale("log"), ax.set_xlabel("apoapsis [planet radii]"), ax.set_ylabel("periapsis [planet radii]"), ax.legend()
plt.show()
'''
HOPPING_M = '''%% <<title>>
% Resonance hopping: flybys of <<moon>> that change the period of an orbit about <<planet>> without propellant.
clear; close all

%% 1. The planet and the moon
mu_planet = <<mu_p>>;        % GM [km^3/s^2]
R_planet = <<R_p>>;          % radius [km]
mu_moon = <<mu_m>>;          % GM [km^3/s^2]
R_moon = <<R_m>>;            % radius [km]
a_moon = <<a_m>>;            % radius of its orbit [km]
v_moon = sqrt(mu_planet/a_moon);
T_moon = 2*pi*sqrt(a_moon^3/mu_planet);

%% 2. The problem on the page
v_inf = <<vinf>>;            % speed relative to the moon [km/s], which an unpowered flyby conserves
start = <<p0>>*86400;        % period of the first orbit [s]
target = <<p1>>*86400;       % target period [s]
lowest = <<alt>>;            % minimum flyby altitude [km]

%% 3. The pump angle, between v_inf and the velocity of the moon, determines the period
v2 = @(period) mu_planet*(2/a_moon - 1./(mu_planet*(period/(2*pi)).^2).^(1/3));       % speed^2 at the moon (vis-viva)
cosPump = @(period) (v2(period) - v_moon^2 - v_inf^2)/(2*v_moon*v_inf);               % law of cosines

%% 4. The maximum turn angle of v_inf in one flyby, at the lowest altitude
turn_max = 2*asin(1/(1 + (R_moon + lowest)*v_inf^2/mu_moon));

%% 5. Resonant orbits n:m meet the moon again after n of its revolutions and m of the spacecraft
down = target < start;
nodes = [0, 0, acos(cosPump(start)), start];       % n, m, pump angle, period
for n = 1:8
    for m = 1:8
        period = n/m*T_moon;
        if gcd(n, m) > 1 || (down && period >= start) || (~down && period <= start), continue, end
        c = cosPump(period);
        if v2(period) <= 0 || abs(c) > 1, continue, end
        if periapsis(acos(c), v_moon, v_inf, a_moon, mu_planet) >= R_planet
            nodes(end+1, :) = [n, m, acos(c), period]; %#ok<SAGROW>
        end
    end
end

%% 6. The sequence of minimum duration in which no turn angle exceeds turn_max (Dijkstra's algorithm)
N = size(nodes, 1);
time = [0; inf(N-1, 1)];  before = zeros(N, 1);  isOpen = true(N, 1);  goal = 0;
while any(isOpen)
    waiting = time;  waiting(~isOpen) = inf;
    [best, i] = min(waiting);
    if isinf(best), break, end
    isOpen(i) = false;
    if i > 1 && ((down && nodes(i, 4) <= 1.002*target) || (~down && nodes(i, 4) >= 0.998*target)), goal = i; break, end
    for j = find(isOpen)'
        t = time(i) + nodes(j, 1)*T_moon + 1e-3;       % 1 ms per flyby: of two sequences with equal duration, the one with fewer flybys is chosen
        if abs(nodes(j, 3) - nodes(i, 3)) <= turn_max && t < time(j), time(j) = t;  before(j) = i; end
    end
end
chain = [];  k = goal;
while k > 0, chain = [k, chain];  k = before(k); end %#ok<AGROW>

%% 7. The result
fprintf('largest_turn_deg = %.4f\\n', rad2deg(turn_max));
fprintf('flybys = %d\\n', max(numel(chain) - 1, 0));
if goal > 0, fprintf('total_days = %.4f\\n', time(goal)/86400); end
for q = 2:numel(chain)
    turn = abs(nodes(chain(q), 3) - nodes(chain(q-1), 3));
    altitude = mu_moon/v_inf^2*(1/sin(turn/2) - 1) - R_moon;
    fprintf('  %d:%d  period %.3f d, turn %.2f deg, altitude %.0f km\\n', nodes(chain(q), 1:2), nodes(chain(q), 4)/86400, rad2deg(turn), altitude);
end

%% 8. The orbits with this v_inf form one contour of the Tisserand graph
pump = linspace(0.001, pi - 0.001, 800);
pump = pump(v_moon^2 + v_inf^2 + 2*v_moon*v_inf*cos(pump) < 1.98*mu_planet/a_moon);
[rp, ra] = arrayfun(@(p) periapsis(p, v_moon, v_inf, a_moon, mu_planet), pump);
figure; semilogx(ra/R_planet, rp/R_planet, 'Color', [0.6 0.6 0.6]); hold on; grid on
if isempty(chain), chain = 1; end
[rp, ra] = arrayfun(@(p) periapsis(p, v_moon, v_inf, a_moon, mu_planet), nodes(chain, 3));
semilogx(ra/R_planet, rp/R_planet, 'o-', 'Color', [0.9 0.5 0])
xlabel('apoapsis [planet radii]'); ylabel('periapsis [planet radii]'); legend(sprintf('v_{inf} = %g km/s', v_inf), 'the chain')

%% Functions
function [rp, ra] = periapsis(pump, v_moon, v_inf, a_moon, mu)
% Periapsis and apoapsis radius [km] of the orbit with this pump angle
v2 = v_moon^2 + v_inf^2 + 2*v_moon*v_inf*cos(pump);
a = 1/(2/a_moon - v2/mu);
h = a_moon*(v_moon + v_inf*cos(pump));              % angular momentum
e = sqrt(max(0, 1 - h^2/(mu*a)));
rp = a*(1 - e);  ra = a*(1 + e);
end
'''

# ============================================================================ rockets
ROCKET_PY = '''# <<title>>
# Launch vehicles with sufficient payload capacity for the spacecraft
import numpy as np
import matplotlib.pyplot as plt

# 1. The payload
C3 = <<c3>>                # launch energy [km^2/s^2]: the square of the hyperbolic excess speed
dry_mass = <<dry>>         # spacecraft without propellant [kg]
dv = <<dv>>                # velocity change by its own propulsion [km/s]
Isp = <<isp>>              # specific impulse of its engine [s]

# 2. The rocket equation gives the mass at launch
g0 = 9.80665e-3            # [km/s^2]
launch_mass = dry_mass * np.exp(dv / (g0 * Isp))
print(f"launch_mass_kg = {launch_mass:.3f}")

# 3. Published payload of each launch vehicle [kg] against C3 [km^2/s^2]
rockets = {
<<rockets>>
}

# 4. Interpolation of each curve at the C3 of the mission
fig, ax = plt.subplots(figsize=(9, 6))
for name, (c3, mass) in rockets.items():
    ax.semilogy(c3, mass, label=name)
    payload = np.interp(C3, c3, mass, left=np.nan, right=np.nan)
    if payload >= launch_mass:
        print(f"  {name}: {payload:.0f} kg, margin {100 * (payload / launch_mass - 1):.0f} %")
    if name == "<<chosen>>":
        print(f"payload_kg = {payload:.3f}")
ax.plot(C3, launch_mass, "k*", markersize=14)
ax.set_xlabel("launch energy C3 [km$^2$/s$^2$]"), ax.set_ylabel("payload [kg]")
ax.legend(fontsize=8), ax.grid(True, which="both", alpha=0.3)
plt.show()
'''
ROCKET_M = '''%% <<title>>
% Launch vehicles with sufficient payload capacity for the spacecraft
clear; close all

%% 1. The payload
C3 = <<c3>>;               % launch energy [km^2/s^2]: the square of the hyperbolic excess speed
dry_mass = <<dry>>;        % spacecraft without propellant [kg]
dv = <<dv>>;               % velocity change by its own propulsion [km/s]
Isp = <<isp>>;             % specific impulse of its engine [s]

%% 2. The rocket equation gives the mass at launch
g0 = 9.80665e-3;           % [km/s^2]
launch_mass = dry_mass*exp(dv/(g0*Isp));
fprintf('launch_mass_kg = %.3f\\n', launch_mass);

%% 3. Published payload of each launch vehicle [kg] against C3 [km^2/s^2]
rockets = {
<<rockets>>
};

%% 4. Interpolation of each curve at the C3 of the mission
figure
for k = 1:size(rockets, 1)
    [name, c3, mass] = rockets{k, :};
    semilogy(c3, mass, 'DisplayName', name); hold on
    payload = interp1(c3, mass, C3);             % NaN outside the published range
    if payload >= launch_mass
        fprintf('  %s: %.0f kg, margin %.0f %%\\n', name, payload, 100*(payload/launch_mass - 1));
    end
    if strcmp(name, '<<chosen>>'), fprintf('payload_kg = %.3f\\n', payload); end
end
semilogy(C3, launch_mass, 'kp', 'MarkerSize', 14, 'MarkerFaceColor', 'k', 'DisplayName', 'this spacecraft')
grid on; legend('Location', 'northeastoutside'); xlabel('launch energy C3 [km^2/s^2]'); ylabel('payload [kg]')
'''

# ============================================================================ atlas
ATLAS_PY = '''# <<title>>
# The orbit of <<body>> about <<parent>>, with quantities derived from its size and mass.
import numpy as np
import matplotlib.pyplot as plt

mu_parent = <<mu_p>>       # GM of <<parent>> [km^3/s^2]
a, e = <<a>>, <<e>>        # semi-major axis [km] and eccentricity
i, Omega, omega = np.radians(<<angles>>)      # inclination, node and argument of periapsis
<<gm>>R = <<R>>                  # radius [km]
mu = mu_parent<<total>>          # <<why>>

period = 2 * np.pi * np.sqrt(a**3 / mu)
print(f"period_days = {period / 86400:.5f}")
<<surface>>

# speed along the orbit (vis-viva), and the orbit in space
nu = np.linspace(0, 2 * np.pi, 721)
r = a * (1 - e**2) / (1 + e * np.cos(nu))
speed = np.sqrt(mu * (2 / r - 1 / a))
print(f"fastest_km_s = {speed.max():.6f}")
print(f"slowest_km_s = {speed.min():.6f}")
u = nu + omega
x = r * (np.cos(Omega) * np.cos(u) - np.sin(Omega) * np.sin(u) * np.cos(i))
y = r * (np.sin(Omega) * np.cos(u) + np.cos(Omega) * np.sin(u) * np.cos(i))
z = r * np.sin(u) * np.sin(i)
fig = plt.figure(figsize=(12, 5.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.plot(x, y, z, color="darkorange"), ax.scatter(0, 0, 0, color="gold", s=60)
ax.set_xlabel("x [km]"), ax.set_ylabel("y [km]"), ax.set_zlabel("z [km]"), ax.set_aspect("equal")
ax = fig.add_subplot(1, 2, 2)
ax.plot(np.degrees(nu), speed)
ax.set_xlabel("true anomaly [deg]"), ax.set_ylabel("speed [km/s]"), ax.grid(alpha=0.3)
plt.show()
'''
ATLAS_M = '''%% <<title>>
% The orbit of <<body>> about <<parent>>, with quantities derived from its size and mass.
clear; close all
mu_parent = <<mu_p>>;      % GM of <<parent>> [km^3/s^2]
a = <<a>>;  e = <<e>>;     % semi-major axis [km] and eccentricity
angles = deg2rad(<<angles>>);  i = angles(1);  Omega = angles(2);  omega = angles(3);  % inclination, node, argument of periapsis
<<gm>>R = <<R>>;                 % radius [km]
mu = mu_parent<<total>>;         % <<why>>

period = 2*pi*sqrt(a^3/mu);
fprintf('period_days = %.5f\\n', period/86400);
<<surface>>

%% Speed along the orbit (vis-viva), and the orbit in space
nu = linspace(0, 2*pi, 721);
r = a*(1 - e^2)./(1 + e*cos(nu));
speed = sqrt(mu*(2./r - 1/a));
fprintf('fastest_km_s = %.6f\\nslowest_km_s = %.6f\\n', max(speed), min(speed));
u = nu + omega;
x = r.*(cos(Omega)*cos(u) - sin(Omega)*sin(u)*cos(i));
y = r.*(sin(Omega)*cos(u) + cos(Omega)*sin(u)*cos(i));
z = r.*sin(u)*sin(i);
figure
subplot(1, 2, 1); plot3(x, y, z, 'Color', [0.9 0.5 0]); hold on; plot3(0, 0, 0, 'y.', 'MarkerSize', 30)
axis equal; grid on; xlabel('x [km]'); ylabel('y [km]'); zlabel('z [km]')
subplot(1, 2, 2); plot(rad2deg(nu), speed); grid on; xlabel('true anomaly [deg]'); ylabel('speed [km/s]')
'''


ENDGAME_PY = '''# <<title>>
# Equation numbers: J. Guidance, Control, and Dynamics 33(2), 463-475
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

# <<outer>> (outer moon) and <<inner>> (inner moon): GM [km^3/s^2], orbit radius [km], speed [km/s],
# radius of the circular orbit about the moon [km]; Table A2 of the paper
outer = dict(mu=<<mu1>>, a=<<a1>>, v=<<v1>>, r=<<r1>>)
inner = dict(mu=<<mu2>>, a=<<a2>>, v=<<v2>>, r=<<r2>>)


def gamma(v, sign):
    """Gain of a manoeuvre; sign = +1: manoeuvre outside the moon's orbit, -1: inside."""
    return v * (v**3 + 3 * sign * v**2 - v - 7 * sign) / (v**3 + 3 * sign * v**2 + v - sign)


def one_moon(moon, v_hohmann, sign):
    """Manoeuvre close to the moon and leveraging, Eq. (16); then the manoeuvre without leveraging. In km/s."""
    vc = np.sqrt(moon["mu"] / moon["r"]) / moon["v"]                      # circular speed, in units of the moon's speed
    v_pi = lambda v: np.sqrt(v**2 + 2 * vc**2)                            # Eq. (1)
    v_bar = brentq(lambda v: gamma(v, sign) - v_pi(v), 1e-6, 0.41 if sign > 0 else 0.99, xtol=1e-14)    # Eq. (9)
    leveraging = quad(lambda v: v / gamma(v, sign), v_bar, v_hohmann, epsabs=1e-13)[0]                  # Eq. (12)
    return (v_pi(v_bar) - vc) * moon["v"], leveraging * moon["v"], (v_pi(v_hohmann) - vc) * moon["v"]


ratio = outer["a"] / inner["a"]
v_inner = np.sqrt(2 * ratio / (1 + ratio)) - 1                            # Eq. (15)
v_outer = 1 - np.sqrt(2 / ratio / (1 / ratio + 1))
escape, begin, direct1 = one_moon(outer, v_outer, -1)
capture, end, direct2 = one_moon(inner, v_inner, +1)
for name, value in dict(escape=escape, begin=begin, end=end, capture=capture, dv_min=escape + begin + end + capture, dv_max=direct1 + direct2).items():
    print(f"{name}_km_s = {value:.8f}")

import matplotlib.pyplot as plt
v = np.linspace(0.005, 0.4, 300)
plt.plot(v, gamma(v, +1) / v, label="burn outside the orbit of the moon")
plt.plot(v, gamma(v, -1) / v, label="burn inside")
plt.xlabel("v_inf / speed of the moon")
plt.ylabel("change of v_inf per unit of burn")
plt.legend()
plt.show()
'''

ENDGAME_M = '''%% <<title>>
% Equation numbers: J. Guidance, Control, and Dynamics 33(2), 463-475
% Save as a file and run it. Needs only MATLAB.

% <<outer>> (outer moon) and <<inner>> (inner moon): GM [km^3/s^2], orbit radius [km], speed [km/s],
% radius of the circular orbit about the moon [km]; Table A2 of the paper
outer = struct('mu', <<mu1>>, 'a', <<a1>>, 'v', <<v1>>, 'r', <<r1>>);
inner = struct('mu', <<mu2>>, 'a', <<a2>>, 'v', <<v2>>, 'r', <<r2>>);

ratio = outer.a/inner.a;
v_inner = sqrt(2*ratio/(1 + ratio)) - 1;                       % Eq. (15)
v_outer = 1 - sqrt(2/ratio/(1/ratio + 1));
[escape, begin1, direct1] = one_moon(outer, v_outer, -1);
[capture, end1, direct2] = one_moon(inner, v_inner, 1);
fprintf('escape_km_s = %.8f\\n', escape);
fprintf('begin_km_s = %.8f\\n', begin1);
fprintf('end_km_s = %.8f\\n', end1);
fprintf('capture_km_s = %.8f\\n', capture);
fprintf('dv_min_km_s = %.8f\\n', escape + begin1 + end1 + capture);
fprintf('dv_max_km_s = %.8f\\n', direct1 + direct2);

v = linspace(0.005, 0.4, 300);
plot(v, gain(v, 1)./v, v, gain(v, -1)./v);
xlabel('v_{inf} / speed of the moon');
ylabel('change of v_{inf} per unit of burn');
legend('burn outside the orbit of the moon', 'burn inside');

function g = gain(v, s)
% Gamma; s = 1: manoeuvre outside the moon's orbit, s = -1: inside
g = v.*(v.^3 + 3*s*v.^2 - v - 7*s)./(v.^3 + 3*s*v.^2 + v - s);
end

function [burn, leveraging, direct] = one_moon(moon, v_hohmann, s)
% Manoeuvre close to the moon and leveraging, Eq. (16); then the manoeuvre without leveraging. In km/s.
vc = sqrt(moon.mu/moon.r)/moon.v;                              % circular speed, in units of the moon's speed
v_pi = @(v) sqrt(v.^2 + 2*vc^2);                               % Eq. (1)
top = 0.99;
if s > 0
    top = 0.41;
end
v_bar = fzero(@(v) gain(v, s) - v_pi(v), [1e-6 top], optimset('TolX', 1e-14));          % Eq. (9)
leveraging = integral(@(v) v./gain(v, s), v_bar, v_hohmann, 'AbsTol', 1e-13, 'RelTol', 1e-12)*moon.v;    % Eq. (12)
burn = (v_pi(v_bar) - vc)*moon.v;
direct = (v_pi(v_hohmann) - vc)*moon.v;
end
'''

# ============================================================================ differential correction
CORRECT_PY = '''# <<title>>
# Periodic orbit of the three-body problem from an initial guess: Newton's method.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]: the period of the primaries is 2 pi


# 2. Equations of motion
<<model>>

# 3. Initial guess: the state x0, 0, z0, 0, vy0, 0 (perpendicular to the xz plane) and half the period
state = np.array(<<guess>>)
half = <<half>>
free = <<free>>            # the components of the initial state that are corrected; <<held>> is fixed and selects one orbit of the family
zero = <<zero>>            # y, vx<<and_vz>> must vanish at half the period


def miss(state, half):
    end, Phi = flow(state, half)
    speed = cr3bp(0, np.concatenate([end, np.eye(6).ravel()]))[:6]
    return end[zero], np.column_stack([Phi[np.ix_(zero, free)], speed[zero]])      # F and DF


# 4. Newton's method
errors, arcs, first = [], [], half
for k in range(<<steps>> + 1):
    F, DF = miss(state, half)
    errors.append(np.linalg.norm(F))
    arcs.append(flow(state, 2 * half, 300))
    print(f"iteration {k}: error {errors[-1]:.3e}, X = {[*state[free], half]}")
    if errors[-1] < 1e-11:
        break
    step = -np.linalg.solve(DF, F)
    for part in (1, 1/2, 1/4, 1/8):                      # step reduced if the full step increases the residual
        new = state.copy()
        new[free] += part * step[:-1]
        new_half = half + part * step[-1]
        if 0.4 * first < new_half < 2.5 * first and np.linalg.norm(miss(new, new_half)[0]) < errors[-1]:
            break
    state, half = new, new_half

# 5. The result
largest = np.abs(np.linalg.eigvals(flow(state, 2 * half)[1])).max()        # monodromy matrix
print(f"first_error = {errors[0]:.10f}")
print(f"iterations = {k}")
print(f"period_days = {2 * half * T_s / 86400:.8f}")
print(f"jacobi_constant = {jacobi(state):.10f}")
print(f"stability_index = {(largest + 1 / largest) / 2:.6f}")

# 6. Release of the fixed coordinate: the family is tangent to the null vector of DF
free = <<free_family>>
DF = miss(state, half)[1]
tangent = np.linalg.svd(DF)[2][-1]
print("tangent of the family, for the numbers", free, "of the start and T/2:", tangent)

fig = plt.figure(figsize=(12, 5))
ax = fig.add_subplot(121, <<proj>>)
for i, arc in enumerate(arcs):
    last = i == len(arcs) - 1
    ax.plot(*arc[:<<dim>>], color="darkorange" if last else "0.7", lw=2 if last else 0.9)
ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_aspect("equal")
ax = fig.add_subplot(122)
ax.semilogy(errors, "o-")
ax.set_xlabel("iteration"), ax.set_ylabel("error"), ax.grid(True)
plt.show()
'''
CORRECT_M = '''%% <<title>>
% Periodic orbit of the three-body problem from an initial guess: Newton's method.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]: the period of the primaries is 2 pi

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. Initial guess: the state x0, 0, z0, 0, vy0, 0 (perpendicular to the xz plane) and half the period
state = <<guess>>';
half = <<half>>;
free = <<free>>;           % the components of the initial state that are corrected; <<held>> is fixed and selects one orbit of the family
zero = <<zero>>;           % y, vx<<and_vz>> must vanish at half the period

%% 4. Newton's method
errors = [];  arcs = {};  first = half;
for k = 0:<<steps>>
    [F, DF] = miss(state, half, free, zero, mu);
    errors(end+1) = norm(F); %#ok<SAGROW>
    [~, ~, arcs{end+1}] = flow(state, 2*half, mu); %#ok<SAGROW>
    fprintf('iteration %d: error %.3e, X = %s\\n', k, errors(end), mat2str([state(free)', half], 10));
    if errors(end) < 1e-11, break, end
    step = -DF\\F;
    for part = [1, 1/2, 1/4, 1/8]                         % step reduced if the full step increases the residual
        new = state;
        new(free) = new(free) + part*step(1:end-1);
        new_half = half + part*step(end);
        if new_half > 0.4*first && new_half < 2.5*first && norm(miss(new, new_half, free, zero, mu)) < errors(end), break, end
    end
    state = new;  half = new_half;
end

%% 5. The result
[~, M] = flow(state, 2*half, mu);                         % monodromy matrix
largest = max(abs(eig(M)));
fprintf('first_error = %.10f\\n', errors(1));
fprintf('iterations = %d\\n', k);
fprintf('period_days = %.8f\\n', 2*half*T_s/86400);
fprintf('jacobi_constant = %.10f\\n', jacobi(state, mu));
fprintf('stability_index = %.6f\\n', (largest + 1/largest)/2);

%% 6. Release of the fixed coordinate: the family is tangent to the null vector of DF
free = <<free_family>>;
[~, DF] = miss(state, half, free, zero, mu);
tangent = null(DF);
fprintf('tangent of the family, for the numbers %s of the start and T/2: %s\\n', mat2str(free), mat2str(tangent', 8));

figure
subplot(1, 2, 1); hold on; axis equal; grid on
for i = 1:numel(arcs)
    if i < numel(arcs), color = [0.7 0.7 0.7]; else, color = [0.9 0.5 0]; end
    plot3(arcs{i}(1,:), arcs{i}(2,:), arcs{i}(3,:), 'Color', color)
end
xlabel('x'); ylabel('y'); zlabel('z')
<<view>>subplot(1, 2, 2)
semilogy(0:numel(errors)-1, errors, 'o-'); grid on
xlabel('iteration'); ylabel('error')

%% Functions
function [F, DF] = miss(state, half, free, zero, mu)
[stop, Phi] = flow(state, half, mu);
speed = cr3bp(0, [stop; reshape(eye(6), 36, 1)], mu);
F = stop(zero);
DF = [Phi(zero, free), speed(zero)];
end

<<model>>'''

# ============================================================================ frames and rotations
FRAMES_PY = '''# <<title>>
# Transformation between two frames as a product of elementary rotations (passive convention: the axes are rotated).
import numpy as np


def R1(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def R2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def R3(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


# 1. The angles [deg]
<<angles>>

# 2. The rotation matrix: the first rotation is the rightmost factor
C = <<product>>
print("C =\\n", C)

# 3. Components of a vector in the initial frame (<<old>>) and in the final frame (<<new>>)
r_old = np.array(<<vector>>)
r_new = C @ r_old
print(f"x_new = {r_new[0]:.9f}")
print(f"y_new = {r_new[1]:.9f}")
print(f"z_new = {r_new[2]:.9f}")
<<velocity>>
# 4. Two checks, and the inverse transformation
print(f"determinant = {np.linalg.det(C):.12f}")
print("C C^T - I:", np.abs(C @ C.T - np.eye(3)).max())
print("back again:", C.T @ r_new)

# 5. The equivalent rotation about a single axis
angle = np.arccos(np.clip((np.trace(C) - 1) / 2, -1, 1))
print(f"angle_deg = {np.degrees(angle):.8f}")
if 1e-6 < angle < np.pi - 1e-6:
    axis = np.array([C[1, 2] - C[2, 1], C[2, 0] - C[0, 2], C[0, 1] - C[1, 0]]) / (2 * np.sin(angle))
    print("axis:", axis, " C axis:", C @ axis)
    print("quaternion, scalar first:", np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis])
'''
FRAMES_VEL_PY = '''
# the new axes rotate about z, so that the velocity contains a second term
omega = <<rate>>                    # [rad/s]
v_old = np.array(<<vel>>)
v_new = C @ v_old - np.cross([0, 0, omega], r_new)
print(f"vx_new = {v_new[0]:.9f}")
print(f"vy_new = {v_new[1]:.9f}")
print(f"vz_new = {v_new[2]:.9f}")
'''
FRAMES_SYN_PY = '''
# translation of the origin to the barycentre, and conversion to the units of the three-body problem
mu, LU, TU = <<mu>>, <<lu>>, <<tu>>    # mass ratio, distance Earth to Moon [km], 1/omega [s]
x_syn = (r_new - [mu * LU, 0, 0]) / LU
v_syn = v_new * TU / LU
for name, value in zip(("x_syn", "y_syn", "z_syn", "vx_syn", "vy_syn", "vz_syn"), np.r_[x_syn, v_syn]):
    print(f"{name} = {value:.12f}")
'''
CIRCULAR_PY = '''# <<title>>
# Transformation from one circular three-body problem to another. The barycentre of the Earth and the Moon is the origin of the first
# frame and the second body of the second one.
import numpy as np

L1, T1 = <<l1>>, <<t1>>             # Earth-Moon: distance [km], 1/mean motion [s]
L2, T2 = <<l2>>, <<t2>>             # Sun-Earth
mu2 = <<mu2>>                       # Sun-Earth: (Earth + Moon) / (Sun + Earth + Moon)
theta = np.radians(<<theta>>)       # from the X-axis (away from the Sun) to the x-axis (Earth to Moon)

x = np.array(<<position>>)          # Earth-Moon units
xp = np.array(<<velocity>>)


def R3(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


# 1. Conversion to km and km/s, with all vectors relative to the common barycentre
r0, v0 = L1 * x, L1 / T1 * xp

# 2. The axes rotate by -theta, and theta increases at the rate n1 - n2
C = R3(-theta)
omega = np.array([0, 0, -(1 / T1 - 1 / T2)])
r1 = C @ r0
v1 = C @ v0 - np.cross(omega, r1)

# 3. The units and the origin of the second frame
X = r1 / L2 + [1 - mu2, 0, 0]
Xp = v1 * T2 / L2
for name, value in zip(("x_new", "y_new", "z_new", "vx_new", "vy_new", "vz_new"), np.r_[X, Xp]):
    print(f"{name} = {value:.12f}")

# 4. The inverse transformation
r1, v1 = L2 * (X - [1 - mu2, 0, 0]), L2 / T2 * Xp
r0, v0 = C.T @ r1, C.T @ (v1 + np.cross(omega, r1))
print("back again:", r0 / L1, v0 * T1 / L1)
'''
SYNODIC_PY = '''# <<title>>
# State of a spacecraft on <<date>>. The states of the bodies are taken from the JPL ephemeris DE440.
import numpy as np


def axes(R, V, A):
    """Synodic axes from position, velocity and acceleration of the second body relative to the first."""
    L, h = np.linalg.norm(R), np.cross(R, V)
    x, z = R / L, h / np.linalg.norm(h)
    C = np.array([x, np.cross(z, x), z])                             # rows: the new axes
    omega = np.array([L * (A @ z) / np.linalg.norm(h), 0, np.linalg.norm(h) / L**2])
    return C, omega, L, V @ x                                        # the last value is the time derivative of the distance


<<steps>>
for name, value in zip(("x_new", "y_new", "z_new", "vx_new", "vy_new", "vz_new"), new):
    print(f"{name} = {value:.12f}")
'''
SYNODIC_OUT_PY = '''# Out of the frame <<name>>, to <<axes>> axes with the <<centre>> at the origin
R = np.array(<<R>>)       # second body relative to the first [km]
V = np.array(<<V>>)       # [km/s]
A = np.array(<<A>>)       # [km/s^2]
b1 = np.array(<<first>>)  # first body relative to the origin [km, km/s]
mu = <<mu>>
state = np.array(<<state>>)      # LU, LU/TU
C, w, L, Ldot = axes(R, V, A)
q = L * state[:3]                                    # from LU to km
qdot = w[2] * L * state[3:] + Ldot * state[:3]       # product rule: the unit of length changes with time
rho = C.T @ q                                        # inverse rotation by the transpose
rhodot = C.T @ (qdot + np.cross(w, q))               # with the velocity due to the rotation of the axes
r = rho + mu * R + b1[:3]                            # from the barycentre, at b1 + mu R, to the new origin
v = rhodot + mu * V + b1[3:]
new = np.r_[r, v]
'''
SYNODIC_START_PY = '''# The state in <<axes>> axes with the <<centre>> at the origin [km, km/s]
state = np.array(<<state>>)
r, v = state[:3], state[3:]
'''
SYNODIC_IN_PY = '''
# Into the frame <<name>>
R = np.array(<<R>>)       # second body relative to the first [km]
V = np.array(<<V>>)       # [km/s]
A = np.array(<<A>>)       # [km/s^2]
b1 = np.array(<<first>>)  # first body relative to the origin [km, km/s]
mu = <<mu>>
C, w, L, Ldot = axes(R, V, A)
rho = r - b1[:3] - mu * R                            # from the barycentre, at b1 + mu R
rhodot = v - b1[3:] - mu * V
q = C @ rho                                          # components along the synodic axes
qdot = C @ rhodot - np.cross(w, q)                   # minus the velocity due to the rotation of the axes
x = q / L                                            # from km to LU
xp = (qdot - Ldot * x) / (w[2] * L)                  # quotient rule, and TU = 1 / w[2]
new = np.r_[x, xp]               # LU, LU/TU
'''
SYNODIC_INERTIAL_PY = '''
# The new origin, the <<name>>, relative to the old one [km, km/s], and the rotation between equator and ecliptic
s = np.array(<<first>>)
a = np.radians(<<angle>>)
C = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
new = np.r_[C @ (r - s[:3]), C @ (v - s[3:])]
'''
FRAMES_SYN_M = '''
% translation of the origin to the barycentre, and conversion to the units of the three-body problem
mu = <<mu>>;  LU = <<lu>>;  TU = <<tu>>;    % mass ratio, distance Earth to Moon [km], 1/omega [s]
x_syn = (r_new - [mu*LU; 0; 0])/LU;
v_syn = v_new*TU/LU;
fprintf('x_syn = %.12f\\ny_syn = %.12f\\nz_syn = %.12f\\n', x_syn);
fprintf('vx_syn = %.12f\\nvy_syn = %.12f\\nvz_syn = %.12f\\n', v_syn);
'''
CIRCULAR_M = '''%% <<title>>
% Transformation from one circular three-body problem to another. The barycentre of the Earth and the Moon is the origin of the first
% frame and the second body of the second one.
clear
L1 = <<l1>>;  T1 = <<t1>>;          % Earth-Moon: distance [km], 1/mean motion [s]
L2 = <<l2>>;  T2 = <<t2>>;          % Sun-Earth
mu2 = <<mu2>>;                      % Sun-Earth: (Earth + Moon) / (Sun + Earth + Moon)
theta = deg2rad(<<theta>>);         % from the X-axis (away from the Sun) to the x-axis (Earth to Moon)

x = <<position>>';                  % Earth-Moon units
xp = <<velocity>>';
R3 = @(a) [cos(a) sin(a) 0; -sin(a) cos(a) 0; 0 0 1];

%% 1. Conversion to km and km/s, with all vectors relative to the common barycentre
r0 = L1*x;
v0 = L1/T1*xp;

%% 2. The axes rotate by -theta, and theta increases at the rate n1 - n2
C = R3(-theta);
omega = [0; 0; -(1/T1 - 1/T2)];
r1 = C*r0;
v1 = C*v0 - cross(omega, r1);

%% 3. The units and the origin of the second frame
X = r1/L2 + [1 - mu2; 0; 0];
Xp = v1*T2/L2;
fprintf('x_new = %.12f\\ny_new = %.12f\\nz_new = %.12f\\n', X);
fprintf('vx_new = %.12f\\nvy_new = %.12f\\nvz_new = %.12f\\n', Xp);

%% 4. The inverse transformation
r1 = L2*(X - [1 - mu2; 0; 0]);
v1 = L2/T2*Xp;
disp('back again:'), disp([(C'*r1/L1)', (C'*(v1 + cross(omega, r1))*T1/L1)'])
'''
SYNODIC_M = '''%% <<title>>
% State of a spacecraft on <<date>>. The states of the bodies are taken from the JPL ephemeris DE440.
clear

<<steps>>
fprintf('x_new = %.12f\\ny_new = %.12f\\nz_new = %.12f\\n', new(1:3));
fprintf('vx_new = %.12f\\nvy_new = %.12f\\nvz_new = %.12f\\n', new(4:6));

function [C, omega, L, Ldot] = axes_of(R, V, A)
% Synodic axes from position, velocity and acceleration of the second body relative to the first
L = norm(R);  h = cross(R, V);
x = R/L;  z = h/norm(h);
C = [x'; cross(z, x)'; z'];                                 % rows: the new axes
omega = [L*dot(A, z)/norm(h); 0; norm(h)/L^2];
Ldot = dot(V, x);                                           % rate of the distance
end
'''
SYNODIC_OUT_M = '''%% Out of the frame <<name>>, to <<axes>> axes with the <<centre>> at the origin
R = <<R>>';       % second body relative to the first [km]
V = <<V>>';       % [km/s]
A = <<A>>';       % [km/s^2]
b1 = <<first>>';  % first body relative to the origin [km, km/s]
mu = <<mu>>;
state = <<state>>';      % LU, LU/TU
[C, w, L, Ldot] = axes_of(R, V, A);
q = L*state(1:3);                              % from LU to km
qdot = w(3)*L*state(4:6) + Ldot*state(1:3);    % product rule: the unit of length changes with time
rho = C'*q;                                    % inverse rotation by the transpose
rhodot = C'*(qdot + cross(w, q));              % with the velocity due to the rotation of the axes
r = rho + mu*R + b1(1:3);                      % from the barycentre, at b1 + mu R, to the new origin
v = rhodot + mu*V + b1(4:6);
new = [r; v];
'''
SYNODIC_START_M = '''%% The state in <<axes>> axes with the <<centre>> at the origin [km, km/s]
state = <<state>>';
r = state(1:3);  v = state(4:6);
'''
SYNODIC_IN_M = '''
%% Into the frame <<name>>
R = <<R>>';       % second body relative to the first [km]
V = <<V>>';       % [km/s]
A = <<A>>';       % [km/s^2]
b1 = <<first>>';  % first body relative to the origin [km, km/s]
mu = <<mu>>;
[C, w, L, Ldot] = axes_of(R, V, A);
rho = r - b1(1:3) - mu*R;                      % from the barycentre, at b1 + mu R
rhodot = v - b1(4:6) - mu*V;
q = C*rho;                                     % components along the synodic axes
qdot = C*rhodot - cross(w, q);                 % minus the velocity due to the rotation of the axes
x = q/L;                                       % from km to LU
xp = (qdot - Ldot*x)/(w(3)*L);                 % quotient rule, and TU = 1/w(3)
new = [x; xp];           % LU, LU/TU
'''
SYNODIC_INERTIAL_M = '''
%% The new origin, the <<name>>, relative to the old one [km, km/s], and the rotation between equator and ecliptic
s = <<first>>';
a = deg2rad(<<angle>>);
C = [1 0 0; 0 cos(a) sin(a); 0 -sin(a) cos(a)];
new = [C*(r - s(1:3)); C*(v - s(4:6))];
'''
FRAMES_M = '''%% <<title>>
% Transformation between two frames as a product of elementary rotations (passive convention: the axes are rotated).
clear

R1 = @(a) [1 0 0; 0 cos(a) sin(a); 0 -sin(a) cos(a)];
R2 = @(a) [cos(a) 0 -sin(a); 0 1 0; sin(a) 0 cos(a)];
R3 = @(a) [cos(a) sin(a) 0; -sin(a) cos(a) 0; 0 0 1];

%% 1. The angles [deg]
<<angles>>

%% 2. The rotation matrix: the first rotation is the rightmost factor
C = <<product>>;
disp(C)

%% 3. Components of a vector in the initial frame (<<old>>) and in the final frame (<<new>>)
r_old = <<vector>>';
r_new = C*r_old;
fprintf('x_new = %.9f\\n', r_new(1));
fprintf('y_new = %.9f\\n', r_new(2));
fprintf('z_new = %.9f\\n', r_new(3));
<<velocity>>
%% 4. Two checks, and the inverse transformation
fprintf('determinant = %.12f\\n', det(C));
fprintf('C C^T - I: %.1e\\n', max(max(abs(C*C' - eye(3)))));
disp(C'*r_new)

%% 5. The equivalent rotation about a single axis
angle = acos(max(-1, min(1, (trace(C) - 1)/2)));
fprintf('angle_deg = %.8f\\n', rad2deg(angle));
if angle > 1e-6 && angle < pi - 1e-6
    axis_ = [C(2,3) - C(3,2); C(3,1) - C(1,3); C(1,2) - C(2,1)]/(2*sin(angle));
    quaternion_ = [cos(angle/2); sin(angle/2)*axis_];
    disp('axis:'), disp(axis_'), disp('quaternion, scalar first:'), disp(quaternion_')
end
'''
FRAMES_VEL_M = '''
% the new axes rotate about z, so that the velocity contains a second term
omega = <<rate>>;                   % [rad/s]
v_old = <<vel>>';
v_new = C*v_old - cross([0; 0; omega], r_new);
fprintf('vx_new = %.9f\\n', v_new(1));
fprintf('vy_new = %.9f\\n', v_new(2));
fprintf('vz_new = %.9f\\n', v_new(3));
'''

# ============================================================================ multiple shooting
SHOOT_PY = '''# <<title>>
# Periodic orbit by multiple shooting: the final state of every arc must coincide with the initial state of the next one.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]: the period of the primaries is 2 pi


# 2. Equations of motion
<<model>>

# 3. Initial guess: the initial state of every arc, and the period
X = np.array(<<X>>)
T = <<T>>
n = len(X)


def gaps(X, T):
    """F: final state of arc i minus initial state of arc i + 1. DF: derivative of F with respect to the initial states and T."""
    F, DF = np.zeros((n, 6)), np.zeros((6 * n, 6 * n + 1))
    for i in range(n):
        end, Phi = flow(X[i], T / n)
        k = (i + 1) % n                                             # the last arc ends at the first initial state
        F[i] = end - X[k]
        DF[6*i:6*i+6, 6*i:6*i+6] += Phi
        DF[6*i:6*i+6, 6*k:6*k+6] -= np.eye(6)
        DF[6*i:6*i+6, -1] = cr3bp(0, np.concatenate([end, np.eye(6).ravel()]))[:6] / n
    return F.ravel(), DF


# 4. Newton's method. There is one more unknown than equations, and at the solution one equation depends on the others
#    (the Jacobi constant is conserved along an arc): correction of minimum norm by least squares.
errors = []
F, DF = gaps(X, T)
for k in range(16):
    errors.append(np.linalg.norm(F))
    print(f"iteration {k}: size of the gaps {errors[-1]:.3e}, T = {T:.10f}")
    if k == 0:
        first = [flow(x, T / n, 100) for x in X]
    if errors[-1] < 1e-9:
        break
    step = -np.linalg.lstsq(DF, F, rcond=1e-10)[0]
    part = 1.0
    while part > 1e-3:                                              # step reduced if the full step increases the residual
        X_new, T_new = X + part * step[:-1].reshape(n, 6), T + part * step[-1]
        F, DF = gaps(X_new, T_new)
        if np.linalg.norm(F) < errors[-1]:
            break
        part /= 2
    X, T = X_new, T_new

# 5. The result
print(f"first_error = {errors[0]:.10f}")
print(f"iterations = {len(errors) - 1}")
print(f"period_days = {T * T_s / 86400:.8f}")
print(f"jacobi_constant = {jacobi(X[0]):.10f}")

ax = plt.figure(figsize=(8, 7)).add_subplot(projection="3d")
for i in range(n):
    ax.plot(*first[i][:3], "--", color=f"C{i}", lw=1)
    ax.plot(*flow(X[i], T / n, 100)[:3], color=f"C{i}", lw=2)
ax.scatter(1 - mu, 0, 0, color="gray", s=60)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("Dashed: the guess. Solid: the orbit")
plt.show()
'''
SHOOT_M = '''%% <<title>>
% Periodic orbit by multiple shooting: the final state of every arc must coincide with the initial state of the next one.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]: the period of the primaries is 2 pi

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. The guess: the state at the start of every arc (columns of X), and the period
X = <<X>>';
T = <<T>>;
n = size(X, 2);

%% 4. Newton's method. There is one more unknown than equations, and at the solution one equation depends on the others
%  (the Jacobi constant is conserved along an arc): correction of minimum norm by least squares.
errors = [];
[F, DF, first] = gaps(X, T, mu);  arcs = first;
for k = 0:15
    errors(end+1) = norm(F); %#ok<SAGROW>
    fprintf('iteration %d: size of the gaps %.3e, T = %.10f\\n', k, errors(end), T);
    if errors(end) < 1e-9, break, end
    step = -pinv(DF, 1e-10*norm(DF))*F;
    part = 1;
    while part > 1e-3                                     % step reduced if the full step increases the residual
        X_new = X + part*reshape(step(1:end-1), 6, n);  T_new = T + part*step(end);
        [F, DF, arcs] = gaps(X_new, T_new, mu);
        if norm(F) < errors(end), break, end
        part = part/2;
    end
    X = X_new;  T = T_new;
end

%% 5. The result
fprintf('first_error = %.10f\\n', errors(1));
fprintf('iterations = %d\\n', numel(errors) - 1);
fprintf('period_days = %.8f\\n', T*T_s/86400);
fprintf('jacobi_constant = %.10f\\n', jacobi(X(:, 1), mu));

figure; hold on; grid on; axis equal; colors = lines(n);
for i = 1:n
    plot3(first{i}(1, :), first{i}(2, :), first{i}(3, :), '--', 'Color', colors(i, :));
    plot3(arcs{i}(1, :), arcs{i}(2, :), arcs{i}(3, :), 'Color', colors(i, :), 'LineWidth', 2);
end
plot3(1 - mu, 0, 0, 'ko', 'MarkerFaceColor', [0.6 0.6 0.6]);
view(35, 25); xlabel('x'); ylabel('y'); zlabel('z'); title('Dashed: the guess. Solid: the orbit');

%% Functions
function [F, DF, arcs] = gaps(X, T, mu)
% F: final state of arc i minus initial state of arc i + 1. DF: derivative of F with respect to the initial states and T
n = size(X, 2);  F = zeros(6*n, 1);  DF = zeros(6*n, 6*n + 1);  arcs = cell(1, n);
for i = 1:n
    [s, Phi, arcs{i}] = flow(X(:, i), T/n, mu);
    k = mod(i, n) + 1;                                    % the last arc ends at the first initial state
    row = 6*i-5:6*i;  col = 6*k-5:6*k;
    F(row) = s - X(:, k);
    DF(row, row) = DF(row, row) + Phi;
    DF(row, col) = DF(row, col) - eye(6);
    f = cr3bp(0, [s; reshape(eye(6), 36, 1)], mu);
    DF(row, end) = f(1:6)/n;
end
end

<<model>>'''

# ============================================================================ quasi-periodic orbits
TORUS_PY = '''# <<title>>
# The torus of quasi-periodic orbits around a periodic orbit: an invariant curve u(theta) of the map over one revolution.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]: the period of the primaries is 2 pi


# 2. Equations of motion
<<model>>

def rates(X):
    """Rates of many states at once, and their derivatives with respect to the states."""
    r, v = X[:, :3], X[:, 3:]
    d1, d2 = r + [mu, 0, 0], r - [1 - mu, 0, 0]
    r1, r2 = np.linalg.norm(d1, axis=1)[:, None], np.linalg.norm(d2, axis=1)[:, None]
    a = np.column_stack([r[:, 0] + 2 * v[:, 1], r[:, 1] - 2 * v[:, 0], 0 * r[:, 2]]) - (1 - mu) * d1 / r1**3 - mu * d2 / r2**3
    A = np.zeros((len(X), 6, 6))
    A[:, :3, 3:], A[:, 3, 4], A[:, 4, 3], A[:, 3, 0], A[:, 4, 1] = np.eye(3), 2, -2, 1, 1
    for m, d, q in ((1 - mu, d1, r1), (mu, d2, r2)):
        A[:, 3:, :3] += -m * np.eye(3) / q[:, :, None]**3 + 3 * m * d[:, :, None] * d[:, None, :] / q[:, :, None]**5
    return np.hstack([v, a]), A


def fly(X, time):
    """Final state and matrix Phi of many states, all propagated for the same time."""
    n = len(X)

    def f(t, y):
        s, Phi = y[:6 * n].reshape(n, 6), y[6 * n:].reshape(n, 6, 6)
        ds, A = rates(s)
        return np.concatenate([ds.ravel(), (A @ Phi).ravel()])
    y = solve_ivp(f, (0, time), np.concatenate([X.ravel(), np.tile(np.eye(6), (n, 1, 1)).ravel()]), method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1]
    return y[:6 * n].reshape(n, 6), y[6 * n:].reshape(n, 6, 6)


# 3. The periodic orbit and the linearised motion about it: a multiplier exp(i alpha) of the monodromy matrix, and its eigenvector w
x0 = np.array(<<x0>>)
T0 = <<T0>>
C0 = jacobi(x0)
lam, W = np.linalg.eig(flow(x0, T0)[1])
which = np.argmin(abs(lam - np.exp(1j * <<alpha>>)))
alpha, w = np.angle(lam[which]), W[:, which]

# 4. The curves of the linearised motion at the start of <<M>> arcs of the revolution, with <<N>> points each
N, M = <<N>>, <<M>>
theta = 2 * np.pi * np.arange(N) / N
U, x, d = np.zeros((M, N, 6)), x0, w
for j in range(M):
    U[j] = x + np.real(np.outer(np.exp(1j * theta), d))
    x, Phi = flow(x, T0 / M)
    d = Phi @ d


def spread(u):
    """Root mean square distance from the mean point of the curve."""
    return np.sqrt(np.mean(np.sum((u[:, :3] - u[:, :3].mean(0))**2, axis=1)))


# 5. Shift of a curve by the angle rho, by means of its Fourier series: u(theta + rho) = Q u(theta)
k = np.arange(-(N // 2), N // 2 + 1)
angle = theta[:, None, None] - theta[None, :, None]
turn = lambda rho: np.cos(k * (angle + rho)).sum(-1) / N             # Q
turn_rate = lambda rho: -(k * np.sin(k * (angle + rho))).sum(-1) / N  # dQ/drho, and for rho = 0 the derivative along the curve

# 6. Newton's method, for a torus whose size is increased in <<steps>> steps
T, rho, size = T0, alpha, <<size_km>> / L_km
for s in size * np.arange(1, <<steps>> + 1) / <<steps>>:
    middle = U.mean(1, keepdims=True)
    U = middle + (U - middle) * s / spread(U[0])
    start, along_curve, along_flight = U[0].copy(), turn_rate(0) @ U[0], rates(U[0])[0]
    for iteration in range(15):
        end, Phi = fly(U.reshape(-1, 6), T / M)
        speed, Phi = rates(end)[0].reshape(M, N, 6) / M, Phi.reshape(M, N, 6, 6)
        gap = end.reshape(M, N, 6) - np.concatenate([U[1:], [turn(rho) @ U[0]]])     # the final states of each arc lie on the next curve
        largest = abs(gap).max()
        print(f"size {s * L_km:9.1f} km, iteration {iteration}: largest gap {largest * L_km:.3e} km")
        if largest < 1e-10:
            break
        # the corrections of the other curves follow from that of the first one: dU[j+1] = Phi[j] dU[j] + speed[j] dT + gap[j]
        A, b, c = np.tile(np.eye(6), (N, 1, 1)), np.zeros((N, 6)), np.zeros((N, 6))
        for j in range(M):
            A = Phi[j] @ A
            b = np.einsum("nij,nj->ni", Phi[j], b) + speed[j]
            c = np.einsum("nij,nj->ni", Phi[j], c) + gap[j]
        J = np.zeros((6 * N + 4, 6 * N + 2))
        for i in range(N):
            J[6*i:6*i+6, 6*i:6*i+6] = A[i]
        J[:6*N, :6*N] -= np.kron(turn(rho), np.eye(6))
        J[:6*N, -2], J[:6*N, -1] = b.ravel(), -(turn_rate(rho) @ U[0]).ravel()
        # four conditions: size, Jacobi constant, no shift along the curve, no shift along the trajectory
        r = U[0][:, :3] - U[0][:, :3].mean(0)
        J[6*N, :6*N] = np.hstack([2 * r / N, 0 * r]).ravel()
        f = rates(U[0])[0]                                            # gradient of C from the equations of motion
        J[6*N+1, :6*N] = np.column_stack([2 * f[:, 3] - 4 * U[0][:, 4], 2 * f[:, 4] + 4 * U[0][:, 3], 2 * f[:, 5], -2 * U[0][:, 3:]]).ravel() / N
        J[6*N+2, :6*N], J[6*N+3, :6*N] = along_curve.ravel() / N, along_flight.ravel() / N
        miss = [spread(U[0])**2 - s**2, np.mean([jacobi(u) for u in U[0]]) - C0, np.sum((U[0] - start) * along_curve) / N, np.sum((U[0] - start) * along_flight) / N]
        step = np.linalg.lstsq(J, -np.concatenate([c.ravel(), miss]), rcond=1e-13)[0]
        dU = step[:-2].reshape(N, 6)
        for j in range(M):
            U[j] += dU
            dU = np.einsum("nij,nj->ni", Phi[j], dU) + speed[j] * step[-2] + gap[j]
        T, rho = T + step[-2], rho + step[-1]

# 7. The result
print(f"revolution_days = {T * T_s / 86400:.8f}")
print(f"periodic_orbit_days = {T0 * T_s / 86400:.8f}")
print(f"alpha_deg = {np.degrees(alpha):.6f}")
print(f"rho_deg = {np.degrees(rho):.6f}")
print(f"size_km = {np.linalg.norm(U[0][:, :3] - U[0][:, :3].mean(0), axis=1).max() * L_km:.4f}")

# 8. The torus, and one orbit on it: the angle increases by rho in every revolution
ax = plt.figure(figsize=(9, 8)).add_subplot(projection="3d")
for j in range(M):
    ring = np.vstack([U[j], U[j][:1]])
    ax.plot(*ring[:, :3].T, color="C0", lw=1)
for rev in range(12):
    for j in range(M):
        series = np.exp(-1j * np.outer(k, theta)) @ U[j] / N
        ax.plot(*flow(np.real(np.exp(1j * k * rev * rho) @ series), T / M, 25)[:3], color="C1", lw=0.8)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("A quasi-periodic orbit on its torus")
plt.show()
'''
TORUS_M = '''%% <<title>>
% The torus of quasi-periodic orbits around a periodic orbit: an invariant curve u(theta) of the map over one revolution.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]: the period of the primaries is 2 pi

%% 2. The equations of motion are in the functions cr3bp and rates at the end of the file

%% 3. The periodic orbit and the linearised motion about it: a multiplier exp(i alpha) of the monodromy matrix, and its eigenvector w
x0 = <<x0>>';
T0 = <<T0>>;
C0 = jacobi(x0, mu);
[~, monodromy] = flow(x0, T0, mu);
[W, lam] = eig(monodromy, 'vector');
[~, which] = min(abs(lam - exp(1i*<<alpha>>)));
alpha = angle(lam(which));  w = W(:, which);

%% 4. The curves of the linearised motion at the start of <<M>> arcs of the revolution, with <<N>> points each (columns)
N = <<N>>;  M = <<M>>;
theta = 2*pi*(0:N-1)/N;
U = zeros(6, N, M);  x = x0;  d = w;
for j = 1:M
    U(:, :, j) = x + real(d*exp(1i*theta));
    [x, Phi] = flow(x, T0/M, mu);
    d = Phi*d;
end

%% 5. Shift of a curve by the angle rho, by means of its Fourier series: u(theta + rho) = u(theta) Q'
k = reshape(-(N-1)/2:(N-1)/2, 1, 1, N);
angles = theta' - theta;
turn = @(rho) sum(cos(k.*(angles + rho)), 3)/N;           % Q
turn_rate = @(rho) -sum(k.*sin(k.*(angles + rho)), 3)/N;  % dQ/drho, and for rho = 0 the derivative along the curve

%% 6. Newton's method, for a torus whose size is increased in <<steps>> steps
T = T0;  rho = alpha;  target = <<size_km>>/L_km;
for s = target*(1:<<steps>>)/<<steps>>
    middle = mean(U, 2);
    U = middle + (U - middle)*s/spread(U(:, :, 1));
    start = U(:, :, 1);  along_curve = start*turn_rate(0)';  along_flight = rates(start, mu);
    for iteration = 0:14
        [last, Phi] = fly(reshape(U, 6, N*M), T/M, mu);
        speed = reshape(rates(last, mu), 6, N, M)/M;  Phi = reshape(Phi, 6, 6, N, M);
        next = cat(3, U(:, :, 2:M), U(:, :, 1)*turn(rho)');
        gap = reshape(last, 6, N, M) - next;              % the final states of each arc lie on the next curve
        largest = max(abs(gap(:)));
        fprintf('size %9.1f km, iteration %d: largest gap %.3e km\\n', s*L_km, iteration, largest*L_km);
        if largest < 1e-10, break, end
        % the corrections of the other curves follow from that of the first one: dU(j+1) = Phi(j) dU(j) + speed(j) dT + gap(j)
        J = zeros(6*N + 4, 6*N + 2);  c = zeros(6, N);
        for i = 1:N
            A = eye(6);  b = zeros(6, 1);
            for j = 1:M
                A = Phi(:, :, i, j)*A;
                b = Phi(:, :, i, j)*b + speed(:, i, j);
                c(:, i) = Phi(:, :, i, j)*c(:, i) + gap(:, i, j);
            end
            row = 6*i-5:6*i;
            J(row, row) = A;  J(row, end-1) = b;
        end
        J(1:6*N, 1:6*N) = J(1:6*N, 1:6*N) - kron(turn(rho), eye(6));
        J(1:6*N, end) = -reshape(U(:, :, 1)*turn_rate(rho)', [], 1);
        % four conditions: size, Jacobi constant, no shift along the curve, no shift along the trajectory
        u = U(:, :, 1);  r = u(1:3, :) - mean(u(1:3, :), 2);  f = rates(u, mu);
        J(6*N+1, 1:6*N) = reshape([2*r/N; 0*r], 1, []);
        J(6*N+2, 1:6*N) = reshape([2*f(4, :) - 4*u(5, :); 2*f(5, :) + 4*u(4, :); 2*f(6, :); -2*u(4:6, :)], 1, [])/N;   % gradient of C
        J(6*N+3, 1:6*N) = along_curve(:)'/N;
        J(6*N+4, 1:6*N) = along_flight(:)'/N;
        C = mean(arrayfun(@(i) jacobi(u(:, i), mu), 1:N));
        miss = [spread(u)^2 - s^2; C - C0; sum((u - start).*along_curve, 'all')/N; sum((u - start).*along_flight, 'all')/N];
        step = -pinv(J, 1e-13*norm(J))*[c(:); miss];
        dU = reshape(step(1:6*N), 6, N);
        for j = 1:M
            U(:, :, j) = U(:, :, j) + dU;
            dU = reshape(pagemtimes(Phi(:, :, :, j), reshape(dU, 6, 1, N)), 6, N) + speed(:, :, j)*step(end-1) + gap(:, :, j);
        end
        T = T + step(end-1);  rho = rho + step(end);
    end
end

%% 7. The result
u = U(1:3, :, 1);
fprintf('revolution_days = %.8f\\n', T*T_s/86400);
fprintf('periodic_orbit_days = %.8f\\n', T0*T_s/86400);
fprintf('alpha_deg = %.6f\\n', rad2deg(alpha));
fprintf('rho_deg = %.6f\\n', rad2deg(rho));
fprintf('size_km = %.4f\\n', max(vecnorm(u - mean(u, 2)))*L_km);

%% 8. The torus, and one orbit on it: the angle increases by rho in every revolution
figure; hold on; grid on; axis equal
for j = 1:M
    ring = U(1:3, [1:N 1], j);
    plot3(ring(1, :), ring(2, :), ring(3, :), 'Color', [0 0.45 0.74]);
end
for rev = 0:11
    Q = turn(rev*rho);
    for j = 1:M
        [~, ~, path] = flow(U(:, :, j)*Q(1, :)', T/M, mu);
        plot3(path(1, :), path(2, :), path(3, :), 'Color', [0.85 0.33 0.1]);
    end
end
view(35, 25); xlabel('x'); ylabel('y'); zlabel('z'); title('A quasi-periodic orbit on its torus');

%% Functions
function s = spread(u)
% Root mean square distance from the mean point of the curve
r = u(1:3, :) - mean(u(1:3, :), 2);
s = sqrt(mean(sum(r.^2, 1)));
end

function [f, A] = rates(X, mu)
% Rates of many states at once (columns), and their derivatives with respect to the states
n = size(X, 2);  r = X(1:3, :);  v = X(4:6, :);
d1 = r + [mu; 0; 0];  d2 = r - [1 - mu; 0; 0];  r1 = vecnorm(d1);  r2 = vecnorm(d2);
f = [v; [r(1, :) + 2*v(2, :); r(2, :) - 2*v(1, :); zeros(1, n)] - (1 - mu)*d1./r1.^3 - mu*d2./r2.^3];
if nargout < 2, return, end
A = repmat([zeros(3), eye(3); diag([1 1 0]), [0 2 0; -2 0 0; 0 0 0]], 1, 1, n);
for body = {1 - mu, d1, r1; mu, d2, r2}'
    [m, d, q] = body{:};  q = reshape(q, 1, 1, n);
    A(4:6, 1:3, :) = A(4:6, 1:3, :) - m*eye(3)./q.^3 + 3*m*pagemtimes(reshape(d, 3, 1, n), reshape(d, 1, 3, n))./q.^5;
end
end

function [last, Phi] = fly(X, time, mu)
% Final state and matrix Phi of many states (columns), all propagated for the same time
n = size(X, 2);
y0 = [X(:); reshape(repmat(eye(6), 1, 1, n), [], 1)];
[~, Y] = ode89(@(t, y) both(y, n, mu), [0 time], y0, odeset('RelTol', 1e-12, 'AbsTol', 1e-13));
last = reshape(Y(end, 1:6*n), 6, n);  Phi = reshape(Y(end, 6*n+1:end), 6, 6, n);
end

function dy = both(y, n, mu)
[f, A] = rates(reshape(y(1:6*n), 6, n), mu);
dy = [f(:); reshape(pagemtimes(A, reshape(y(6*n+1:end), 6, 6, n)), [], 1)];
end

<<model>>'''


POINCARE_PY = r'''# <<title>>
# Points of one orbit on a section at a fixed Jacobi constant, among other orbits with the same Jacobi constant.
import numpy as np
from scipy.integrate import solve_ivp

mu = <<mu>>                   # mass of the smaller primary / total mass
day = <<day>>                 # unit of time in days
C = <<C>>                     # Jacobi constant
section = "<<section>>"       # "periapsis": periapses relative to the larger primary; "up" or "down": the line y = 0
x0 = np.array(<<x0>>)         # x, y, vx, vy of the orbit
T = <<period>>                # its period, 0 if it is not a periodic orbit


# 1. Equations of motion in the plane, with the state transition matrix Phi if the state has 20 components
def f(t, s):
    x, y, vx, vy = s[:4]
    r1, r2 = np.hypot(x + mu, y), np.hypot(x - 1 + mu, y)
    a, b = (1 - mu)/r1**3, mu/r2**3
    ds = [vx, vy, 2*vy + x - a*(x + mu) - b*(x - 1 + mu), -2*vx + y - (a + b)*y]
    if len(s) == 4:
        return ds
    c, d = 3*a/r1**2, 3*b/r2**2
    Oxx = 1 - a - b + c*(x + mu)**2 + d*(x - 1 + mu)**2
    Oyy = 1 - a - b + (c + d)*y**2
    Oxy = c*(x + mu)*y + d*(x - 1 + mu)*y
    A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [Oxx, Oxy, 0, 2], [Oxy, Oyy, -2, 0]])
    return np.concatenate([ds, (A @ s[4:].reshape(4, 4)).ravel()])


# 2. The surface of section
def g(t, s):
    return (s[0] + mu)*s[2] + s[1]*s[3] if section == "periapsis" else s[1]


g.direction = -1 if section == "down" else 1


def coordinates(s):
    x, y, vx, vy = s[:4]
    if section != "periapsis":
        return x, vx
    v2 = (vx - y)**2 + (vy + x + mu)**2                       # speed in nonrotating axes
    a = 1/(2/np.hypot(x + mu, y) - v2/(1 - mu))
    return np.degrees(np.arctan2(y, x + mu)), a


def points(s0, t_end):
    r = solve_ivp(f, (0, t_end), s0, method="DOP853", rtol=1e-12, atol=1e-12, events=g)
    keep = r.t_events[0] > 1e-3                               # the initial state itself is excluded
    return np.array([coordinates(s) for s in r.y_events[0][keep]]).reshape(-1, 2), r.t_events[0][keep]


# 3. The orbit
P, t = points(x0, 150.0)
print(f"coordinate_1_of_point_5 = {P[4, 0]:.8f}")
print(f"coordinate_2_of_point_5 = {P[4, 1]:.8f}")
if T > 0:
    s = solve_ivp(f, (0, T), np.concatenate([x0, np.eye(4).ravel()]), method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    nu = (np.trace(s[4:].reshape(4, 4)) - 2)/2                # the two other eigenvalues of Phi are 1
    print(f"period_days = {T*day:.8f}")
    print(f"distance_after_one_period = {np.linalg.norm(s[:4] - x0):.1e}")
    print(f"stability_index = {nu:.8f}")

# 4. Other orbits with the same C, with an initial velocity perpendicular to the line through the primaries
others = []
for x in np.linspace(0.1, 0.8, 15):
    v2 = x*x + 2*(1 - mu)/(x + mu) + 2*mu/abs(x - 1 + mu) - C
    if v2 > 0:
        others.append(points([x, 0, 0, np.sqrt(v2)], 100.0)[0])

try:
    import matplotlib.pyplot as plt
    for q in others:
        plt.plot(q[:, 0], q[:, 1], ".", ms=2)
    plt.plot(P[:, 0], P[:, 1], "k.", ms=5)
    plt.xlabel("longitude of the periapsis [deg]" if section == "periapsis" else "x [LU]")
    plt.ylabel("semi-major axis [LU]" if section == "periapsis" else "vx [LU/TU]")
    if section == "periapsis":
        plt.ylim(0.2, 1)
    plt.show()
except ImportError:
    pass
'''

POINCARE_M = r'''%% <<title>>
% Points of one orbit on a section at a fixed Jacobi constant, among other orbits with the same Jacobi constant.
clear; close all
mu = <<mu>>;                  % mass of the smaller primary / total mass
day = <<day>>;                % unit of time in days
C = <<C>>;                    % Jacobi constant
section = '<<section>>';      % 'periapsis': periapses relative to the larger primary; 'up' or 'down': the line y = 0
x0 = <<x0>>';                 % x, y, vx, vy of the orbit
T = <<period>>;               % its period, 0 if it is not a periodic orbit

%% 1. The orbit
P = points(x0, 150, mu, section);
fprintf('coordinate_1_of_point_5 = %.8f\n', P(5, 1));
fprintf('coordinate_2_of_point_5 = %.8f\n', P(5, 2));
if T > 0
    o = odeset('RelTol', 1e-12, 'AbsTol', 1e-12);
    [~, s] = ode89(@(t, s) motion(s, mu), [0 T], [x0; reshape(eye(4), 16, 1)], o);
    nu = (trace(reshape(s(end, 5:20), 4, 4)) - 2)/2;          % the two other eigenvalues of Phi are 1
    fprintf('period_days = %.8f\n', T*day);
    fprintf('distance_after_one_period = %.1e\n', norm(s(end, 1:4)' - x0));
    fprintf('stability_index = %.8f\n', nu);
end

%% 2. Other orbits with the same C, started at a right angle to the line through the two bodies
figure; hold on
for x = linspace(0.1, 0.8, 15)
    v2 = x^2 + 2*(1 - mu)/(x + mu) + 2*mu/abs(x - 1 + mu) - C;
    if v2 > 0
        q = points([x; 0; 0; sqrt(v2)], 100, mu, section);
        plot(q(:, 1), q(:, 2), '.', 'MarkerSize', 3)
    end
end
plot(P(:, 1), P(:, 2), 'k.', 'MarkerSize', 9)
if strcmp(section, 'periapsis')
    xlabel('longitude of the periapsis [deg]'); ylabel('semi-major axis [LU]'); ylim([0.2 1])
else
    xlabel('x [LU]'); ylabel('vx [LU/TU]')
end

%% 3. Equations of motion in the plane, with the matrix Phi of small deviations when the state has 20 numbers
function ds = motion(s, mu)
x = s(1);  y = s(2);
r1 = hypot(x + mu, y);  r2 = hypot(x - 1 + mu, y);
a = (1 - mu)/r1^3;  b = mu/r2^3;
ds = [s(3); s(4); 2*s(4) + x - a*(x + mu) - b*(x - 1 + mu); -2*s(3) + y - (a + b)*y];
if numel(s) == 4, return, end
c = 3*a/r1^2;  d = 3*b/r2^2;
Oxx = 1 - a - b + c*(x + mu)^2 + d*(x - 1 + mu)^2;
Oyy = 1 - a - b + (c + d)*y^2;
Oxy = c*(x + mu)*y + d*(x - 1 + mu)*y;
A = [0 0 1 0; 0 0 0 1; Oxx Oxy 0 2; Oxy Oyy -2 0];
ds = [ds; reshape(A*reshape(s(5:20), 4, 4), 16, 1)];
end

%% 4. The section
function P = points(s0, t_end, mu, section)
o = odeset('RelTol', 1e-12, 'AbsTol', 1e-12, 'Events', @(t, s) crossing(s, mu, section));
[~, ~, te, se] = ode89(@(t, s) motion(s, mu), [0 t_end], s0, o);
se = se(te > 1e-3, :);                                        % the initial state itself is excluded
x = se(:, 1);  y = se(:, 2);
if strcmp(section, 'periapsis')
    v2 = (se(:, 3) - y).^2 + (se(:, 4) + x + mu).^2;          % speed in nonrotating axes
    P = [atan2d(y, x + mu), 1./(2./hypot(x + mu, y) - v2/(1 - mu))];
else
    P = [x, se(:, 3)];
end
end

function [g, stop, direction] = crossing(s, mu, section)
if strcmp(section, 'periapsis')
    g = (s(1) + mu)*s(3) + s(2)*s(4);
else
    g = s(2);
end
stop = 0;
direction = 1 - 2*strcmp(section, 'down');
end
'''

BURN_PY = r'''# <<title>>
# The manoeuvre of minimum magnitude that changes the semi-major axis to a given value, by steepest descent.
import numpy as np

GM = 398600.4418                                   # km^3/s^2, Earth
a, e = <<a>>, <<e>>                                # first orbit: semi-major axis [km], eccentricity
inc, raan, argp, nu0 = <<i>>, <<raan>>, <<argp>>, <<nu>>      # angles [rad], true anomaly at the time zero
a2 = <<a2>>                                        # semi-major axis after the manoeuvre [km]
free = <<free>>                                    # True: the direction is optimised as well; False: manoeuvre along the x axis
x = np.array(<<start>>)                            # initial guess: time in periods (and angle in units of 90 degrees)


# 1. State on the first orbit after tau periods
def state(tau):
    E0 = 2*np.arctan(np.sqrt((1 - e)/(1 + e))*np.tan(nu0/2))
    M = E0 - e*np.sin(E0) + 2*np.pi*tau
    E = M
    for _ in range(50):                            # Kepler's equation with Newton's method
        E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    cO, sO, ci, si, co, so = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc), np.cos(argp), np.sin(argp)
    P = np.array([cO*co - sO*so*ci, sO*co + cO*so*ci, so*si])      # to the periapsis
    Q = np.array([-cO*so - sO*co*ci, -sO*so + cO*co*ci, co*si])    # 90 degrees ahead
    b = np.sqrt(1 - e*e)
    r = a*((np.cos(E) - e)*P + b*np.sin(E)*Q)
    v = np.sqrt(GM/a)/(1 - e*np.cos(E))*(-np.sin(E)*P + b*np.cos(E)*Q)
    return r, v


# 2. Required manoeuvre: the smaller root of |v + dv u| = v2
def delta_v(x):
    r, v = state(x[0])
    u = np.array([1.0, 0, 0])
    if free:
        along = v/np.linalg.norm(v)
        h = np.cross(r, v)
        out = np.cross(along, h/np.linalg.norm(h))
        u = np.cos(x[1]*np.pi/2)*along + np.sin(x[1]*np.pi/2)*out
    v2 = GM*(2/np.linalg.norm(r) - 1/a2)           # square of the speed after the manoeuvre
    root = np.sqrt((v @ u)**2 + v2 - v @ v)
    return -(v @ u) + root if v @ u >= 0 else -(v @ u) - root


def cost(x):
    return abs(delta_v(x))


# 3. Steepest descent: step along the negative gradient, halved until the cost decreases
step, h = 0.05, 1e-5
for k in range(60):
    slope = np.array([(cost(x + d) - cost(x - d))/(2*h) for d in h*np.eye(len(x))])
    size = np.linalg.norm(slope)
    print(k, x, f"{1e3*cost(x):.4f} m/s")
    if size < 1e-6:
        break
    s = step
    while cost(x - s*slope/size) > cost(x) - 1e-4*s*size and s > 1e-12:
        s /= 2
    if s <= 1e-12:
        break
    x = x - s*slope/size
    x[0] %= 1
    if free:
        x[1] = (x[1] + 1) % 2 - 1
    step = min(0.15, 2*s)

print(f"burn_after_periods = {x[0]:.6f}")
if free:
    print(f"angle_deg = {90*x[1]:.6f}")
print(f"delta_v_m_s = {1e3*cost(x):.6f}")

try:
    import matplotlib.pyplot as plt
    t = np.linspace(0, 1, 400)
    plt.semilogy(t, [1e3*cost([q, x[1] if free else 0]) for q in t])
    plt.plot(x[0], 1e3*cost(x), "o")
    plt.xlabel("time of the burn [periods]")
    plt.ylabel("burn needed [m/s]")
    plt.show()
except ImportError:
    pass
'''

BURN_M = r'''%% <<title>>
% The manoeuvre of minimum magnitude that changes the semi-major axis to a given value, by steepest descent.
clear; close all
p.GM = 398600.4418;                                % km^3/s^2, Earth
p.a = <<a>>;  p.e = <<e>>;                         % first orbit: semi-major axis [km], eccentricity
p.inc = <<i>>;  p.raan = <<raan>>;  p.argp = <<argp>>;  p.nu0 = <<nu>>;      % angles [rad], true anomaly at the time zero
p.a2 = <<a2>>;                                     % semi-major axis after the manoeuvre [km]
p.free = <<free>>;                                 % true: the direction is optimised as well; false: manoeuvre along the x axis
x = <<start>>';                                    % initial guess: time in periods (and angle in units of 90 degrees)
cost = @(x) abs(delta_v(x, p));

%% 1. Steepest descent: against the slope, with a step that is halved until the cost falls
step = 0.05;  h = 1e-5;  I = h*eye(numel(x));
for k = 0:59
    slope = zeros(numel(x), 1);
    for j = 1:numel(x)
        slope(j) = (cost(x + I(:, j)) - cost(x - I(:, j)))/(2*h);
    end
    fprintf('%d  %.6f  %.4f m/s\n', k, x(1), 1e3*cost(x));
    if norm(slope) < 1e-6, break, end
    s = step;  d = -slope/norm(slope);
    while cost(x + s*d) > cost(x) - 1e-4*s*norm(slope) && s > 1e-12
        s = s/2;
    end
    if s <= 1e-12, break, end
    x = x + s*d;
    x(1) = mod(x(1), 1);
    if p.free, x(2) = mod(x(2) + 1, 2) - 1; end
    step = min(0.15, 2*s);
end
fprintf('burn_after_periods = %.6f\n', x(1));
if p.free, fprintf('angle_deg = %.6f\n', 90*x(2)); end
fprintf('delta_v_m_s = %.6f\n', 1e3*cost(x));

t = linspace(0, 1, 400);  J = t;
for k = 1:400, y = x;  y(1) = t(k);  J(k) = 1e3*cost(y); end
figure; semilogy(t, J); hold on; plot(x(1), 1e3*cost(x), 'o')
xlabel('time of the burn [periods]'); ylabel('burn needed [m/s]')

%% 2. State on the first orbit after tau periods
function [r, v] = state(tau, p)
e = p.e;
E0 = 2*atan(sqrt((1 - e)/(1 + e))*tan(p.nu0/2));
M = E0 - e*sin(E0) + 2*pi*tau;
E = M;
for j = 1:50                                       % Kepler's equation with Newton's method
    E = E - (E - e*sin(E) - M)/(1 - e*cos(E));
end
cO = cos(p.raan);  sO = sin(p.raan);  ci = cos(p.inc);  si = sin(p.inc);  co = cos(p.argp);  so = sin(p.argp);
P = [cO*co - sO*so*ci; sO*co + cO*so*ci; so*si];            % to the periapsis
Q = [-cO*so - sO*co*ci; -sO*so + cO*co*ci; co*si];          % 90 degrees ahead
b = sqrt(1 - e^2);
r = p.a*((cos(E) - e)*P + b*sin(E)*Q);
v = sqrt(p.GM/p.a)/(1 - e*cos(E))*(-sin(E)*P + b*cos(E)*Q);
end

%% 3. Burn needed: the smaller root of |v + dv u| = v2
function dv = delta_v(x, p)
[r, v] = state(x(1), p);
u = [1; 0; 0];
if p.free
    along = v/norm(v);
    n = cross(r, v);
    out = cross(along, n/norm(n));
    u = cos(x(2)*pi/2)*along + sin(x(2)*pi/2)*out;
end
v2 = p.GM*(2/norm(r) - 1/p.a2);                    % square of the speed after the manoeuvre
root = sqrt((v'*u)^2 + v2 - v'*v);
if v'*u >= 0, dv = -(v'*u) + root; else, dv = -(v'*u) - root; end
end
'''
