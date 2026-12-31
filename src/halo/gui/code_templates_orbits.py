"""Templates of the "Code" button for the pages about periodic orbits: reaching one, its manifold, staying on it.

<<name>> is filled by `code_export.fill`; the equations of motion are CR3BP_PY and CR3BP_M of `code_templates`.
"""

# ============================================================================ from a parking orbit to a periodic orbit
REACH_PY = '''# <<title>>
# The transfer is found backwards: from the periodic orbit, burn by burn, to the periapsis at <<home_the>>.
# There the parking orbit begins, and the last burn (in time the first one) is along the velocity.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]
DAY = 86400 / T_s                        # one day in units of time
V_ms = L_km / T_s * 1000                 # unit of velocity [m/s]
home = np.array(<<home>>)      # place of <<home_the>> in the rotating frame
GM = <<gm>>              # of <<home_the>> [km^3/s^2]
GM_model = <<gm_model>>  # of the body at this place in the three-body model<<gm_note>>
R = <<radius>>                  # radius of <<home_the>> [km]


# 2. Equations of motion
<<model>>

def motion(t, s):
    return cr3bp(t, np.concatenate([s, np.zeros(36)]))[:6]


def relative(s):
    """Position and velocity from <<home_the>> in axes that do not turn."""
    r = s[:3] - home
    return r, s[3:6] + np.cross([0, 0, 1], r)


def periapsis(t, s):
    r, v = relative(s)
    return r @ v                         # zero where the distance is smallest or largest


periapsis.terminal, periapsis.direction = True, -1      # going back in time, the smallest is where it falls through zero

# 3. The target orbit: the state at which the transfer arrives
state = np.array(<<orbit>>)
period = <<period>>
<<manifold>>
# 4. The manoeuvres, from the last to the first: name, [m/s] in the rotating axes, days since the previous manoeuvre (None: since the departure)
burns = [
    <<burns>>
]
h_km = <<h>>          # altitude of the parking orbit: change it, and the loop below finds the burn that leads there


def fly(factor):
    """Back in time from `state`. The burn that comes first after the departure is multiplied by `factor`."""
    s, days, arcs = state.copy(), 0.0, []
    for k, (name, dv, before) in enumerate(burns):
        s[3:] -= np.array(dv) / V_ms * (factor if k == len(burns) - 1 else 1)
        sol = solve_ivp(motion, (0, -(before or 60) * DAY), s, method="DOP853", rtol=1e-12, atol=1e-12, events=None if before else periapsis)
        s, days = sol.y[:, -1].copy(), days - sol.t[-1] / DAY
        arcs.append(sol.y)
    return s, days, arcs


def altitude(factor):
    return np.linalg.norm(relative(fly(factor)[0])[0]) * L_km - R


# 5. Newton's method for the magnitude of this manoeuvre, until the periapsis has the altitude of the parking orbit
factor = 1.0
for k in range(20):
    error = altitude(factor) - h_km
    print(f"  step {k}: {error:.2e} km from the parking orbit")
    if abs(error) < 1e-4:
        break
    slope = (altitude(factor + 1e-6) - altitude(factor - 1e-6)) / 2e-6
    factor -= error / slope

# 6. The departure: from the speed of the circular orbit to the speed at the periapsis
s, days, arcs = fly(factor)
r, v = relative(s)
r_km, v_km = np.linalg.norm(r) * L_km, np.linalg.norm(v) * V_ms / 1000
v_dep = np.sqrt(v_km**2 - 2 * (GM_model - GM) / r_km)      # same energy with the mass of <<home_the>> alone
sizes = [np.linalg.norm(dv) * (factor if k == len(burns) - 1 else 1) for k, (name, dv, before) in enumerate(burns)]
departure = (v_dep - np.sqrt(GM / r_km)) * 1000
h = np.cross(r, v)
print(f"departure_m_s = {departure:.4f}")
for (name, dv, before), size in zip(burns[::-1], sizes[::-1]):
    print(f"{name}_m_s = {size:.4f}")
print(f"total_m_s = {departure + sum(sizes):.4f}")
print(f"flight_days = {days + <<coast>>:.6f}")
print(f"inclination_deg = {np.degrees(np.arccos(h[2] / np.linalg.norm(h))):.5f}")      # against the plane of the two bodies

# 7. The transfer in the rotating frame
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(projection="3d")
for arc in arcs:
    ax.plot(*arc[:3], lw=1.2)
ax.plot(*flow(orbit, period, 800)[:3], color="darkorange", label="orbit to reach")
<<plot_manifold>>ax.scatter([-mu, 1 - mu], [0, 0], [0, 0], color="black", s=20)
ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
for center in (home,):
    span = max(np.abs(arc[:3] - center[:, None]).max() for arc in arcs)
    ax.set_xlim(center[0] - span, center[0] + span), ax.set_ylim(-span, span), ax.set_zlim(-span, span)
ax.legend()
plt.show()
'''
REACH_PY_ON = '''orbit = state
'''
REACH_PY_MANIFOLD = '''orbit = state
# A deviation along the stable direction shrinks: this direction is the eigenvector of the monodromy matrix with the
# smallest eigenvalue. A path that starts <<eps>> km from the orbit along it joins the orbit without another burn.
values, vectors = np.linalg.eig(flow(orbit, period)[1])
v = np.real(vectors[:, np.argmin(np.abs(values))])
v /= np.linalg.norm(v[:3])
v *= np.sign(v[:3] @ <<side>>)                      # one of the two branches
beside = orbit + <<eps>> / L_km * v
coast = solve_ivp(motion, (0, -<<coast>> * DAY), beside, method="DOP853", rtol=1e-12, atol=1e-12)      # days on the manifold
state = coast.y[:, -1].copy()                            # the last burn is made here
'''

REACH_M = '''%% <<title>>
% The transfer is found backwards: from the periodic orbit, burn by burn, to the periapsis at <<home_the>>.
% There the parking orbit begins, and the last burn (in time the first one) is along the velocity.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]
DAY = 86400/T_s;                         % one day in units of time
V_ms = L_km/T_s*1000;                    % unit of velocity [m/s]
home = <<home>>';              % place of <<home_the>> in the rotating frame
GM = <<gm>>;             % of <<home_the>> [km^3/s^2]
GM_model = <<gm_model>>; % of the body at this place in the three-body model<<gm_note>>
R = <<radius>>;                 % radius of <<home_the>> [km]

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. The target orbit: the state at which the transfer arrives
state = <<orbit>>';
period = <<period>>;
<<manifold>>
%% 4. The burns, from the last to the first: name, [m/s] in the rotating axes, days since the burn before (NaN: since the departure)
burns = {
    <<burns>>
};
h_km = <<h>>;         % altitude of the parking orbit: change it, and the loop below finds the burn that leads there

%% 5. Newton's method on the size of the first burn after the departure, until the periapsis has the altitude of the parking orbit
altitude = @(f) norm(fly(f, state, burns, home, mu, DAY, V_ms, 1) - home)*L_km - R;
factor = 1;
for k = 0:19
    err = altitude(factor) - h_km;
    fprintf('  step %d: %.2e km from the parking orbit\\n', k, err);
    if abs(err) < 1e-4, break, end
    slope = (altitude(factor + 1e-6) - altitude(factor - 1e-6))/2e-6;
    factor = factor - err/slope;
end

%% 6. The departure: from the speed of the circular orbit to the speed at the periapsis
[~, s, days, arcs] = fly(factor, state, burns, home, mu, DAY, V_ms, 1);
r = s(1:3) - home;  v = s(4:6) + cross([0; 0; 1], r);      % axes that do not turn
r_km = norm(r)*L_km;  v_km = norm(v)*V_ms/1000;
v_dep = sqrt(v_km^2 - 2*(GM_model - GM)/r_km);             % same energy with the mass of <<home_the>> alone
departure = (v_dep - sqrt(GM/r_km))*1000;
fprintf('departure_m_s = %.4f\\n', departure);
total = departure;
for k = size(burns, 1):-1:1
    dv = norm(burns{k, 2});
    if k == size(burns, 1), dv = dv*factor; end
    fprintf('%s_m_s = %.4f\\n', burns{k, 1}, dv);
    total = total + dv;
end
h = cross(r, v);
fprintf('total_m_s = %.4f\\n', total);
fprintf('flight_days = %.6f\\n', days + <<coast>>);
fprintf('inclination_deg = %.5f\\n', acosd(h(3)/norm(h)));   % against the plane of the two bodies

%% 7. The transfer in the rotating frame
figure; hold on; axis equal; grid on
for k = 1:numel(arcs), plot3(arcs{k}(1,:), arcs{k}(2,:), arcs{k}(3,:), 'LineWidth', 1.2), end
[~, ~, path] = flow(orbit, period, mu);
plot3(path(1,:), path(2,:), path(3,:), 'Color', [0.9 0.5 0], 'LineWidth', 1.5)
<<plot_manifold>>plot3([-mu, 1 - mu], [0 0], [0 0], 'k.', 'MarkerSize', 16)
xlabel('x'); ylabel('y'); zlabel('z'); view(35, 25)

%% Functions
function [r, s, days, arcs] = fly(factor, s, burns, home, mu, DAY, V_ms, ~)
% Back in time from the state s. The burn that comes first after the departure is multiplied by `factor`.
days = 0;  arcs = {};
for k = 1:size(burns, 1)
    dv = burns{k, 2}';
    if k == size(burns, 1), dv = dv*factor; end
    s(4:6) = s(4:6) - dv/V_ms;
    if isnan(burns{k, 3})
        opt = odeset('RelTol', 1e-12, 'AbsTol', 1e-12, 'Events', @(t, y) periapsis(y, home));
        [t, Y] = ode89(@(t, y) motion(y, mu), [0, -60*DAY], s, opt);
    else
        opt = odeset('RelTol', 1e-12, 'AbsTol', 1e-12);
        [t, Y] = ode89(@(t, y) motion(y, mu), [0, -burns{k, 3}*DAY], s, opt);
    end
    s = Y(end, :)';  days = days - t(end)/DAY;  arcs{end+1} = Y'; %#ok<AGROW>
end
r = s(1:3);
end

function [value, stop, direction] = periapsis(s, home)
r = s(1:3) - home;
value = r'*(s(4:6) + cross([0; 0; 1], r));                 % zero where the distance is smallest or largest
stop = 1;  direction = -1;                                 % going back in time, the smallest is where it falls through zero
end

function ds = motion(s, mu)
dy = cr3bp(0, [s; zeros(36, 1)], mu);
ds = dy(1:6);
end

<<model>>'''
REACH_M_ON = '''orbit = state;
'''
REACH_M_MANIFOLD = '''orbit = state;
% A deviation along the stable direction shrinks: this direction is the eigenvector of the monodromy matrix with the
% smallest eigenvalue. A path that starts <<eps>> km from the orbit along it joins the orbit without another burn.
[~, M] = flow(orbit, period, mu);
[vectors, values] = eig(M);
[~, k] = min(abs(diag(values)));
v = real(vectors(:, k));
v = v/norm(v(1:3));
v = v*sign(<<side>>*v(1:3));                        % one of the two branches
beside = orbit + <<eps>>/L_km*v;
[~, coast] = ode89(@(t, y) motion(y, mu), [0, -<<coast>>*DAY], beside, odeset('RelTol', 1e-12, 'AbsTol', 1e-12));      % days on the manifold
state = coast(end, :)';                                  % the last burn is made here
'''

# ============================================================================ the manifold of a periodic orbit
MANIFOLD_PY = '''# <<title>>
# From the periodic orbit to its <<kind>> manifold.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]


# 2. Equations of motion
<<model>>

# 3. The periodic orbit: initial state and period (the Code of "Periodic orbits" computes them)
orbit = np.array(<<x0>>)
period = <<period>>

# 4. The monodromy matrix, which maps a small initial deviation to the deviation after one period
M = flow(orbit, period)[1]
values, vectors = np.linalg.eig(M)
print("eigenvalues:", np.round(values, 6))
k = <<pick>>                          # <<pick_note>>
print(f"eigenvalue = {values[k].real:.10g}")
print(f"determinant = {np.linalg.det(M):.6f}")
v = np.real(vectors[:, k])
v *= np.sign(v[:3] @ <<side>>)             # one of the two branches


# 5. Transport of the direction along the orbit by the state transition matrix; displacement by eps
eps = <<eps_km>> / L_km


def seed(tau):
    s, Phi = flow(orbit, tau) if tau > 0 else (orbit, np.eye(6))
    d = Phi @ v
    return s, s + eps * d / np.linalg.norm(d[:3])


# 6. Propagation of each state <<way>> to the section <<section_name>>
def motion(t, s):
    return cr3bp(t, np.concatenate([s, np.zeros(36)]))[:6]


def section(t, s):
    return s[<<idx>>] - <<value>>


t_max = <<t_max>>                            # [units of time]
<<terminal>>

def follow(tau):
    s = solve_ivp(motion, (0, t_max), seed(tau)[1], method="DOP853", rtol=1e-12, atol=1e-12, events=section, max_step=0.05)
    hits = [(t, y) for t, y in zip(s.t_events[0], s.y_events[0])<<condition>>]
    if not hits:
        return s.y, None, None
    t, y = hits[0]
    return np.column_stack([s.y[:, np.abs(s.t) < abs(t)], y]), t, y


tau = <<phase>> * period                      # the point whose numbers are on the page
on, off = seed(tau)
print(f"jacobi_change = {jacobi(off) - jacobi(on):.6e}")
path, t, y = follow(tau)
<<report>>

# 7. The manifold, and its intersection with the section
fig, (ax, cut) = plt.subplots(1, 2, figsize=(13, 6))
for tau in np.arange(<<n>>) / <<n>> * period:
    path, t, y = follow(tau)
    ax.plot(*path[:2], color="<<color>>", lw=0.6)
    if t is not None:
        cut.plot(y[<<a>>], y[<<b>>], "o", color="<<color>>", ms=4)
ax.plot(*flow(orbit, period, 500)[:2], color="black", lw=1.4)
ax.scatter([1 - mu], [0], color="black", s=20)
ax.set_aspect("equal"), ax.set_xlabel("x"), ax.set_ylabel("y")
cut.set_xlabel("<<name_a>>"), cut.set_ylabel("<<name_b>>"), cut.set_title("section <<section_name>>")
plt.show()
'''
MANIFOLD_M = '''%% <<title>>
% From the periodic orbit to its <<kind>> manifold.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. The periodic orbit: initial state and period (the Code of "Periodic orbits" computes them)
orbit = <<x0>>';
period = <<period>>;

%% 4. The monodromy matrix, which maps a small initial deviation to the deviation after one period
[~, M, ring] = flow(orbit, period, mu);
[vectors, values] = eig(M, 'vector');
disp('eigenvalues:'), disp(values)
[~, k] = <<pick>>(abs(values));                 % <<pick_note>>
fprintf('eigenvalue = %.10g\\n', real(values(k)));
fprintf('determinant = %.6f\\n', det(M));
v = real(vectors(:, k));
v = v*sign(<<side>>*v(1:3));               % one of the two branches

%% 5. Transport of the direction along the orbit by the state transition matrix; displacement by eps
eps_lu = <<eps_km>>/L_km;

%% 6. Propagation of each state <<way>> to the section <<section_name>>
t_max = <<t_max>>;                           % [units of time]
tau = <<phase>>*period;                       % the point whose numbers are on the page
[on, off] = seed(tau, orbit, v, eps_lu, mu);
fprintf('jacobi_change = %.6e\\n', jacobi(off, mu) - jacobi(on, mu));
[~, t, y] = follow(off, t_max, mu);
<<report>>

%% 7. The manifold, and its intersection with the section
figure
tube = subplot(1, 2, 1); hold on; axis equal; grid on; xlabel('x'); ylabel('y')
cut = subplot(1, 2, 2); hold on; grid on; xlabel('<<name_a>>'); ylabel('<<name_b>>'); title('section <<section_name>>')
for tau = (0:<<n>>-1)/<<n>>*period
    [~, off] = seed(tau, orbit, v, eps_lu, mu);
    [path, t, y] = follow(off, t_max, mu);
    plot(tube, path(1,:), path(2,:), 'Color', <<color>>, 'LineWidth', 0.6)
    if ~isempty(t), plot(cut, y(<<a>>), y(<<b>>), 'o', 'Color', <<color>>), end
end
plot(tube, ring(1,:), ring(2,:), 'k', 'LineWidth', 1.4)
plot(tube, 1 - mu, 0, 'k.', 'MarkerSize', 16)

%% Functions
function [s, off] = seed(tau, orbit, v, eps_lu, mu)
s = orbit;  Phi = eye(6);
if tau > 0, [s, Phi] = flow(orbit, tau, mu); end
d = Phi*v;
off = s + eps_lu*d/norm(d(1:3));
end

function [path, t, y] = follow(s, t_max, mu)
opt = odeset('RelTol', 1e-12, 'AbsTol', 1e-12, 'MaxStep', 0.05, 'Events', @(t, s) section(s, mu));
[T, Y, te, ye] = ode89(@(t, s) motion(s, mu), [0 t_max], s, opt);
k = <<condition>>;
if isempty(k), path = Y';  t = [];  y = [];  return, end
t = te(k);  y = ye(k, :)';
path = [Y(abs(T) < abs(t), :)', y];
end

function [value, stop, direction] = section(s, mu)
value = s(<<idx>>) - <<value>>;  stop = <<stop>>;  direction = 0;
end

function ds = motion(s, mu)
dy = cr3bp(0, [s; zeros(36, 1)], mu);
ds = dy(1:6);
end

<<model>>'''

# ============================================================================ staying on a periodic orbit
STATION_PY = '''# <<title>>
# Small burns keep a spacecraft on the orbit although its state is never known exactly. On this symmetric orbit the
# velocity along x is zero at every crossing of the xz-plane; each burn makes it zero again some revolutions ahead.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2_all>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the primaries [km]
T_s = <<tstar>>      # unit of time [s]
V_cms = L_km / T_s * 1e5                 # unit of speed [cm/s]


# 2. Equations of motion
<<model>>

# 3. The orbit, from a crossing of the xz plane, and the sequence of manoeuvres
orbit = np.array(<<x0>>)
period = <<period>>
burns_per_rev = <<burns>>
look_ahead = <<ahead>>             # revolutions from a burn to the crossing it aims at
position_km, velocity_cms, burn_percent = <<pos>>, <<vel>>, <<pct>>      # errors, standard deviations of each component


def plane(t, y):
    return y[1]


def aim(state, ahead, dv):
    """The burn that gives no velocity along x at the crossing nearest to the time `ahead`, starting from the burn dv."""
    for k in range(15):
        y0 = np.concatenate([state, np.eye(6).ravel()])
        y0[3:6] += dv
        s = solve_ivp(cr3bp, (0, ahead + 0.2 * period), y0, method="DOP853", rtol=1e-10, atol=1e-10, events=plane)
        y = s.y_events[0][np.argmin(np.abs(s.t_events[0] - ahead))]
        Phi, miss, acceleration = y[6:].reshape(6, 6), y[3], cr3bp(0, y)[3]
        if abs(miss) * V_cms < 1e-4:
            break
        # a = change of the miss with each component of the burn; the crossing moves in time too, hence the second part
        a = Phi[3, 3:] - acceleration / y[4] * Phi[1, 3:]
        dv = dv - miss * a / (a @ a)     # the smallest change that removes the miss (Newton's step)
    return dv


def burn(state, phase):
    """<<burn_note>>"""
    dv = np.zeros(3)
    for ahead in <<looks>>:
        dv = aim(state, (ahead - phase % 0.5) * period, dv)
    return dv


# 4. The first manoeuvre of the first trial on the page, from the estimated state
known = np.array(<<known>>)
dv = burn(known, 0.0) * V_cms
for name, value in zip("xyz", dv):
    print(f"burn_{name}_cm_s = {value:.6f}")
print(f"burn_cm_s = {np.linalg.norm(dv):.6f}")

# 5. A short simulation with random errors. An estimate requires a year and many trials, as on the page:
#    it found <<mean>> m/s per year on average, over <<trials>> flights of <<years>> years.
rng = np.random.default_rng(1)
number = <<number>>                             # burns in this flight


def noise(km, cms):
    return np.concatenate([rng.normal(0, km / L_km, 3), rng.normal(0, cms / V_cms, 3)])


true, dt, sizes, path = orbit + noise(position_km, velocity_cms), period / burns_per_rev, [], []
for k in range(number):
    dv = burn(true + noise(position_km, velocity_cms), k % burns_per_rev / burns_per_rev)      # computed from an estimate
    dv = dv + rng.normal(0, burn_percent / 100 * np.linalg.norm(dv), 3)                        # and not made exactly
    sizes.append(np.linalg.norm(dv) * V_cms)
    true[3:] += dv
    path.append(flow(true, dt, 300))
    true = path[-1][:, -1].copy()
years = number * dt * T_s / (365.25 * 86400)
print("burns [cm/s]:", np.round(sizes, 3))
print(f"cost_of_this_flight = {sum(sizes) / 100 / years:.2f} m/s per year")

# 6. The trajectory, and the magnitudes of its manoeuvres
fig = plt.figure(figsize=(12, 5))
ax, bars = fig.add_subplot(121, projection="3d"), fig.add_subplot(122)
ax.plot(*np.column_stack(path)[:3], lw=0.8)
ax.scatter([1 - mu], [0], [0], color="black", s=20)
ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
bars.bar(np.arange(number) * dt * T_s / 86400, sizes, width=0.5 * dt * T_s / 86400)
bars.set_xlabel("days"), bars.set_ylabel("burn [cm/s]")
plt.show()
'''
STATION_M = '''%% <<title>>
% Small burns keep a spacecraft on the orbit although its state is never known exactly. On this symmetric orbit the
% velocity along x is zero at every crossing of the xz-plane; each burn makes it zero again some revolutions ahead.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]
V_cms = L_km/T_s*1e5;                    % unit of speed [cm/s]

%% 2. The equations of motion are in the function cr3bp at the end of the file

%% 3. The orbit, from a crossing of the xz plane, and the sequence of manoeuvres
orbit = <<x0>>';
period = <<period>>;
burns_per_rev = <<burns>>;
looks = <<looks>>;                 % revolutions from a burn to the crossing it aims at; <<looks_note>>
position_km = <<pos>>;  velocity_cms = <<vel>>;  burn_percent = <<pct>>;      % errors, standard deviations of each component

%% 4. The first manoeuvre of the first trial on the page, from the estimated state
known = <<known>>';
dv = burn(known, 0, looks, period, mu, V_cms)*V_cms;
fprintf('burn_x_cm_s = %.6f\\nburn_y_cm_s = %.6f\\nburn_z_cm_s = %.6f\\n', dv);
fprintf('burn_cm_s = %.6f\\n', norm(dv));

%% 5. A short simulation with random errors. An estimate requires a year and many trials, as on the page:
%  it found <<mean>> m/s per year on average, over <<trials>> flights of <<years>> years.
rng(1)
number = <<number>>;                            % burns in this flight
noise = @(km, cms) [randn(3, 1)*km/L_km; randn(3, 1)*cms/V_cms];
true_state = orbit + noise(position_km, velocity_cms);
dt = period/burns_per_rev;  sizes = zeros(1, number);  path = [];
for k = 1:number
    dv = burn(true_state + noise(position_km, velocity_cms), mod(k - 1, burns_per_rev)/burns_per_rev, looks, period, mu, V_cms);      % from an estimate
    dv = dv + randn(3, 1)*burn_percent/100*norm(dv);       % and not made exactly
    sizes(k) = norm(dv)*V_cms;
    true_state(4:6) = true_state(4:6) + dv;
    [true_state, ~, arc] = flow(true_state, dt, mu);
    path = [path, arc]; %#ok<AGROW>
end
years = number*dt*T_s/(365.25*86400);
fprintf('burns [cm/s]: %s\\n', mat2str(sizes, 4));
fprintf('cost_of_this_flight = %.2f m/s per year\\n', sum(sizes)/100/years);

%% 6. The trajectory, and the magnitudes of its manoeuvres
figure
subplot(1, 2, 1); plot3(path(1,:), path(2,:), path(3,:)); hold on; axis equal; grid on
plot3(1 - mu, 0, 0, 'k.', 'MarkerSize', 16); xlabel('x'); ylabel('y'); zlabel('z')
subplot(1, 2, 2); bar((0:number - 1)*dt*T_s/86400, sizes); xlabel('days'); ylabel('burn [cm/s]')

%% Functions
function dv = burn(state, phase, looks, period, mu, V_cms)
dv = zeros(3, 1);
for ahead = looks
    dv = aim(state, (ahead - mod(phase, 0.5))*period, dv, period, mu, V_cms);
end
end

function dv = aim(state, ahead, dv, period, mu, V_cms)
% The burn that gives no velocity along x at the crossing nearest to the time `ahead`, starting from the burn dv
opt = odeset('RelTol', 1e-10, 'AbsTol', 1e-10, 'Events', @plane);
for k = 1:15
    [~, ~, te, ye] = ode89(@(t, y) cr3bp(t, y, mu), [0, ahead + 0.2*period], [state + [0; 0; 0; dv]; reshape(eye(6), 36, 1)], opt);
    [~, i] = min(abs(te - ahead));
    y = ye(i, :)';  Phi = reshape(y(7:42), 6, 6);  miss = y(4);
    f = cr3bp(0, y, mu);
    if abs(miss)*V_cms < 1e-4, break, end
    % a = change of the miss with each component of the burn; the crossing moves in time too, hence the second part
    a = Phi(4, 4:6)' - f(4)/y(5)*Phi(2, 4:6)';
    dv = dv - miss*a/(a'*a);             % the smallest change that removes the miss (Newton's step)
end
end

function [value, stop, direction] = plane(~, y)
value = y(2);  stop = 0;  direction = 0;
end

<<model>>'''
