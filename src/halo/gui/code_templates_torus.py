"""Scripts for the tab Tori: a torus from its partial differential equation (method "Whole torus"), and the torus of a given
frequency from a chosen point (method "Frequency and phase"). The script of GMOS is in code_templates.py."""
from .code_templates import TORUS_M, TORUS_PY

SURFACE_PY = '''# <<title>>
# The whole torus as a surface u(theta0, theta1) with w0 du/dtheta0 + w1 du/dtheta1 = f(u), without the propagation of a trajectory.
# Method: Schilder, Osinga and Vogt (2005); Baresi, Olikara and Scheeres (2018), with Fourier derivatives.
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
    a = np.column_stack([r[:, 0] + 2 * v[:, 1], r[:, 1] - 2 * v[:, 0], 0 * r[:, 2]])
    A = np.zeros((len(X), 6, 6))
    A[:, :3, 3:], A[:, 3, 4], A[:, 4, 3], A[:, 3, 0], A[:, 4, 1] = np.eye(3), 2, -2, 1, 1
    for m, c in ((1 - mu, -mu), (mu, 1 - mu)):
        d = r - [c, 0, 0]
        q = np.linalg.norm(d, axis=1)[:, None]
        a -= m * d / q**3
        A[:, 3:, :3] += 3 * m * d[:, :, None] * d[:, None, :] / q[:, :, None]**5 - m * np.eye(3) / q[:, :, None]**3
    return np.hstack([v, a]), A


def slope(N):
    """Differentiation matrix of a Fourier series given at N points of one period (N odd)."""
    k, th = np.arange(1, N // 2 + 1), 2 * np.pi * np.arange(N) / N
    return -2 / N * (k * np.sin(k * (th[:, None, None] - th[None, :, None]))).sum(-1)


# 3. The periodic orbit and the linearised motion about it: a multiplier exp(i alpha) of the monodromy matrix, and its eigenvector w
x0 = np.array(<<x0>>)
T0 = <<T0>>
C0 = jacobi(x0)
lam, W = np.linalg.eig(flow(x0, T0)[1])
which = np.argmin(abs(lam - np.exp(1j * <<alpha>>)))
alpha, w = np.angle(lam[which]), W[:, which]

# 4. The surface of the linearised motion: <<N0>> points along the orbit, <<N1>> around it
N0, N1 = <<N0>>, <<N1>>
n = 6 * N0 * N1
D0, D1 = slope(N0), slope(N1)
U, x, d = np.zeros((N0, N1, 6)), x0, w
for i in range(N0):
    U[i] = x + np.real(np.outer(np.exp(2j * np.pi * np.arange(N1) / N1), d * np.exp(-1j * alpha * i / N0)))
    x, Phi = flow(x, T0 / N0)
    d = Phi @ d
w0, w1 = 2 * np.pi / T0, alpha / T0


def spread(u):
    """Root mean square distance from the mean point of a curve."""
    return np.sqrt(np.mean(np.sum((u[:, :3] - u[:, :3].mean(0))**2, axis=1)))


# 5. Newton's method, for a torus whose size is increased in <<steps>> steps
size = <<size_km>> / L_km
S = np.zeros((6, 6))                       # symplectic form: S du/dtheta are the two directions of the dependent equations
S[:3, 3:], S[3:, :3], S[0, 1], S[1, 0] = -np.eye(3), np.eye(3), 2, -2
for s in size * np.arange(1, <<steps>> + 1) / <<steps>>:
    middle = U.mean(1, keepdims=True)
    U = middle + (U - middle) * s / spread(U[0])
    start, along0, along1 = U.copy(), np.tensordot(D0, U, 1), np.einsum("ab,ibk->iak", D1, U)
    for iteration in range(15):
        f, A = rates(U.reshape(-1, 6))
        u0, u1 = np.tensordot(D0, U, 1), np.einsum("ab,ibk->iak", D1, U)
        R = w0 * u0 + w1 * u1 - f.reshape(U.shape)
        print(f"size {s * L_km:9.1f} km, iteration {iteration}: largest residual {abs(R).max():.3e}")
        if abs(R).max() < 1e-10:
            break
        J = np.zeros((n + 4, n + 4))       # columns: all states, w0, w1, and the two unfolding parameters
        J[:n, :n] = np.kron(w0 * np.kron(D0, np.eye(N1)) + w1 * np.kron(np.eye(N0), D1), np.eye(6))
        for q in range(N0 * N1):
            J[6*q:6*q+6, 6*q:6*q+6] -= A[q]
        J[:n, n:] = np.column_stack([u0.ravel(), u1.ravel(), (u0 @ S.T).ravel(), (u1 @ S.T).ravel()])
        # four conditions: size and Jacobi constant of the curve at theta0 = 0, no shift in the two angles
        r, g = U[0][:, :3] - U[0][:, :3].mean(0), f[:N1]
        J[n, :6*N1] = np.hstack([2 * r / N1, 0 * r]).ravel()
        J[n+1, :6*N1] = np.column_stack([2 * g[:, 3] - 4 * U[0][:, 4], 2 * g[:, 4] + 4 * U[0][:, 3], 2 * g[:, 5], -2 * U[0][:, 3:]]).ravel() / N1
        J[n+2, :n], J[n+3, :n] = along0.ravel() / n, along1.ravel() / n
        miss = [spread(U[0])**2 - s**2, np.mean([jacobi(u) for u in U[0]]) - C0, np.sum((U - start) * along0) / n, np.sum((U - start) * along1) / n]
        step = np.linalg.solve(J, -np.concatenate([R.ravel(), miss]))
        U, w0, w1 = U + step[:n].reshape(U.shape), w0 + step[n], w1 + step[n + 1]

# 6. The result
T, rho = 2 * np.pi / w0, 2 * np.pi * w1 / w0
print(f"revolution_days = {T * T_s / 86400:.8f}")
print(f"periodic_orbit_days = {T0 * T_s / 86400:.8f}")
print(f"alpha_deg = {np.degrees(alpha):.6f}")
print(f"rho_deg = {np.degrees(rho):.6f}")
print(f"size_km = {np.linalg.norm(U[0][:, :3] - U[0][:, :3].mean(0), axis=1).max() * L_km:.4f}")

# 7. The torus, and an orbit on it: both angles increase uniformly
k0, k1 = np.arange(-(N0 // 2), N0 // 2 + 1), np.arange(-(N1 // 2), N1 // 2 + 1)
E0 = np.exp(-2j * np.pi * np.outer(k0, np.arange(N0)) / N0) / N0
E1 = np.exp(-2j * np.pi * np.outer(k1, np.arange(N1)) / N1) / N1
series = np.einsum("ai,bj,ijk->abk", E0, E1, U[:, :, :3])
t = np.linspace(0, 12 * T, 3000)
path = np.real(np.einsum("ta,tb,abk->tk", np.exp(1j * np.outer(w0 * t, k0)), np.exp(1j * np.outer(w1 * t, k1)), series))
ax = plt.figure(figsize=(9, 8)).add_subplot(projection="3d")
for i in range(N0):
    ax.plot(*np.vstack([U[i], U[i][:1]])[:, :3].T, color="C0", lw=0.8)
ax.plot(*path.T, color="C1", lw=0.8)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("A quasi-periodic orbit on its torus")
plt.show()
'''

SURFACE_M = '''%% <<title>>
% The whole torus as a surface u(theta0, theta1) with w0 du/dtheta0 + w1 du/dtheta1 = f(u), without the propagation of a trajectory.
% Method: Schilder, Osinga and Vogt (2005); Baresi, Olikara and Scheeres (2018), with Fourier derivatives.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2_all>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the primaries [km]
T_s = <<tstar>>;     % unit of time [s]: the period of the primaries is 2 pi

%% 2. The periodic orbit and the motion around it: a multiplier exp(i alpha) of the monodromy matrix, and its eigenvector w
x0 = <<x0>>';
T0 = <<T0>>;
C0 = jacobi(x0, mu);
[~, M] = flow(x0, T0, mu);
[W, lam] = eig(M, 'vector');
[~, which] = min(abs(lam - exp(1i*<<alpha>>)));
alpha = angle(lam(which));  w = W(:, which);

%% 3. The surface of the linear motion: <<N0>> points along the orbit, <<N1>> around it
N0 = <<N0>>;  N1 = <<N1>>;  n = 6*N0*N1;
D0 = slope(N0);  D1 = slope(N1);
U = zeros(6, N1, N0);  x = x0;  d = w;
for i = 1:N0
    U(:, :, i) = x + real(d*exp(-1i*alpha*(i-1)/N0)*exp(2i*pi*(0:N1-1)/N1));
    [x, Phi] = flow(x, T0/N0, mu);
    d = Phi*d;
end
w0 = 2*pi/T0;  w1 = alpha/T0;
G0 = kron(D0, eye(6*N1));  G1 = kron(eye(N0), kron(D1, eye(6)));       % the two derivatives of the whole surface

%% 4. Newton's method, for a torus that grows in <<steps>> steps
S = [zeros(3), -eye(3); eye(3), zeros(3)];  S(1, 2) = 2;  S(2, 1) = -2;   % symplectic form
S = kron(eye(N0*N1), S);
for s = <<size_km>>/L_km*(1:<<steps>>)/<<steps>>
    middle = mean(U, 2);
    U = middle + (U - middle)*s/spread(U(:, :, 1));
    start = U(:);  along0 = G0*U(:);  along1 = G1*U(:);
    for iteration = 0:14
        [f, A] = rates(reshape(U, 6, []), mu);
        u0 = G0*U(:);  u1 = G1*U(:);
        R = w0*u0 + w1*u1 - f(:);
        fprintf('size %9.1f km, iteration %d: largest residual %.3e\\n', s*L_km, iteration, max(abs(R)));
        if max(abs(R)) < 1e-10, break, end
        B = w0*G0 + w1*G1;
        for q = 1:N0*N1
            k = 6*q-5:6*q;
            B(k, k) = B(k, k) - A(:, :, q);
        end
        % columns: all states, w0, w1, and the two unfolding parameters
        J = [B, u0, u1, S*u0, S*u1; zeros(4, n + 4)];
        % four conditions: size and Jacobi constant of the curve at theta0 = 0, no shift in the two angles
        V = U(:, :, 1);  r = V(1:3, :) - mean(V(1:3, :), 2);  g = f(:, 1:N1);
        J(n+1, 1:6*N1) = reshape([2*r/N1; 0*r], 1, []);
        J(n+2, 1:6*N1) = reshape([2*g(4, :) - 4*V(5, :); 2*g(5, :) + 4*V(4, :); 2*g(6, :); -2*V(4:6, :)], 1, [])/N1;
        J(n+3, 1:n) = along0'/n;  J(n+4, 1:n) = along1'/n;
        C = mean(arrayfun(@(j) jacobi(V(:, j), mu), 1:N1));
        step = -J\\[R; spread(V)^2 - s^2; C - C0; (U(:) - start)'*along0/n; (U(:) - start)'*along1/n];
        U = U + reshape(step(1:n), size(U));  w0 = w0 + step(n+1);  w1 = w1 + step(n+2);
    end
end

%% 5. The result
T = 2*pi/w0;  rho = 2*pi*w1/w0;
V = U(:, :, 1);
fprintf('revolution_days = %.8f\\n', T*T_s/86400);
fprintf('periodic_orbit_days = %.8f\\n', T0*T_s/86400);
fprintf('alpha_deg = %.6f\\n', rad2deg(alpha));
fprintf('rho_deg = %.6f\\n', rad2deg(rho));
fprintf('size_km = %.4f\\n', max(vecnorm(V(1:3, :) - mean(V(1:3, :), 2)))*L_km);

%% 6. The torus
figure; hold on; axis equal; grid on; view(35, 25)
for i = 1:N0
    ring = U(:, [1:N1, 1], i);
    plot3(ring(1, :), ring(2, :), ring(3, :), 'Color', [0 0.45 0.74])
end
xlabel('x'); ylabel('y'); zlabel('z'); title('The torus of quasi-periodic orbits')

%% Functions
function D = slope(N)
% Differentiation matrix of a Fourier series given at N points of one period (N odd)
th = 2*pi*(0:N-1)'/N;  D = zeros(N);
for k = 1:floor(N/2), D = D - 2/N*k*sin(k*(th - th')); end
end

function s = spread(u)
s = sqrt(mean(sum((u(1:3, :) - mean(u(1:3, :), 2)).^2, 1)));
end

function [f, A] = rates(X, mu)
% Rates of many states at once, and their derivatives with respect to the states
n = size(X, 2);  f = zeros(6, n);  A = zeros(6, 6, n);
for q = 1:n
    dy = cr3bp(0, [X(:, q); reshape(eye(6), 36, 1)], mu);
    f(:, q) = dy(1:6);  A(:, :, q) = reshape(dy(7:42), 6, 6);
end
end

<<model>>'''

# ============================================================================ the torus of a given frequency, from a chosen point
_ABOUT = """# The torus of quasi-periodic orbits with a given frequency and Jacobi constant, from a chosen point on it: an invariant curve u(theta) of the map over one revolution.
# Method: Henry and Scheeres (2024), Commun. Nonlinear Sci. Numer. Simul. 130, 107780, Sect. 3.1; the equation numbers below are theirs."""
_LINE = "# The torus of quasi-periodic orbits around a periodic orbit: an invariant curve u(theta) of the map over one revolution."
_PHASE_PY = """alpha, w = np.angle(lam[which]), W[:, which]
w = w * np.exp(-1j * np.angle(np.vdot(np.array(<<wr>>) + 1j * np.array(<<wi>>), w)))      # its phase determines the origin of the angle theta, as on the page
"""
assert _LINE in TORUS_PY and TORUS_PY.count("alpha, w = np.angle(lam[which]), W[:, which]\n") == 1

PHASED_PY = (TORUS_PY.split("# 6. Newton's method")[0].replace(_LINE, _ABOUT)
             .replace("alpha, w = np.angle(lam[which]), W[:, which]\n", _PHASE_PY)) + '''# 6. One step of Newton's method. The rows of J: 6 N for the invariance of the curve (Eq. 15), then the four conditions
def system(U, T, rho):
    end, Phi = fly(U.reshape(-1, 6), T / M)
    speed, Phi = rates(end)[0].reshape(M, N, 6) / M, Phi.reshape(M, N, 6, 6)
    gap = end.reshape(M, N, 6) - np.concatenate([U[1:], [turn(rho) @ U[0]]])     # the final states of each arc lie on the next curve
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
    f = rates(U[0])[0]                                                # gradient of C from the equations of motion
    J[6*N, :6*N] = np.column_stack([2 * f[:, 3] - 4 * U[0][:, 4], 2 * f[:, 4] + 4 * U[0][:, 3], 2 * f[:, 5], -2 * U[0][:, 3:]]).ravel() / N
    return gap, Phi, speed, J, c.ravel()


def changed(U, T, rho, step, gap, Phi, speed):
    U, dU = U.copy(), step[:-2].reshape(N, 6)
    for j in range(M):
        U[j] += dU
        dU = np.einsum("nij,nj->ni", Phi[j], dU) + speed[j] * step[-2] + gap[j]
    return U, T + step[-2], rho + step[-1]


# 7. A torus of the family as the reference, of prescribed size: GMOS, with the size increased in <<steps>> steps
T, rho, size = T0, alpha, <<size_km>> / L_km                              # size: root mean square distance from the mean point
for s in size * np.arange(1, <<steps>> + 1) / <<steps>>:
    middle = U.mean(1, keepdims=True)
    U = middle + (U - middle) * s / spread(U[0])
    start, along_curve, along_flight = U[0].copy(), turn_rate(0) @ U[0], rates(U[0])[0]
    for iteration in range(15):
        gap, Phi, speed, J, c = system(U, T, rho)
        print(f"reference, size {s * L_km:9.1f} km, iteration {iteration}: largest gap {abs(gap).max() * L_km:.3e} km")
        if abs(gap).max() < 1e-10:
            break
        r = U[0][:, :3] - U[0][:, :3].mean(0)
        J[6*N+1, :6*N] = np.hstack([2 * r / N, 0 * r]).ravel()
        J[6*N+2, :6*N], J[6*N+3, :6*N] = along_curve.ravel() / N, along_flight.ravel() / N
        miss = [np.mean([jacobi(u) for u in U[0]]) - C0, spread(U[0])**2 - s**2, np.sum((U[0] - start) * along_curve) / N, np.sum((U[0] - start) * along_flight) / N]
        step = np.linalg.lstsq(J, -np.concatenate([c, miss]), rcond=1e-13)[0]
        U, T, rho = changed(U, T, rho, step, gap, Phi, speed)
w0_reference, w1_reference = 2 * np.pi / T, rho / T

# 8. Its curves, shifted on the torus to the prescribed angles (Eq. 22): propagation for theta0 / w0, and a shift by the remaining part of theta1
theta0, theta1 = np.radians([<<theta0>>, <<theta1>>])
moved = np.zeros_like(U)
for j in range(M):
    place = theta0 / (2 * np.pi) * M + j                              # in arcs of the revolution
    q = int(place + 1e-12)                                            # the last curve before it
    rest = place - q
    from_here = turn(theta1 + rho * (j - rest - q % M) / M) @ U[q % M]
    moved[j] = fly(from_here, rest * T / M)[0] if rest > 1e-9 else from_here
U, reference = moved, moved[0].copy()
around = turn_rate(0) @ reference                                     # derivative with respect to theta1 (Eq. 24)
along = (rates(reference)[0] - w1_reference * around) / w0_reference  # and with respect to theta0 (Eq. 25)

# 9. Newton's method for the torus with the frequency w1 (Eq. 26)
w1 = <<w1>>
for iteration in range(20):
    gap, Phi, speed, J, c = system(U, T, rho)
    J[6*N+1, -2:] = -rho / T**2, 1 / T                                # the frequency rho / T (Eq. 18)
    J[6*N+2, :6*N], J[6*N+3, :6*N] = along.ravel() / N, around.ravel() / N    # the two phases (Eq. 23)
    miss = [np.mean([jacobi(u) for u in U[0]]) - C0, rho / T - w1, np.sum((U[0] - reference) * along) / N, np.sum((U[0] - reference) * around) / N]
    largest = max(abs(gap).max(), np.abs(miss).max())
    print(f"frequency {rho / T:.10f}, iteration {iteration}: largest gap {abs(gap).max() * L_km:.3e} km")
    if largest < 1e-10:
        break
    step = np.linalg.lstsq(J, -np.concatenate([c, miss]), rcond=1e-13)[0]
    U, T, rho = changed(U, T, rho, step, gap, Phi, speed)

# 10. The derivative of the torus with respect to w1: only the frequency condition changes, by 1 (Eqs. 38 to 43)
unit = np.zeros(6 * N + 4)
unit[6*N+1] = 1
rate = np.linalg.lstsq(J, unit, rcond=1e-13)[0]

# 11. The result
print(f"revolution_days = {T * T_s / 86400:.8f}")
print(f"periodic_orbit_days = {T0 * T_s / 86400:.8f}")
print(f"alpha_deg = {np.degrees(alpha):.6f}")
print(f"rho_deg = {np.degrees(rho):.6f}")
print(f"x_km = {U[0, 0, 0] * L_km:.4f}")
print(f"y_km = {U[0, 0, 1] * L_km:.4f}")
print(f"z_km = {U[0, 0, 2] * L_km:.4f}")
print(f"dT_dw1 = {rate[-2]:.6f}")
print(f"drho_dw1 = {rate[-1]:.6f}")

# 12. The torus, and one orbit on it from the prescribed point: the angle increases by rho in every revolution
ax = plt.figure(figsize=(9, 8)).add_subplot(projection="3d")
for j in range(M):
    ring = np.vstack([U[j], U[j][:1]])
    ax.plot(*ring[:, :3].T, color="C0", lw=1)
for rev in range(12):
    for j in range(M):
        ax.plot(*flow((turn(rev * rho) @ U[j])[0], T / M, 25)[:3], color="C1", lw=0.8)
ax.scatter(*U[0, 0, :3], color="C3")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title("A quasi-periodic orbit from a chosen point of its torus")
plt.show()
'''

_LINE_M = "% The torus of quasi-periodic orbits around a periodic orbit: an invariant curve u(theta) of the map over one revolution."
_PHASE_M = """alpha = angle(lam(which));  w = W(:, which);
w = w*exp(-1i*angle((<<wr>> - 1i*<<wi>>)*w));   % its phase determines the origin of the angle theta, as on the page
"""
assert _LINE_M in TORUS_M and TORUS_M.count("alpha = angle(lam(which));  w = W(:, which);\n") == 1
_HEAD_M, _REST_M = TORUS_M.split("%% 6. Newton's method")

PHASED_M = (_HEAD_M.replace(_LINE_M, _ABOUT.replace("# ", "% ")).replace("alpha = angle(lam(which));  w = W(:, which);\n", _PHASE_M)) + '''%% 6. A torus of the family as the reference, found by its size: GMOS, for a torus that grows in <<steps>> steps
T = T0;  rho = alpha;  target = <<size_km>>/L_km;         % root mean square distance from the mean point
for s = target*(1:<<steps>>)/<<steps>>
    middle = mean(U, 2);
    U = middle + (U - middle)*s/spread(U(:, :, 1));
    start = U(:, :, 1);  along_curve = start*turn_rate(0)';  along_flight = rates(start, mu);
    for iteration = 0:14
        [gap, Phi, speed, J, c] = newton_system(U, T, rho, turn, turn_rate, mu);
        fprintf('reference, size %9.1f km, iteration %d: largest gap %.3e km\\n', s*L_km, iteration, max(abs(gap(:)))*L_km);
        if max(abs(gap(:))) < 1e-10, break, end
        u = U(:, :, 1);  r = u(1:3, :) - mean(u(1:3, :), 2);
        J(6*N+2, 1:6*N) = reshape([2*r/N; 0*r], 1, []);
        J(6*N+3, 1:6*N) = along_curve(:)'/N;  J(6*N+4, 1:6*N) = along_flight(:)'/N;
        miss = [mean_jacobi(u, mu) - C0; spread(u)^2 - s^2; sum((u - start).*along_curve, 'all')/N; sum((u - start).*along_flight, 'all')/N];
        step = -pinv(J, 1e-13*norm(J))*[c; miss];
        [U, T, rho] = changed(U, T, rho, step, gap, Phi, speed);
    end
end
w0_reference = 2*pi/T;  w1_reference = rho/T;

%% 7. Its curves, moved along the torus to the angles asked for (Eq. 22): fly for theta0/w0, turn by the rest of theta1
theta0 = deg2rad(<<theta0>>);  theta1 = deg2rad(<<theta1>>);
moved = zeros(size(U));
for j = 0:M-1
    place = theta0/(2*pi)*M + j;                          % in arcs of the revolution
    q = floor(place + 1e-12);  rest = place - q;          % the last curve before it, and the remaining time
    from_here = U(:, :, mod(q, M) + 1)*turn(theta1 + rho*(j - rest - mod(q, M))/M)';
    if rest > 1e-9, from_here = fly(from_here, rest*T/M, mu); end
    moved(:, :, j+1) = from_here;
end
U = moved;  reference = U(:, :, 1);
around = reference*turn_rate(0)';                                          % derivative with respect to theta1 (Eq. 24)
along = (rates(reference, mu) - w1_reference*around)/w0_reference;         % and with respect to theta0 (Eq. 25)

%% 8. Newton's method for the torus with the frequency w1 (Eq. 26)
w1 = <<w1>>;
for iteration = 0:19
    [gap, Phi, speed, J, c] = newton_system(U, T, rho, turn, turn_rate, mu);
    J(6*N+2, end-1:end) = [-rho/T^2, 1/T];                                 % the frequency rho/T (Eq. 18)
    J(6*N+3, 1:6*N) = along(:)'/N;  J(6*N+4, 1:6*N) = around(:)'/N;        % the two phases (Eq. 23)
    u = U(:, :, 1);
    miss = [mean_jacobi(u, mu) - C0; rho/T - w1; sum((u - reference).*along, 'all')/N; sum((u - reference).*around, 'all')/N];
    fprintf('frequency %.10f, iteration %d: largest gap %.3e km\\n', rho/T, iteration, max(abs(gap(:)))*L_km);
    if max(max(abs(gap(:))), max(abs(miss))) < 1e-10, break, end
    step = -pinv(J, 1e-13*norm(J))*[c; miss];
    [U, T, rho] = changed(U, T, rho, step, gap, Phi, speed);
end

%% 9. The derivative of the torus with respect to w1: only the frequency condition changes, by 1 (Eqs. 38 to 43)
unit = zeros(6*N + 4, 1);  unit(6*N+2) = 1;
rate = pinv(J, 1e-13*norm(J))*unit;

%% 10. The result
fprintf('revolution_days = %.8f\\n', T*T_s/86400);
fprintf('periodic_orbit_days = %.8f\\n', T0*T_s/86400);
fprintf('alpha_deg = %.6f\\n', rad2deg(alpha));
fprintf('rho_deg = %.6f\\n', rad2deg(rho));
fprintf('x_km = %.4f\\ny_km = %.4f\\nz_km = %.4f\\n', U(1:3, 1, 1)*L_km);
fprintf('dT_dw1 = %.6f\\n', rate(end-1));
fprintf('drho_dw1 = %.6f\\n', rate(end));

%% 11. The torus, and one orbit on it from the prescribed point: the angle increases by rho in every revolution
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
plot3(U(1, 1, 1), U(2, 1, 1), U(3, 1, 1), 'r.', 'MarkerSize', 20);
view(35, 25); xlabel('x'); ylabel('y'); zlabel('z'); title('A quasi-periodic orbit from a chosen point of its torus');

%% Functions
function [gap, Phi, speed, J, c] = newton_system(U, T, rho, turn, turn_rate, mu)
% One step of Newton's method. The rows of J: 6 N for the invariance of the curve (Eq. 15), then the four conditions
[~, N, M] = size(U);
[last, Phi] = fly(reshape(U, 6, N*M), T/M, mu);
speed = reshape(rates(last, mu), 6, N, M)/M;  Phi = reshape(Phi, 6, 6, N, M);
gap = reshape(last, 6, N, M) - cat(3, U(:, :, 2:M), U(:, :, 1)*turn(rho)');       % the final states of each arc lie on the next curve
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
c = c(:);  u = U(:, :, 1);  f = rates(u, mu);
J(1:6*N, 1:6*N) = J(1:6*N, 1:6*N) - kron(turn(rho), eye(6));
J(1:6*N, end) = -reshape(u*turn_rate(rho)', [], 1);
J(6*N+1, 1:6*N) = reshape([2*f(4, :) - 4*u(5, :); 2*f(5, :) + 4*u(4, :); 2*f(6, :); -2*u(4:6, :)], 1, [])/N;    % gradient of C
end

function [U, T, rho] = changed(U, T, rho, step, gap, Phi, speed)
[~, N, M] = size(U);
dU = reshape(step(1:6*N), 6, N);
for j = 1:M
    U(:, :, j) = U(:, :, j) + dU;
    dU = reshape(pagemtimes(Phi(:, :, :, j), reshape(dU, 6, 1, N)), 6, N) + speed(:, :, j)*step(end-1) + gap(:, :, j);
end
T = T + step(end-1);  rho = rho + step(end);
end

function C = mean_jacobi(u, mu)
C = mean(arrayfun(@(i) jacobi(u(:, i), mu), 1:size(u, 2)));
end

''' + _REST_M.split("%% Functions\n")[1]
