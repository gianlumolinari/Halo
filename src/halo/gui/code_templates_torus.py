"""Scripts for a torus from its partial differential equation (method "Whole torus" of the tab Tori)."""

SURFACE_PY = '''# <<title>>
# The whole torus at once: a surface u(theta0, theta1) with w0 du/dtheta0 + w1 du/dtheta1 = f(u). No trajectory is flown.
# Method: Schilder, Osinga and Vogt (2005); Baresi, Olikara and Scheeres (2018), with Fourier derivatives.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 1. The system: <<p1>> and <<p2>>
mu = <<mu>>          # mass of <<p2>> over the total mass
L_km = <<lstar>>     # unit of length: the distance between the two bodies [km]
T_s = <<tstar>>      # unit of time [s]: the two bodies go round once in 2 pi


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
    """Matrix that takes the derivative of a Fourier series given at N points of a turn (N odd)."""
    k, th = np.arange(1, N // 2 + 1), 2 * np.pi * np.arange(N) / N
    return -2 / N * (k * np.sin(k * (th[:, None, None] - th[None, :, None]))).sum(-1)


# 3. The periodic orbit and the motion around it: a multiplier exp(i alpha) of the monodromy matrix, and its eigenvector w
x0 = np.array(<<x0>>)
T0 = <<T0>>
C0 = jacobi(x0)
lam, W = np.linalg.eig(flow(x0, T0)[1])
which = np.argmin(abs(lam - np.exp(1j * <<alpha>>)))
alpha, w = np.angle(lam[which]), W[:, which]

# 4. The surface of the linear motion: <<N0>> points along the orbit, <<N1>> around it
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
    """Root of the mean squared distance from the middle of a curve."""
    return np.sqrt(np.mean(np.sum((u[:, :3] - u[:, :3].mean(0))**2, axis=1)))


# 5. Newton's method, for a torus that grows in <<steps>> steps
size = <<size_km>> / L_km
S = np.zeros((6, 6))                       # symplectic form: S du/dtheta are the two combinations that the equations repeat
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
        J = np.zeros((n + 4, n + 4))       # columns: all states, w0, w1, and two factors that end at zero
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

# 7. The torus, and an orbit on it: both angles grow evenly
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
% The whole torus at once: a surface u(theta0, theta1) with w0 du/dtheta0 + w1 du/dtheta1 = f(u). No trajectory is flown.
% Method: Schilder, Osinga and Vogt (2005); Baresi, Olikara and Scheeres (2018), with Fourier derivatives.
clear; close all

%% 1. The system: <<p1>> and <<p2>>
mu = <<mu>>;         % mass of <<p2>> over the total mass
L_km = <<lstar>>;    % unit of length: the distance between the two bodies [km]
T_s = <<tstar>>;     % unit of time [s]: the two bodies go round once in 2 pi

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
        % columns: all states, w0, w1, and two factors that end at zero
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
% Matrix that takes the derivative of a Fourier series given at N points of a turn (N odd)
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
