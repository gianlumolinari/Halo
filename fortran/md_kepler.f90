! Two-body tools: universal-variable Kepler propagation, Izzo's Lambert solver
! with multi-revolution branches, and gravity-assist relations.
module md_kepler
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use md_kinds, only: dp, pi, twopi
  implicit none
  private
  public :: stumpff, kepler_uv, lambert_izzo, lambert_best, cross3, &
       fb_prop, fb_vel_maxturn, fb_vel_rp

contains

  pure function cross3(a, b) result(c)
    real(dp), intent(in) :: a(3), b(3)
    real(dp) :: c(3)
    c = [a(2) * b(3) - a(3) * b(2), a(3) * b(1) - a(1) * b(3), a(1) * b(2) - a(2) * b(1)]
  end function cross3

  ! Stumpff functions C(z), S(z). Cutoff 0.1 with 8-term Horner series avoids
  ! cancellation near z = 0 (at |z| = 0.1, truncation error is < 5e-21).
  pure subroutine stumpff(z, c, s)
    real(dp), intent(in) :: z
    real(dp), intent(out) :: c, s
    real(dp) :: sz
    if (z > 0.1_dp) then
       sz = sqrt(z)
       c = (1.0_dp - cos(sz)) / z
       s = (sz - sin(sz)) / (sz * z)
    else if (z < -0.1_dp) then
       sz = sqrt(-z)
       c = (cosh(sz) - 1.0_dp) / (-z)
       s = (sinh(sz) - sz) / (sz * (-z))
    else
       c = 0.5_dp + z * (-1.0_dp / 24.0_dp + z * (1.0_dp / 720.0_dp + z * (-1.0_dp / 40320.0_dp + &
            z * (1.0_dp / 3628800.0_dp + z * (-1.0_dp / 479001600.0_dp + z * (1.0_dp / 87178291200.0_dp - &
            z / 20922789888000.0_dp))))))
       s = 1.0_dp / 6.0_dp + z * (-1.0_dp / 120.0_dp + z * (1.0_dp / 5040.0_dp + z * (-1.0_dp / 362880.0_dp + &
            z * (1.0_dp / 39916800.0_dp + z * (-1.0_dp / 6227020800.0_dp + z * (1.0_dp / 1307674368000.0_dp - &
            z / 355687428096000.0_dp))))))
    end if
  end subroutine stumpff

  ! Universal-variable propagation of (r0, v0) by dt. ierr /= 0 on failure.
  pure subroutine kepler_uv(r0, v0, dt, mu, r, v, ierr)
    real(dp), intent(in) :: r0(3), v0(3), dt, mu
    real(dp), intent(out) :: r(3), v(3)
    integer, intent(out) :: ierr
    real(dp) :: r0n, v0n, sigma0, alpha, smu, chi, z, c, s, rn, fx, f, g, fd, gd, dtr, per, a, denom, dchi
    real(dp) :: lo, hi, sgn
    integer :: it
    logical :: ok
    ierr = 0
    r = r0; v = v0
    r0n = norm2(r0); v0n = norm2(v0)
    if (r0n <= tiny(1.0_dp) .or. mu <= 0.0_dp .or. .not. ieee_is_finite(dt)) then
       ierr = 2
       return
    end if
    if (dt == 0.0_dp) return
    smu = sqrt(mu)
    sigma0 = dot_product(r0, v0) / smu
    alpha = 2.0_dp / r0n - v0n * v0n / mu
    dtr = dt
    if (alpha > 1.0e-12_dp) then
       per = twopi / sqrt(mu * alpha**3)
       dtr = dt - per * aint(dt / per)
       chi = smu * dtr * alpha
    else if (alpha < -1.0e-12_dp) then
       a = 1.0_dp / alpha
       denom = dot_product(r0, v0) + sign(1.0_dp, dtr) * sqrt(-mu * a) * (1.0_dp - r0n * alpha)
       if (abs(denom) <= tiny(1.0_dp)) then
          chi = smu * dtr / r0n
       else
          chi = sign(1.0_dp, dtr) * sqrt(-a) * log(max(1.0e-300_dp, (-2.0_dp * mu * alpha * dtr) / denom))
       end if
    else
       chi = smu * dtr / r0n
    end if
    ! Safeguarded Newton. F(chi) = sqrt(mu) (t(chi) - dt) increases with chi
    ! (dF/dchi = r > 0), so the root is bracketed between chi = 0 and a point
    ! where F has the sign of dt; a Newton step that leaves the bracket, or a
    ! point where F overflows, is replaced by the midpoint.
    sgn = sign(1.0_dp, dtr)
    lo = 0.0_dp
    if (alpha > 1.0e-12_dp) then
       hi = sgn * twopi / sqrt(alpha)               ! one full revolution
    else
       if (.not. ieee_is_finite(chi) .or. chi * sgn <= 0.0_dp) chi = sgn * smu * abs(dtr) / r0n
       hi = chi
       do it = 1, 200
          call uv_f(hi, fx, rn, ok)
          if (.not. ok) exit                        ! overflow: beyond the root
          if (sgn * fx >= 0.0_dp) exit
          lo = hi
          hi = 2.0_dp * hi
       end do
    end if
    if (.not. ieee_is_finite(chi) .or. (chi - lo) * sgn <= 0.0_dp .or. (hi - chi) * sgn <= 0.0_dp) &
         chi = 0.5_dp * (lo + hi)
    do it = 1, 300
       call uv_f(chi, fx, rn, ok)
       if (.not. ok) then
          hi = chi
          chi = 0.5_dp * (lo + hi)
          cycle
       end if
       if (sgn * fx > 0.0_dp) then
          hi = chi
       else
          lo = chi
       end if
       dchi = chi
       if (rn > 0.0_dp) then
          chi = chi - fx / rn
       else
          chi = hi                                   ! forces the midpoint below
       end if
       if (.not. ieee_is_finite(chi) .or. (chi - lo) * sgn <= 0.0_dp .or. (hi - chi) * sgn <= 0.0_dp) &
            chi = 0.5_dp * (lo + hi)
       if (abs(chi - dchi) <= 1.0e-14_dp * max(1.0_dp, abs(chi))) exit
       if (abs(hi - lo) <= 4.0_dp * epsilon(1.0_dp) * max(1.0_dp, abs(chi))) exit
    end do
    if (it > 300) ierr = 1
    z = alpha * chi * chi
    call stumpff(z, c, s)
    f = 1.0_dp - chi * chi / r0n * c
    g = dtr - chi**3 / smu * s
    r = f * r0 + g * v0
    rn = norm2(r)
    if (rn <= tiny(1.0_dp) .or. .not. ieee_is_finite(rn)) then
       ierr = 1
       return
    end if
    fd = smu / (rn * r0n) * chi * (z * s - 1.0_dp)
    gd = 1.0_dp - chi * chi / rn * c
    v = fd * r0 + gd * v0
  contains
    ! F and dF/dchi = r at x; ok is false where they are not finite.
    pure subroutine uv_f(x, fv, rv, good)
      real(dp), intent(in) :: x
      real(dp), intent(out) :: fv, rv
      logical, intent(out) :: good
      real(dp) :: zz, cc, ss
      fv = 0.0_dp; rv = 0.0_dp
      zz = alpha * x * x
      good = ieee_is_finite(zz) .and. zz >= -4.0e4_dp
      if (.not. good) return
      call stumpff(zz, cc, ss)
      rv = x * x * cc + sigma0 * x * (1.0_dp - zz * ss) + r0n * (1.0_dp - zz * cc)
      fv = sigma0 * x * x * cc + (1.0_dp - r0n * alpha) * x**3 * ss + r0n * x - smu * dtr
      good = ieee_is_finite(rv) .and. ieee_is_finite(fv)
    end subroutine uv_f
  end subroutine kepler_uv

  ! ---------------------------------------------------------------- Lambert
  pure real(dp) function hyp2f1b(z)
    real(dp), intent(in) :: z
    real(dp) :: sj, cj
    integer :: j
    sj = 1.0_dp; cj = 1.0_dp
    do j = 0, 1000
       cj = cj * (3.0_dp + j) * (1.0_dp + j) / (2.5_dp + j) * z / (j + 1)
       sj = sj + cj
       if (abs(cj) < 1.0e-14_dp) exit
    end do
    hyp2f1b = sj
  end function hyp2f1b

  pure subroutine x2tof2(lam, x, n, tof)
    real(dp), intent(in) :: lam, x
    integer, intent(in) :: n
    real(dp), intent(out) :: tof
    real(dp) :: a, alfa, beta
    a = 1.0_dp / (1.0_dp - x * x)
    if (a > 0.0_dp) then
       alfa = 2.0_dp * acos(x)
       beta = 2.0_dp * asin(sqrt(lam * lam / a))
       if (lam < 0.0_dp) beta = -beta
       tof = a * sqrt(a) * ((alfa - sin(alfa)) - (beta - sin(beta)) + 2.0_dp * pi * n) / 2.0_dp
    else
       alfa = 2.0_dp * acosh(x)
       beta = 2.0_dp * asinh(sqrt(-lam * lam / a))
       if (lam < 0.0_dp) beta = -beta
       tof = -a * sqrt(-a) * ((beta - sinh(beta)) - (alfa - sinh(alfa))) / 2.0_dp
    end if
  end subroutine x2tof2

  pure subroutine x2tof(lam, x, n, tof)
    real(dp), intent(in) :: lam, x
    integer, intent(in) :: n
    real(dp), intent(out) :: tof
    real(dp) :: dist, kk, e, rho, z, eta, s1, q, y, g, d, l, f
    dist = abs(x - 1.0_dp)
    if (dist < 0.2_dp .and. dist > 0.01_dp) then
       call x2tof2(lam, x, n, tof)
       return
    end if
    kk = lam * lam
    e = x * x - 1.0_dp
    rho = abs(e)
    z = sqrt(1.0_dp + kk * e)
    if (dist < 0.01_dp) then
       eta = z - lam * x
       s1 = 0.5_dp * (1.0_dp - lam - x * eta)
       q = 4.0_dp / 3.0_dp * hyp2f1b(s1)
       tof = (eta**3 * q + 4.0_dp * lam * eta) / 2.0_dp + n * pi / rho**1.5_dp
    else
       y = sqrt(rho)
       g = x * z - lam * e
       if (e < 0.0_dp) then
          l = acos(max(-1.0_dp, min(1.0_dp, g)))
          d = n * pi + l
       else
          f = y * (z - lam * x)
          d = log(f + g)
       end if
       tof = (x - lam * z - d / y) / e
    end if
  end subroutine x2tof

  pure subroutine dtdx(lam, x, t, dt, ddt, dddt)
    real(dp), intent(in) :: lam, x, t
    real(dp), intent(out) :: dt, ddt, dddt
    real(dp) :: l2, l3, umx2, y, y2, y3
    l2 = lam * lam; l3 = l2 * lam
    umx2 = 1.0_dp - x * x
    y = sqrt(1.0_dp - l2 * umx2)
    y2 = y * y; y3 = y2 * y
    dt = 1.0_dp / umx2 * (3.0_dp * t * x - 2.0_dp + 2.0_dp * l3 * x / y)
    ddt = 1.0_dp / umx2 * (3.0_dp * t + 5.0_dp * x * dt + 2.0_dp * (1.0_dp - l2) * l3 / y3)
    dddt = 1.0_dp / umx2 * (7.0_dp * x * ddt + 8.0_dp * dt - 6.0_dp * (1.0_dp - l2) * l2 * l3 * x / y3 / y2)
  end subroutine dtdx

  pure subroutine householder(lam, t, x0, n, eps, itmax, x)
    real(dp), intent(in) :: lam, t, x0, eps
    integer, intent(in) :: n, itmax
    real(dp), intent(out) :: x
    real(dp) :: tof, dt, ddt, dddt, delta, dt2, xnew, err
    integer :: it
    x = x0
    err = 1.0_dp
    it = 0
    do while (err > eps .and. it < itmax)
       call x2tof(lam, x, n, tof)
       call dtdx(lam, x, tof, dt, ddt, dddt)
       delta = tof - t
       dt2 = dt * dt
       xnew = x - delta * (dt2 - delta * ddt / 2.0_dp) / (dt * (dt2 - delta * ddt) + dddt * delta * delta / 6.0_dp)
       err = abs(x - xnew)
       x = xnew
       it = it + 1
    end do
  end subroutine householder

  ! Izzo (2015). Returns nsol solutions: index 1 is zero-rev, then for each
  ! revolution count N the left (2N) and right (2N+1) branches.
  pure subroutine lambert_izzo(r1, r2, tof, mu, cw, maxrev, v1, v2, nsol, ierr)
    real(dp), intent(in) :: r1(3), r2(3), tof, mu
    logical, intent(in) :: cw
    integer, intent(in) :: maxrev
    real(dp), intent(out) :: v1(3, 2 * maxrev + 1), v2(3, 2 * maxrev + 1)
    integer, intent(out) :: nsol, ierr
    real(dp) :: c, rr1, rr2, s, ir1(3), ir2(3), ih(3), it1(3), it2(3), lam, l2, l3, t
    real(dp) :: t00, t0, t1, dt, ddt, dddt, xold, xnew, tmin, err, gam, rho, sig, y, vr1, vr2, vt
    real(dp) :: x(2 * maxrev + 1), tmp
    integer :: nmax, it, i
    v1 = 0.0_dp; v2 = 0.0_dp; nsol = 0; ierr = 0
    if (tof <= 0.0_dp .or. mu <= 0.0_dp) then
       ierr = 1
       return
    end if
    c = norm2(r2 - r1)
    rr1 = norm2(r1); rr2 = norm2(r2)
    if (rr1 <= tiny(1.0_dp) .or. rr2 <= tiny(1.0_dp) .or. c <= tiny(1.0_dp)) then
       ierr = 2
       return
    end if
    s = (c + rr1 + rr2) / 2.0_dp
    ir1 = r1 / rr1; ir2 = r2 / rr2
    ih = cross3(ir1, ir2)
    if (norm2(ih) <= 1.0e-15_dp) then
       ierr = 2
       return
    end if
    ih = ih / norm2(ih)
    l2 = 1.0_dp - c / s
    lam = sqrt(max(0.0_dp, l2))
    if (ih(3) < 0.0_dp) then
       lam = -lam
       it1 = cross3(ir1, ih); it2 = cross3(ir2, ih)
    else
       it1 = cross3(ih, ir1); it2 = cross3(ih, ir2)
    end if
    it1 = it1 / norm2(it1); it2 = it2 / norm2(it2)
    if (cw) then
       lam = -lam; it1 = -it1; it2 = -it2
    end if
    l3 = lam * l2
    t = sqrt(2.0_dp * mu / s**3) * tof

    nmax = int(t / pi)
    t00 = acos(lam) + lam * sqrt(1.0_dp - l2)
    t0 = t00 + nmax * pi
    t1 = 2.0_dp / 3.0_dp * (1.0_dp - l3)
    if (nmax > 0) then
       if (t < t0) then
          it = 0; err = 1.0_dp; tmin = t0; xold = 0.0_dp; xnew = 0.0_dp
          do
             call dtdx(lam, xold, tmin, dt, ddt, dddt)
             if (dt /= 0.0_dp) xnew = xold - dt * ddt / (ddt * ddt - dt * dddt / 2.0_dp)
             err = abs(xold - xnew)
             if (err < 1.0e-13_dp .or. it > 12) exit
             call x2tof(lam, xnew, nmax, tmin)
             xold = xnew
             it = it + 1
          end do
          if (tmin > t) nmax = nmax - 1
       end if
    end if
    nmax = min(maxrev, nmax)

    if (t >= t00) then
       x(1) = -(t - t00) / (t - t00 + 4.0_dp)
    else if (t <= t1) then
       x(1) = t1 * (t1 - t) / (2.0_dp / 5.0_dp * (1.0_dp - l2 * l3) * t) + 1.0_dp
    else
       x(1) = (t / t00)**(0.69314718055994529_dp / log(t1 / t00)) - 1.0_dp
    end if
    call householder(lam, t, x(1), 0, 1.0e-12_dp, 25, x(1))
    do i = 1, nmax
       tmp = ((i * pi + pi) / (8.0_dp * t))**(2.0_dp / 3.0_dp)
       x(2 * i) = (tmp - 1.0_dp) / (tmp + 1.0_dp)
       call householder(lam, t, x(2 * i), i, 1.0e-12_dp, 25, x(2 * i))
       tmp = ((8.0_dp * t) / (i * pi))**(2.0_dp / 3.0_dp)
       x(2 * i + 1) = (tmp - 1.0_dp) / (tmp + 1.0_dp)
       call householder(lam, t, x(2 * i + 1), i, 1.0e-12_dp, 25, x(2 * i + 1))
    end do
    nsol = 2 * nmax + 1

    gam = sqrt(mu * s / 2.0_dp)
    rho = (rr1 - rr2) / c
    sig = sqrt(max(0.0_dp, 1.0_dp - rho * rho))
    do i = 1, nsol
       y = sqrt(1.0_dp - l2 + l2 * x(i) * x(i))
       vr1 = gam * ((lam * y - x(i)) - rho * (lam * y + x(i))) / rr1
       vr2 = -gam * ((lam * y - x(i)) + rho * (lam * y + x(i))) / rr2
       vt = gam * sig * (y + lam * x(i))
       v1(:, i) = vr1 * ir1 + vt / rr1 * it1
       v2(:, i) = vr2 * ir2 + vt / rr2 * it2
    end do
  end subroutine lambert_izzo

  ! Best Lambert branch for a weighted v-infinity cost w1 |v1 - vb1| + w2 |v2 - vb2|.
  pure subroutine lambert_best(r1, vb1, r2, vb2, tof, mu, maxrev, w1, w2, v1, v2, isol, cost)
    real(dp), intent(in) :: r1(3), vb1(3), r2(3), vb2(3), tof, mu, w1, w2
    integer, intent(in) :: maxrev
    real(dp), intent(out) :: v1(3), v2(3), cost
    integer, intent(out) :: isol
    real(dp) :: va(3, 2 * maxrev + 1), vb(3, 2 * maxrev + 1), cc
    integer :: nsol, ierr, i
    isol = 0; cost = huge(1.0_dp); v1 = 0.0_dp; v2 = 0.0_dp
    call lambert_izzo(r1, r2, tof, mu, .false., maxrev, va, vb, nsol, ierr)
    if (ierr /= 0) return
    do i = 1, nsol
       cc = w1 * norm2(va(:, i) - vb1) + w2 * norm2(vb(:, i) - vb2)
       if (cc /= cc) cycle
       if (cc < cost) then
          cost = cc; isol = i; v1 = va(:, i); v2 = vb(:, i)
       end if
    end do
  end subroutine lambert_best

  ! ---------------------------------------------------------------- flybys
  ! Unpowered flyby: rotate v_inf_in by the turn angle set by rp, about the
  ! B-plane angle beta (pykep convention for the reference axes).
  pure subroutine fb_prop(vin, vpla, rp, beta, mu, vout)
    real(dp), intent(in) :: vin(3), vpla(3), rp, beta, mu
    real(dp), intent(out) :: vout(3)
    real(dp) :: vrel(3), vr, ecc, delta, ih(3), jh(3), kh(3), jn, ref(3)
    vrel = vin - vpla
    vr = norm2(vrel)
    if (vr <= tiny(1.0_dp) .or. mu <= 0.0_dp .or. rp <= 0.0_dp) then
       vout = vpla
       return
    end if
    ecc = 1.0_dp + rp / mu * vr * vr
    delta = 2.0_dp * asin(min(1.0_dp, 1.0_dp / ecc))
    ih = vrel / vr
    jh = cross3(ih, vpla)
    jn = norm2(jh)
    if (jn <= 1.0e-14_dp * max(1.0_dp, norm2(vpla))) then
       ref = [0.0_dp, 0.0_dp, 1.0_dp]
       if (abs(ih(3)) > 0.9_dp) ref = [0.0_dp, 1.0_dp, 0.0_dp]
       jh = cross3(ih, ref)
       jn = norm2(jh)
    end if
    jh = jh / jn
    kh = cross3(ih, jh)
    vout = vpla + vr * cos(delta) * ih + vr * cos(beta) * sin(delta) * jh + vr * sin(beta) * sin(delta) * kh
  end subroutine fb_prop

  ! Powered flyby, max-turn model: if the required turn exceeds the maximum
  ! turn at rp_min, the excess is paid as a vector Delta-v; otherwise only the
  ! magnitude change. (Matches pykep's fb_vel, used by the optimisation gym.)
  pure real(dp) function fb_vel_maxturn(vin, vout, mu, rpmin) result(dv)
    real(dp), intent(in) :: vin(3), vout(3), mu, rpmin
    real(dp) :: vin2, vout2, emin, alpha, amax
    vin2 = dot_product(vin, vin); vout2 = dot_product(vout, vout)
    if (vin2 <= tiny(1.0_dp) .or. vout2 <= tiny(1.0_dp)) then
       dv = abs(sqrt(max(0.0_dp, vout2)) - sqrt(max(0.0_dp, vin2)))
       return
    end if
    emin = 1.0_dp + rpmin / mu * vin2
    alpha = acos(max(-1.0_dp, min(1.0_dp, dot_product(vin, vout) / sqrt(vin2 * vout2))))
    amax = 2.0_dp * asin(min(1.0_dp, 1.0_dp / emin))
    if (alpha > amax) then
       dv = sqrt(max(0.0_dp, vout2 + vin2 - 2.0_dp * sqrt(vout2 * vin2) * cos(alpha - amax)))
    else
       dv = abs(sqrt(vout2) - sqrt(vin2))
    end if
  end function fb_vel_maxturn

  ! Powered flyby with a periapsis burn: solve
  !   delta = asin(1/e-) + asin(1/e+),  e(+/-) = 1 + rp v(+/-)^2 / mu
  ! for rp by Newton, then dv = |sqrt(v+^2 + 2mu/rp) - sqrt(v-^2 + 2mu/rp)|.
  pure subroutine fb_vel_rp(vin, vout, mu, dv, rp)
    real(dp), intent(in) :: vin(3), vout(3), mu
    real(dp), intent(out) :: dv, rp
    real(dp) :: a, b, delta, f, df, ea, eb, rpn, sa, sb
    integer :: it
    a = dot_product(vin, vin); b = dot_product(vout, vout)
    if (a <= tiny(1.0_dp) .or. b <= tiny(1.0_dp) .or. mu <= 0.0_dp) then
       rp = 1.0e30_dp
       dv = abs(sqrt(max(0.0_dp, b)) - sqrt(max(0.0_dp, a)))
       return
    end if
    delta = acos(max(-1.0_dp, min(1.0_dp, dot_product(vin, vout) / sqrt(a * b))))
    if (delta <= 1.0e-14_dp) then
       rp = 1.0e30_dp
       dv = abs(sqrt(b) - sqrt(a))
       return
    end if
    if (delta >= pi - 1.0e-14_dp) then
       rp = 1.0e-12_dp
       dv = abs(sqrt(b + 2.0_dp * mu / rp) - sqrt(a + 2.0_dp * mu / rp))
       return
    end if
    rp = mu / max(a, b)                      ! initial guess: e ~ 2
    do it = 1, 60
       ea = 1.0_dp + rp * a / mu; eb = 1.0_dp + rp * b / mu
       sa = sqrt(max(tiny(1.0_dp), ea * ea - 1.0_dp))
       sb = sqrt(max(tiny(1.0_dp), eb * eb - 1.0_dp))
       f = asin(min(1.0_dp, 1.0_dp / ea)) + asin(min(1.0_dp, 1.0_dp / eb)) - delta
       df = -(a / mu) / (ea * sa) - (b / mu) / (eb * sb)
       if (abs(df) <= tiny(1.0_dp)) exit
       rpn = rp - f / df
       if (rpn <= 0.0_dp) rpn = 0.5_dp * rp
       if (abs(rpn - rp) < 1.0e-13_dp * rp) then
          rp = rpn
          exit
       end if
       rp = rpn
    end do
    dv = abs(sqrt(b + 2.0_dp * mu / rp) - sqrt(a + 2.0_dp * mu / rp))
  end subroutine fb_vel_rp

end module md_kepler
