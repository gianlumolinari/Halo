! Vector fields f(t, x) and Jacobians A(t, x) for every dynamical model.
!
! Each model is selected by an integer id and a flat parameter array p, so the
! integrator and the OpenMP batch drivers need no procedure pointers.
!
!   MODEL_TWOBODY = 1   p = [mu]
!   MODEL_CR3BP   = 2   p = [mu]                       (barycentric rotating frame)
!   MODEL_BCP     = 3   p = [mu, mS, aS, wS, thS0]     (Earth-Moon rotating frame)
!   MODEL_NBODY   = 4   p = [mu0, slot, nb, mu_1..mu_nb, isun, ksrp,
!                            J2, R, kx, ky, kz, fig,
!                            shadow_mode, r_occ, r_sun, grav_slot]
!   MODEL_BCP_SB1 = 5   p = [mu, mE, mM, aEM, wEM, th0]   (Sun-B1 rotating frame)
!   MODEL_ER3BP   = 6   p = [mu, e]                    (Szebehely pulsating-rotating,
!                       independent variable is true anomaly nu)
!   MODEL_ER4BP   = 7   p = [mu, e, split, m, a4, e4, n4, M4, P4(3), Q4(3)]
!                       (as MODEL_ER3BP, with a further body on an ellipse of any inclination)
!   MODEL_HILL    = 8   p = [0]                        (Hill's problem, centred on the smaller body)
!
! For MODEL_ER4BP the unit of length is the semi-major axis of the pair and the pulsating length is
! rho = (1 - e^2)/(1 + e cos nu). The further orbit has semi-major axis a4, eccentricity e4, mean motion n4 (in units
! of the pair's), mean anomaly M4 at nu = 0, P4 and Q4 are the unit vectors to its periapsis and 90 degrees ahead,
! along the axes (periapsis, 90 degrees ahead, normal) of the pair's own orbit.
!   split = 0: the body, of mass m (that of the pair is 1), goes round the barycentre of the pair and attracts it
!   split = 1: the orbit is that of the two bodies of which the second primary consists; m is the part of its mass
!              that is in the smaller one, and the orbit is that of the smaller one relative to the larger one
!
! For MODEL_NBODY:
!   - isun, ksrp optional: cannonball SRP, a = nu * ksrp (r - r_sun)/|r - r_sun|^3
!   - J2, R, kx, ky, kz optional: zonal J2 with fixed pole k
!   - fig optional: fig /= 0 adds the "figure" acceleration of the central body
!   - shadow_mode optional (0: none, 1: cylindrical, 2: conical dual-cone per
!     Montenbruck & Gill eqs. 3.85-3.93), with occulting body radius r_occ and
!     solar radius r_sun in model length units
!   - grav_slot optional (>0: spherical-harmonic gravity field slot in md_gravity)
!
! The state is x(1:6) = (r, v). With nx = 42, x(7:42) holds the 6x6 STM
! column-major, and dPhi/dt = A Phi is appended.
module md_models
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use md_kinds, only: dp
  use md_ephem, only: ephem_pos
  use md_gravity, only: grav_eval
  implicit none
  private
  public :: rhs, accel, MODEL_TWOBODY, MODEL_CR3BP, MODEL_BCP, MODEL_NBODY, MODEL_BCP_SB1, MODEL_ER3BP, &
            MODEL_ER4BP, MODEL_HILL

  integer, parameter :: MODEL_TWOBODY = 1, MODEL_CR3BP = 2, MODEL_BCP = 3, MODEL_NBODY = 4
  integer, parameter :: MODEL_BCP_SB1 = 5, MODEL_ER3BP = 6, MODEL_ER4BP = 7, MODEL_HILL = 8
  real(dp), parameter :: PI = 3.1415926535897932384626433832795_dp

contains

  ! Point-mass term -m (r - c)/|r - c|^3 and its gradient m (3 dd^T/d^5 - I/d^3).
  pure subroutine pm_term(m, d, a, G, want)
    real(dp), intent(in) :: m, d(3)
    real(dp), intent(inout) :: a(3), G(3,3)
    logical, intent(in) :: want
    real(dp) :: r2, r3, r5, inv_r3, inv_r5
    integer :: i, j
    r2 = d(1)*d(1) + d(2)*d(2) + d(3)*d(3)
    if (r2 <= tiny(1.0_dp)) then
       a = ieee_value(0.0_dp, ieee_quiet_nan)
       if (want) G = ieee_value(0.0_dp, ieee_quiet_nan)
       return
    end if
    r3 = r2 * sqrt(r2)
    a = a - m * d / r3
    if (want) then
       inv_r3 = 1.0_dp / r3
       r5 = r3 * r2
       if (r5 > tiny(1.0_dp)) then
          inv_r5 = 3.0_dp * m / r5
          do j = 1, 3
             do i = 1, 3
                G(i,j) = G(i,j) + inv_r5 * d(i) * d(j)
             end do
             G(j,j) = G(j,j) - m * inv_r3
          end do
       else
          G = ieee_value(0.0_dp, ieee_quiet_nan)
       end if
    end if
  end subroutine pm_term

  ! Third-body acceleration -m [(r - rj)/|r - rj|^3 + rj/|rj|^3] and gradient.
  ! Uses Battin's f(q) when |r| < 0.5 |rj| to avoid catastrophic cancellation
  ! between the direct and indirect terms (e.g. LEO/LLO perturbed by Sun/planets).
  pure subroutine pm_thirdbody(m, r, rj, a, G, want)
    real(dp), intent(in) :: m, r(3), rj(3)
    real(dp), intent(inout) :: a(3), G(3,3)
    logical, intent(in) :: want
    real(dp) :: r2, rj2, d(3), d2, d3, inv_d3, inv_d5, q, s1q, fq, rj3
    integer :: i, j
    d = r - rj
    d2 = d(1)*d(1) + d(2)*d(2) + d(3)*d(3)
    rj2 = rj(1)*rj(1) + rj(2)*rj(2) + rj(3)*rj(3)
    if (d2 <= tiny(1.0_dp) .or. rj2 <= tiny(1.0_dp)) then
       a = ieee_value(0.0_dp, ieee_quiet_nan)
       if (want) G = ieee_value(0.0_dp, ieee_quiet_nan)
       return
    end if
    d3 = d2 * sqrt(d2)
    inv_d3 = 1.0_dp / d3
    r2 = r(1)*r(1) + r(2)*r(2) + r(3)*r(3)
    if (r2 < 0.25_dp * rj2) then
       q = dot_product(r, r - 2.0_dp * rj) / rj2
       s1q = (1.0_dp + q) * sqrt(1.0_dp + q)
       fq = q * (3.0_dp + 3.0_dp * q + q * q) / (1.0_dp + s1q)
       a = a - m * inv_d3 * (r + fq * rj)
    else
       rj3 = rj2 * sqrt(rj2)
       a = a - m * (d * inv_d3 + rj / rj3)
    end if
    if (want) then
       if (d3 * d2 > tiny(1.0_dp)) then
          inv_d5 = 3.0_dp * m / (d3 * d2)
          do j = 1, 3
             do i = 1, 3
                G(i,j) = G(i,j) + inv_d5 * d(i) * d(j)
             end do
             G(j,j) = G(j,j) - m * inv_d3
          end do
       else
          G = ieee_value(0.0_dp, ieee_quiet_nan)
       end if
    end if
  end subroutine pm_thirdbody

  ! Mean anomaly at the true anomaly nu, without jumps: E = nu - 2 atan(b sin nu/(1 + b cos nu)), b = e/(1 + sqrt(1 - e^2)).
  pure real(dp) function mean_of_true(nu, e) result(M)
    real(dp), intent(in) :: nu, e
    real(dp) :: b, EE
    b = e / (1.0_dp + sqrt(1.0_dp - e * e))
    EE = nu - 2.0_dp * atan2(b * sin(nu), 1.0_dp + b * cos(nu))
    M = EE - e * sin(EE)
  end function mean_of_true

  ! Kepler's equation E - e sin E = M by Newton's method; M is brought to [-pi, pi], where the start E = M + 0.85 e sign(sin M)
  ! converges for every e < 1.
  pure real(dp) function ecc_of_mean(M, e) result(EE)
    real(dp), intent(in) :: M, e
    real(dp) :: Mw, d
    integer :: it
    Mw = modulo(M + PI, 2.0_dp * PI) - PI
    EE = Mw + 0.85_dp * e * sign(1.0_dp, Mw)
    do it = 1, 60
       d = (EE - e * sin(EE) - Mw) / (1.0_dp - e * cos(EE))
       EE = EE - d
       if (abs(d) < 1.0e-15_dp * max(1.0_dp, abs(EE))) exit
    end do
  end function ecc_of_mean

  ! Place of the further body of MODEL_ER4BP at the true anomaly nu, in the pulsating-rotating axes and units.
  pure subroutine er4bp_body(p, nu, u)
    real(dp), intent(in) :: p(:), nu
    real(dp), intent(out) :: u(3)
    real(dp) :: M4, E4, X(3), rho, c, s
    M4 = p(8) + p(7) * mean_of_true(nu, p(2))
    E4 = ecc_of_mean(M4, p(6))
    X = p(5) * ((cos(E4) - p(6)) * p(9:11) + sqrt(1.0_dp - p(6) * p(6)) * sin(E4) * p(12:14))
    c = cos(nu)
    s = sin(nu)
    rho = (1.0_dp - p(2) * p(2)) / (1.0_dp + p(2) * c)
    u = [c * X(1) + s * X(2), -s * X(1) + c * X(2), X(3)] / rho
  end subroutine er4bp_body

  ! Zonal J2 acceleration of a body with GM mu, radius rb and unit pole k:
  ! a = -(3/2) J2 mu rb^2 / r^5 [ (1 - 5 u^2/r^2) r + 2 u k ],  u = r . k
  pure subroutine j2_vec(mu, j2, rb, k, r, a)
    real(dp), intent(in) :: mu, j2, rb, k(3), r(3)
    real(dp), intent(out) :: a(3)
    real(dp) :: rn2, rn, u, c
    rn2 = dot_product(r, r)
    if (rn2 <= tiny(1.0_dp)) then
       a = ieee_value(0.0_dp, ieee_quiet_nan)
       return
    end if
    rn = sqrt(rn2)
    u = dot_product(r, k)
    c = -1.5_dp * j2 * mu * rb * rb / (rn2 * rn2 * rn)
    a = c * ((1.0_dp - 5.0_dp * u * u / rn2) * r + 2.0_dp * u * k)
  end subroutine j2_vec

  ! Zonal J2 acceleration and exact analytical gravity gradient da/dr.
  pure subroutine j2_term(mu, j2, rb, k, r, a, G, want)
    real(dp), intent(in) :: mu, j2, rb, k(3), r(3)
    real(dp), intent(inout) :: a(3), G(3,3)
    logical, intent(in) :: want
    real(dp) :: s, rn, u, u2s, c, c_rr, c_rk, alpha
    integer :: i, j
    s = dot_product(r, r)
    if (s <= tiny(1.0_dp)) then
       a = ieee_value(0.0_dp, ieee_quiet_nan)
       if (want) G = ieee_value(0.0_dp, ieee_quiet_nan)
       return
    end if
    rn = sqrt(s)
    u = dot_product(r, k)
    u2s = (u * u) / s
    alpha = 1.0_dp - 5.0_dp * u2s
    c = -1.5_dp * j2 * mu * rb * rb / (s * s * rn)
    a = a + c * (alpha * r + 2.0_dp * u * k)
    if (want) then
       c_rr = (35.0_dp * u2s - 5.0_dp) / s
       c_rk = -10.0_dp * u / s
       do j = 1, 3
          do i = 1, 3
             G(i, j) = G(i, j) + c * (c_rr * r(i) * r(j) + c_rk * (r(i) * k(j) + k(i) * r(j)) + 2.0_dp * k(i) * k(j))
          end do
          G(j, j) = G(j, j) + c * alpha
       end do
    end if
  end subroutine j2_term

  ! Eclipse shadow factor nu in [0, 1] due to central body (radius r_occ)
  ! occulting the Sun (radius r_sun) at position rsun relative to central body.
  ! mode = 1: cylindrical shadow; mode = 2: conical dual-cone (Montenbruck & Gill eqs. 3.85-3.93).
  pure real(dp) function srp_shadow_factor(mode, r, rsun, r_occ, r_sun) result(nu)
    integer, intent(in) :: mode
    real(dp), intent(in) :: r(3), rsun(3), r_occ, r_sun
    real(dp) :: s(3), sn, rn, rs_n, proj, perp2
    real(dp) :: a, b, c, cosc, x, y, area
    nu = 1.0_dp
    if (mode <= 0 .or. r_occ <= 0.0_dp) return
    rn = norm2(r)
    if (rn <= tiny(1.0_dp)) return
    if (mode == 1) then
       ! Cylindrical shadow behind central body (opposite to rsun)
       rs_n = norm2(rsun)
       if (rs_n <= tiny(1.0_dp)) return
       proj = dot_product(r, rsun) / rs_n
       if (proj < 0.0_dp) then
          perp2 = max(0.0_dp, rn * rn - proj * proj)
          if (perp2 < r_occ * r_occ) nu = 0.0_dp
       end if
       return
    end if
    ! Conical (dual-cone) shadow: spacecraft to Sun s = rsun - r, to body = -r
    s = rsun - r
    sn = norm2(s)
    if (sn <= r_sun .or. rn <= r_occ) then
       if (rn <= r_occ) nu = 0.0_dp
       return
    end if
    a = asin(min(1.0_dp, r_sun / sn))
    b = asin(min(1.0_dp, r_occ / rn))
    cosc = max(-1.0_dp, min(1.0_dp, -dot_product(r, s) / (rn * sn)))
    c = acos(cosc)
    if (c >= a + b) then
       nu = 1.0_dp
    else if (c <= abs(b - a)) then
       if (b >= a) then
          nu = 0.0_dp
       else
          nu = 1.0_dp - (b / a) * (b / a)
       end if
    else
       x = (c * c + a * a - b * b) / (2.0_dp * c)
       y = sqrt(max(0.0_dp, a * a - x * x))
       area = a * a * acos(max(-1.0_dp, min(1.0_dp, x / a))) + &
              b * b * acos(max(-1.0_dp, min(1.0_dp, (c - x) / b))) - c * y
       nu = max(0.0_dp, min(1.0_dp, 1.0_dp - area / (PI * a * a)))
    end if
  end function srp_shadow_factor

  ! Acceleration a(t, r, v), gradient G = da/dr and H = da/dv.
  subroutine accel(model, p, t, r, v, a, G, H, want)
    integer, intent(in) :: model
    real(dp), intent(in) :: p(:), t, r(3), v(3)
    real(dp), intent(out) :: a(3), G(3,3), H(3,3)
    logical, intent(in) :: want
    real(dp) :: mu, d(3), rs(3), th, ms, rj(3), b1(3), u(3), afig(3), rsun(3), kpole(3), j2v, j2r
    real(dp) :: ecc, ec, fac, a_om(3), G_om(3,3), nu_sh, r_occ, r_sun_u
    integer :: j, nb, slot, isun, sh_mode, gslot
    logical :: has_srp, has_j2, has_fig, have_rsun
    a = 0.0_dp; G = 0.0_dp; H = 0.0_dp
    select case (model)
    case (MODEL_TWOBODY)
       call pm_term(p(1), r, a, G, want)
    case (MODEL_CR3BP, MODEL_BCP)
       mu = p(1)
       d = [r(1) + mu, r(2), r(3)]
       call pm_term(1.0_dp - mu, d, a, G, want)
       d = [r(1) - 1.0_dp + mu, r(2), r(3)]
       call pm_term(mu, d, a, G, want)
       ! centrifugal and Coriolis terms
       a(1) = a(1) + r(1) + 2.0_dp * v(2)
       a(2) = a(2) + r(2) - 2.0_dp * v(1)
       if (want) then
          G(1,1) = G(1,1) + 1.0_dp
          G(2,2) = G(2,2) + 1.0_dp
          H(1,2) = 2.0_dp
          H(2,1) = -2.0_dp
       end if
       if (model == MODEL_BCP) then
          ms = p(2)
          th = p(5) + p(4) * t
          rs = p(3) * [cos(th), sin(th), 0.0_dp]
          call pm_thirdbody(ms, r, rs, a, G, want)
       end if
    case (MODEL_ER3BP)
       ! Szebehely pulsating-rotating coordinates, independent variable t = true anomaly nu
       mu = p(1)
       ecc = p(2)
       a_om = 0.0_dp; G_om = 0.0_dp
       d = [r(1) + mu, r(2), r(3)]
       call pm_term(1.0_dp - mu, d, a_om, G_om, want)
       d = [r(1) - 1.0_dp + mu, r(2), r(3)]
       call pm_term(mu, d, a_om, G_om, want)
       a_om(1) = a_om(1) + r(1)
       a_om(2) = a_om(2) + r(2)
       ec = ecc * cos(t)
       fac = 1.0_dp / (1.0_dp + ec)
       a(1) = 2.0_dp * v(2) + fac * a_om(1)
       a(2) = -2.0_dp * v(1) + fac * a_om(2)
       a(3) = fac * (a_om(3) - ec * r(3))
       if (want) then
          G_om(1, 1) = G_om(1, 1) + 1.0_dp
          G_om(2, 2) = G_om(2, 2) + 1.0_dp
          G = fac * G_om
          G(3, 3) = G(3, 3) - fac * ec
          H(1, 2) = 2.0_dp
          H(2, 1) = -2.0_dp
       end if
    case (MODEL_ER4BP)
       ! as MODEL_ER3BP; in these units the attraction of every body is multiplied by 1/(1 + e cos nu)
       mu = p(1)
       ecc = p(2)
       a_om = 0.0_dp; G_om = 0.0_dp
       call pm_term(1.0_dp - mu, [r(1) + mu, r(2), r(3)], a_om, G_om, want)
       call er4bp_body(p, t, u)
       b1 = [1.0_dp - mu, 0.0_dp, 0.0_dp]
       if (p(3) == 0.0_dp) then
          call pm_term(mu, r - b1, a_om, G_om, want)
          if (p(4) /= 0.0_dp) call pm_thirdbody(p(4), r, u, a_om, G_om, want)
       else
          call pm_term(mu * (1.0_dp - p(4)), r - (b1 - p(4) * u), a_om, G_om, want)
          call pm_term(mu * p(4), r - (b1 + (1.0_dp - p(4)) * u), a_om, G_om, want)
       end if
       a_om(1) = a_om(1) + r(1)
       a_om(2) = a_om(2) + r(2)
       ec = ecc * cos(t)
       fac = 1.0_dp / (1.0_dp + ec)
       a(1) = 2.0_dp * v(2) + fac * a_om(1)
       a(2) = -2.0_dp * v(1) + fac * a_om(2)
       a(3) = fac * (a_om(3) - ec * r(3))
       if (want) then
          G_om(1, 1) = G_om(1, 1) + 1.0_dp
          G_om(2, 2) = G_om(2, 2) + 1.0_dp
          G = fac * G_om
          G(3, 3) = G(3, 3) - fac * ec
          H(1, 2) = 2.0_dp
          H(2, 1) = -2.0_dp
       end if
    case (MODEL_HILL)
       call pm_term(1.0_dp, r, a, G, want)
       a(1) = a(1) + 3.0_dp * r(1) + 2.0_dp * v(2)
       a(2) = a(2) - 2.0_dp * v(1)
       a(3) = a(3) - r(3)
       if (want) then
          G(1, 1) = G(1, 1) + 3.0_dp
          G(3, 3) = G(3, 3) - 1.0_dp
          H(1, 2) = 2.0_dp
          H(2, 1) = -2.0_dp
       end if
    case (MODEL_BCP_SB1)
       mu = p(1)
       call pm_term(1.0_dp - mu, [r(1) + mu, r(2), r(3)], a, G, want)
       th = p(6) + p(5) * t
       u = [cos(th), sin(th), 0.0_dp]
       b1 = [1.0_dp - mu, 0.0_dp, 0.0_dp]
       ! Earth and Moon about B1 (centre of mass of the pair at B1)
       call pm_term(p(2), r - (b1 - p(3) / (p(2) + p(3)) * p(4) * u), a, G, want)
       call pm_term(p(3), r - (b1 + p(2) / (p(2) + p(3)) * p(4) * u), a, G, want)
       a(1) = a(1) + r(1) + 2.0_dp * v(2)
       a(2) = a(2) + r(2) - 2.0_dp * v(1)
       if (want) then
          G(1,1) = G(1,1) + 1.0_dp
          G(2,2) = G(2,2) + 1.0_dp
          H(1,2) = 2.0_dp
          H(2,1) = -2.0_dp
       end if
    case (MODEL_NBODY)
       call pm_term(p(1), r, a, G, want)
       slot = nint(p(2))
       nb = nint(p(3))
       isun = 0; has_srp = .false.; has_j2 = .false.; has_fig = .false.; have_rsun = .false.
       sh_mode = 0; r_occ = 0.0_dp; r_sun_u = 0.0_dp; gslot = 0
       if (size(p) >= 5 + nb) then
          isun = nint(p(4 + nb))
          has_srp = (isun > 0 .and. p(5 + nb) /= 0.0_dp)
       end if
       if (size(p) >= 10 + nb) then
          has_j2 = (p(6 + nb) /= 0.0_dp)
          if (has_j2) then
             j2v = p(6 + nb); j2r = p(7 + nb); kpole = p(8 + nb:10 + nb)
             if (size(p) >= 11 + nb) has_fig = (p(11 + nb) /= 0.0_dp)
          end if
       end if
       if (size(p) >= 14 + nb) then
          sh_mode = nint(p(12 + nb))
          r_occ = p(13 + nb)
          r_sun_u = p(14 + nb)
       end if
       if (size(p) >= 15 + nb) then
          gslot = nint(p(15 + nb))
       end if
       do j = 1, nb
          if (p(3 + j) == 0.0_dp .and. .not. (has_srp .and. j == isun)) cycle
          call ephem_pos(slot, j, t, rj)
          if (has_srp .and. j == isun) then
             rsun = rj; have_rsun = .true.
          end if
          if (p(3 + j) == 0.0_dp) cycle
          call pm_thirdbody(p(3 + j), r, rj, a, G, want)
          if (has_fig) then
             call j2_vec(p(1), j2v, j2r, kpole, rj, afig)
             a = a + (p(3 + j) / p(1)) * afig
          end if
       end do
       if (has_srp) then
          if (.not. have_rsun) call ephem_pos(slot, isun, t, rsun)
          nu_sh = srp_shadow_factor(sh_mode, r, rsun, r_occ, r_sun_u)
          if (nu_sh > 0.0_dp) then
             ! SRP pushes away from the Sun: equivalent to a negative point mass scaled by shadow factor nu
             call pm_term(-nu_sh * p(5 + nb), r - rsun, a, G, want)
          end if
       end if
       if (gslot > 0) then
          call grav_eval(gslot, t, r, a, G, want)
       else if (has_j2) then
          call j2_term(p(1), j2v, j2r, kpole, r, a, G, want)
       end if
    end select
  end subroutine accel

  ! Right-hand side for nx = 6 (state) or nx = 42 (state + STM).
  subroutine rhs(model, p, nx, t, x, dx)
    integer, intent(in) :: model, nx
    real(dp), intent(in) :: p(:), t, x(nx)
    real(dp), intent(out) :: dx(nx)
    real(dp) :: a(3), G(3,3), H(3,3)
    real(dp) :: phi(6,6), dphi(6,6)
    logical :: want
    want = nx >= 42
    call accel(model, p, t, x(1:3), x(4:6), a, G, H, want)
    dx(1:3) = x(4:6)
    dx(4:6) = a
    if (want) then
       phi = reshape(x(7:42), [6, 6])
       dphi(1:3, :) = phi(4:6, :)
       dphi(4:6, :) = matmul(G, phi(1:3, :)) + matmul(H, phi(4:6, :))
       dx(7:42) = reshape(dphi, [36])
       if (nx > 42) dx(43:nx) = 0.0_dp
    end if
  end subroutine rhs

end module md_models
