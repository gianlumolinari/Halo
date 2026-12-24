! Taylor-series integrator for the two-body problem and the CR3BP
! (state only, or state + exact 6x6 state transition matrix via jet recurrences).
!
! Taylor coefficients come from the automatic-differentiation recurrences of
! the vector field (Cauchy products and the power rule for r^-3 and r^-5);
! the order and step follow Jorba and Zou (2005): p = ceil(-ln(eps)/2) + 1 and
! h = min over the last two orders of (1/|c_m|)^(1/m), times exp(-2).
! Used where long-arc accuracy matters more than speed.
module md_taylor
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use md_kinds, only: dp
  implicit none
  private
  public :: taylor_propagate, taylor_propagate_stm

contains

  ! u = s^alpha as a series, given s(0:n) and u(0:k-1); returns u(k)
  pure real(dp) function pow_coef(s, u, k, alpha) result(uk)
    real(dp), intent(in) :: s(0:), u(0:), alpha
    integer, intent(in) :: k
    integer :: j
    uk = 0.0_dp
    do j = 0, k - 1
       uk = uk + (alpha * real(k - j, dp) - real(j, dp)) * s(k - j) * u(j)
    end do
    uk = uk / (real(k, dp) * s(0))
  end function pow_coef

  pure real(dp) function cauchy(a, b, k)
    real(dp), intent(in) :: a(0:), b(0:)
    integer, intent(in) :: k
    integer :: j
    cauchy = 0.0_dp
    do j = 0, k
       cauchy = cauchy + a(j) * b(k - j)
    end do
  end function cauchy

  ! Taylor coefficients cf(0:p, 6) of the solution through x at time t
  subroutine coefficients(model, p, xin, np_, cf)
    integer, intent(in) :: model, np_
    real(dp), intent(in) :: p(:), xin(6)
    real(dp), intent(out) :: cf(0:np_, 6)
    real(dp) :: d1(0:np_, 3), d2(0:np_, 3), s1(0:np_), s2(0:np_), q1(0:np_), q2(0:np_), A(3)
    real(dp) :: mu, m1, m2
    integer :: k, i
    cf = 0.0_dp
    cf(0, :) = xin
    mu = p(1)
    do k = 0, np_ - 1
       ! relative positions (series) to the attracting bodies
       if (model == 1) then
          d1(k, :) = cf(k, 1:3)
       else
          d1(k, :) = cf(k, 1:3)
          d2(k, :) = cf(k, 1:3)
          if (k == 0) then
             d1(0, 1) = cf(0, 1) + mu
             d2(0, 1) = cf(0, 1) - 1.0_dp + mu
          end if
       end if
       s1(k) = cauchy(d1(:, 1), d1(:, 1), k) + cauchy(d1(:, 2), d1(:, 2), k) + cauchy(d1(:, 3), d1(:, 3), k)
       if (k == 0) then
          if (s1(0) <= tiny(1.0_dp) .or. .not. ieee_is_finite(s1(0))) then
             cf = huge(1.0_dp); return
          end if
          q1(0) = s1(0)**(-1.5_dp)
       else
          q1(k) = pow_coef(s1, q1, k, -1.5_dp)
       end if
       if (model == 1) then
          m1 = mu
          do i = 1, 3
             A(i) = -m1 * cauchy(d1(:, i), q1, k)
          end do
       else
          s2(k) = cauchy(d2(:, 1), d2(:, 1), k) + cauchy(d2(:, 2), d2(:, 2), k) + cauchy(d2(:, 3), d2(:, 3), k)
          if (k == 0) then
             if (s2(0) <= tiny(1.0_dp) .or. .not. ieee_is_finite(s2(0))) then
                cf = huge(1.0_dp); return
             end if
             q2(0) = s2(0)**(-1.5_dp)
          else
             q2(k) = pow_coef(s2, q2, k, -1.5_dp)
          end if
          m1 = 1.0_dp - mu
          m2 = mu
          do i = 1, 3
             A(i) = -m1 * cauchy(d1(:, i), q1, k) - m2 * cauchy(d2(:, i), q2, k)
          end do
          A(1) = A(1) + cf(k, 1) + 2.0_dp * cf(k, 5)
          A(2) = A(2) + cf(k, 2) - 2.0_dp * cf(k, 4)
       end if
       cf(k + 1, 1:3) = cf(k, 4:6) / real(k + 1, dp)
       cf(k + 1, 4:6) = A / real(k + 1, dp)
    end do
  end subroutine coefficients

  subroutine taylor_propagate(model, p, x0, t0, tf, eps, xf, nsteps, status)
    integer, intent(in) :: model
    real(dp), intent(in) :: p(:), x0(6), t0, tf, eps
    real(dp), intent(out) :: xf(6)
    integer, intent(out) :: nsteps, status
    real(dp), allocatable :: cf(:, :)
    real(dp) :: t, tc, tnew, h, dir, rho1, rho2, nrm1, nrm2, xs(6), xn, minstep, ytmp
    integer :: order, k
    nsteps = 0; status = 0; xf = x0
    if (eps <= 0.0_dp .or. .not. ieee_is_finite(eps) .or. any(.not. ieee_is_finite(x0)) .or. &
        .not. ieee_is_finite(t0) .or. .not. ieee_is_finite(tf)) then
       status = -1; return
    end if
    if (tf == t0) return
    order = max(4, min(60, ceiling(-log(eps) / 2.0_dp) + 1))
    allocate(cf(0:order, 6))
    t = t0; tc = 0.0_dp
    xs = x0
    dir = sign(1.0_dp, tf - t0)
    do while (dir * (tf - t) > 0.0_dp)
       call coefficients(model, p, xs, order, cf)
       if (any(.not. ieee_is_finite(cf)) .or. maxval(abs(cf)) >= 0.5_dp * huge(1.0_dp)) then
          status = -1; exit
       end if
       xn = max(1.0_dp, maxval(abs(xs)))
       nrm1 = maxval(abs(cf(order - 1, :))) / xn
       nrm2 = maxval(abs(cf(order, :))) / xn
       rho1 = huge(1.0_dp)
       rho2 = huge(1.0_dp)
       if (nrm1 > 0.0_dp) rho1 = (1.0_dp / nrm1)**(1.0_dp / real(order - 1, dp))
       if (nrm2 > 0.0_dp) rho2 = (1.0_dp / nrm2)**(1.0_dp / real(order, dp))
       h = min(rho1, rho2) * exp(-2.0_dp)
       minstep = 10.0_dp * spacing(max(abs(t), tiny(1.0_dp)))
       if (.not. ieee_is_finite(h) .or. (h < minstep .and. abs(tf - t) >= minstep)) then
          status = -1; exit
       end if
       if (dir * (t + dir * h - tf) >= 0.0_dp) then
          h = tf - t
          tnew = tf
       else
          h = dir * h
          ! Neumaier compensated update of time
          tnew = t + h
          if (abs(t) >= abs(h)) then
             tc = tc + ((t - tnew) + h)
          else
             tc = tc + ((h - tnew) + t)
          end if
          ytmp = tnew + tc
          tc = tc + (tnew - ytmp)
          tnew = ytmp
       end if
       ! Horner
       xf = cf(order, :)
       do k = order - 1, 0, -1
          xf = xf * h + cf(k, :)
       end do
       if (any(.not. ieee_is_finite(xf))) then
          status = -1; exit
       end if
       xs = xf
       t = tnew
       nsteps = nsteps + 1
       if (nsteps > 10000000) then
          status = -2
          exit
       end if
    end do
    xf = xs
    deallocate(cf)
  end subroutine taylor_propagate

  ! Taylor coefficients for state (0:np_, 6) and 6x6 STM (0:np_, 6, 6).
  subroutine coefficients_stm(model, p, xin, phi_in, np_, cf, pcf)
    integer, intent(in) :: model, np_
    real(dp), intent(in) :: p(:), xin(6), phi_in(6, 6)
    real(dp), intent(out) :: cf(0:np_, 6), pcf(0:np_, 6, 6)
    real(dp) :: d1(0:np_, 3), d2(0:np_, 3), s1(0:np_), s2(0:np_)
    real(dp) :: q1(0:np_), q2(0:np_), w1(0:np_), w2(0:np_)
    real(dp) :: dd1(0:np_, 3, 3), dd2(0:np_, 3, 3), G(0:np_, 3, 3)
    real(dp) :: A(3), acc(3, 6), mu, m1, m2
    integer :: k, i, j, l
    cf = 0.0_dp
    pcf = 0.0_dp
    G = 0.0_dp
    cf(0, :) = xin
    pcf(0, :, :) = phi_in
    mu = p(1)
    do k = 0, np_ - 1
       if (model == 1) then
          d1(k, :) = cf(k, 1:3)
       else
          d1(k, :) = cf(k, 1:3)
          d2(k, :) = cf(k, 1:3)
          if (k == 0) then
             d1(0, 1) = cf(0, 1) + mu
             d2(0, 1) = cf(0, 1) - 1.0_dp + mu
          end if
       end if
       s1(k) = cauchy(d1(:, 1), d1(:, 1), k) + cauchy(d1(:, 2), d1(:, 2), k) + cauchy(d1(:, 3), d1(:, 3), k)
       if (k == 0) then
          if (s1(0) <= tiny(1.0_dp) .or. .not. ieee_is_finite(s1(0))) then
             cf = huge(1.0_dp); return
          end if
          q1(0) = s1(0)**(-1.5_dp)
          w1(0) = q1(0) / s1(0)
       else
          q1(k) = pow_coef(s1, q1, k, -1.5_dp)
          w1(k) = pow_coef(s1, w1, k, -2.5_dp)
       end if
       do j = 1, 3
          do i = 1, 3
             dd1(k, i, j) = cauchy(d1(:, i), d1(:, j), k)
          end do
       end do

       if (model == 1) then
          m1 = mu
          do i = 1, 3
             A(i) = -m1 * cauchy(d1(:, i), q1, k)
          end do
          do j = 1, 3
             do i = 1, 3
                G(k, i, j) = 3.0_dp * m1 * cauchy(dd1(:, i, j), w1, k)
             end do
             G(k, j, j) = G(k, j, j) - m1 * q1(k)
          end do
       else
          s2(k) = cauchy(d2(:, 1), d2(:, 1), k) + cauchy(d2(:, 2), d2(:, 2), k) + cauchy(d2(:, 3), d2(:, 3), k)
          if (k == 0) then
             if (s2(0) <= tiny(1.0_dp) .or. .not. ieee_is_finite(s2(0))) then
                cf = huge(1.0_dp); return
             end if
             q2(0) = s2(0)**(-1.5_dp)
             w2(0) = q2(0) / s2(0)
          else
             q2(k) = pow_coef(s2, q2, k, -1.5_dp)
             w2(k) = pow_coef(s2, w2, k, -2.5_dp)
          end if
          do j = 1, 3
             do i = 1, 3
                dd2(k, i, j) = cauchy(d2(:, i), d2(:, j), k)
             end do
          end do
          m1 = 1.0_dp - mu
          m2 = mu
          do i = 1, 3
             A(i) = -m1 * cauchy(d1(:, i), q1, k) - m2 * cauchy(d2(:, i), q2, k)
          end do
          A(1) = A(1) + cf(k, 1) + 2.0_dp * cf(k, 5)
          A(2) = A(2) + cf(k, 2) - 2.0_dp * cf(k, 4)
          do j = 1, 3
             do i = 1, 3
                G(k, i, j) = 3.0_dp * m1 * cauchy(dd1(:, i, j), w1, k) + &
                             3.0_dp * m2 * cauchy(dd2(:, i, j), w2, k)
             end do
             G(k, j, j) = G(k, j, j) - m1 * q1(k) - m2 * q2(k)
          end do
          if (k == 0) then
             G(0, 1, 1) = G(0, 1, 1) + 1.0_dp
             G(0, 2, 2) = G(0, 2, 2) + 1.0_dp
          end if
       end if

       cf(k + 1, 1:3) = cf(k, 4:6) / real(k + 1, dp)
       cf(k + 1, 4:6) = A / real(k + 1, dp)

       ! Variational equation dPhi/dt = [0 I; G H] Phi
       pcf(k + 1, 1:3, :) = pcf(k, 4:6, :) / real(k + 1, dp)
       acc = 0.0_dp
       do l = 0, k
          acc = acc + matmul(G(l, :, :), pcf(k - l, 1:3, :))
       end do
       if (model == 2) then
          acc(1, :) = acc(1, :) + 2.0_dp * pcf(k, 5, :)
          acc(2, :) = acc(2, :) - 2.0_dp * pcf(k, 4, :)
       end if
       pcf(k + 1, 4:6, :) = acc / real(k + 1, dp)
    end do
  end subroutine coefficients_stm

  subroutine taylor_propagate_stm(model, p, x0, phi0, t0, tf, eps, xf, phif, nsteps, status)
    integer, intent(in) :: model
    real(dp), intent(in) :: p(:), x0(6), phi0(6, 6), t0, tf, eps
    real(dp), intent(out) :: xf(6), phif(6, 6)
    integer, intent(out) :: nsteps, status
    real(dp), allocatable :: cf(:, :), pcf(:, :, :)
    real(dp) :: t, tc, tnew, h, dir, rho1, rho2, nrm1, nrm2, xs(6), ps(6, 6), xn, pn, minstep, ytmp
    integer :: order, k
    nsteps = 0; status = 0; xf = x0; phif = phi0
    if (eps <= 0.0_dp .or. .not. ieee_is_finite(eps) .or. any(.not. ieee_is_finite(x0)) .or. &
        any(.not. ieee_is_finite(phi0)) .or. .not. ieee_is_finite(t0) .or. .not. ieee_is_finite(tf)) then
       status = -1; return
    end if
    if (tf == t0) return
    order = max(4, min(60, ceiling(-log(eps) / 2.0_dp) + 1))
    allocate(cf(0:order, 6), pcf(0:order, 6, 6))
    t = t0; tc = 0.0_dp
    xs = x0; ps = phi0
    dir = sign(1.0_dp, tf - t0)
    do while (dir * (tf - t) > 0.0_dp)
       call coefficients_stm(model, p, xs, ps, order, cf, pcf)
       if (any(.not. ieee_is_finite(cf)) .or. any(.not. ieee_is_finite(pcf)) .or. &
           maxval(abs(cf)) >= 0.5_dp * huge(1.0_dp)) then
          status = -1; exit
       end if
       xn = max(1.0_dp, maxval(abs(xs)))
       pn = max(1.0_dp, maxval(abs(ps)))
       nrm1 = max(maxval(abs(cf(order - 1, :))) / xn, maxval(abs(pcf(order - 1, :, :))) / pn)
       nrm2 = max(maxval(abs(cf(order, :))) / xn, maxval(abs(pcf(order, :, :))) / pn)
       rho1 = huge(1.0_dp)
       rho2 = huge(1.0_dp)
       if (nrm1 > 0.0_dp) rho1 = (1.0_dp / nrm1)**(1.0_dp / real(order - 1, dp))
       if (nrm2 > 0.0_dp) rho2 = (1.0_dp / nrm2)**(1.0_dp / real(order, dp))
       h = min(rho1, rho2) * exp(-2.0_dp)
       minstep = 10.0_dp * spacing(max(abs(t), tiny(1.0_dp)))
       if (.not. ieee_is_finite(h) .or. (h < minstep .and. abs(tf - t) >= minstep)) then
          status = -1; exit
       end if
       if (dir * (t + dir * h - tf) >= 0.0_dp) then
          h = tf - t
          tnew = tf
       else
          h = dir * h
          tnew = t + h
          if (abs(t) >= abs(h)) then
             tc = tc + ((t - tnew) + h)
          else
             tc = tc + ((h - tnew) + t)
          end if
          ytmp = tnew + tc
          tc = tc + (tnew - ytmp)
          tnew = ytmp
       end if
       xf = cf(order, :)
       phif = pcf(order, :, :)
       do k = order - 1, 0, -1
          xf = xf * h + cf(k, :)
          phif = phif * h + pcf(k, :, :)
       end do
       if (any(.not. ieee_is_finite(xf)) .or. any(.not. ieee_is_finite(phif))) then
          status = -1; exit
       end if
       xs = xf; ps = phif
       t = tnew
       nsteps = nsteps + 1
       if (nsteps > 10000000) then
          status = -2
          exit
       end if
    end do
    xf = xs; phif = ps
    deallocate(cf, pcf)
  end subroutine taylor_propagate_stm

end module md_taylor
