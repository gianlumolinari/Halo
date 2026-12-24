! Dormand-Prince 8(5,3) with 7th-order dense output, event location and
! optional variational equations.
!
! Step control, error norm and dense output follow Hairer, Norsett and Wanner
! (Solving ODEs I, Sec. II.10) as implemented in Hairer's DOP853; the code is a
! rewrite, not a translation. Events are scalar functions g(t, x); their roots
! are located on the dense output with Brent's method.
!
! Event definition columns (evdef(:, k)):
!   1  type: 1 linear  g = a . x(1:6) - b
!            2 apsis   g = (r - c) . (v - vc)
!            3 range   g = |r - c| - R
!   2  direction: +1 rising, -1 falling, 0 both
!   3:8 a (type 1); c = 3:5 and R = 6 (types 2, 3)
!   9  b (type 1)
!   10 terminal count: 0 record only, k stop at the k-th occurrence
!   11 ephemeris slot of a moving centre (0: c is fixed)
!   12 body index in that slot
module md_integrator
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use md_kinds, only: dp
  use md_models, only: rhs
  use md_ephem, only: ephem_posvel
  use md_dop853_coeffs, only: dA, dB, dC, dE3, dE5, dD
  implicit none
  private
  public :: integrate, NEVCOL

  integer, parameter :: NEVCOL = 12
  real(dp), parameter :: SAFETY = 0.9_dp, MINFAC = 0.2_dp, MAXFAC = 10.0_dp
  real(dp), parameter :: EXPO = -1.0_dp / 8.0_dp

contains

  pure real(dp) function rmsnorm(v)
    real(dp), intent(in) :: v(:)
    rmsnorm = sqrt(sum(v * v) / real(size(v), dp))
  end function rmsnorm

  real(dp) function gfun(ev, t, x)
    real(dp), intent(in) :: ev(NEVCOL), t, x(:)
    real(dp) :: c(3), vc(3)
    integer :: slot, body
    select case (nint(ev(1)))
    case (1)
       gfun = dot_product(ev(3:8), x(1:6)) - ev(9)
    case (2, 3)
       c = ev(3:5); vc = 0.0_dp
       slot = nint(ev(11)); body = nint(ev(12))
       if (slot > 0 .and. body > 0) call ephem_posvel(slot, body, t, c, vc)
       if (nint(ev(1)) == 2) then
          gfun = dot_product(x(1:3) - c, x(4:6) - vc)
       else
          gfun = norm2(x(1:3) - c) - ev(6)
       end if
    case default
       gfun = 1.0_dp
    end select
  end function gfun

  subroutine dense_eval(nx, told, h, yold, F, t, y)
    integer, intent(in) :: nx
    real(dp), intent(in) :: told, h, yold(nx), F(nx, 7), t
    real(dp), intent(out) :: y(nx)
    real(dp) :: s
    integer :: i
    s = (t - told) / h
    y = 0.0_dp
    do i = 0, 6
       y = y + F(:, 7 - i)
       if (mod(i, 2) == 0) then
          y = y * s
       else
          y = y * (1.0_dp - s)
       end if
    end do
    y = y + yold
  end subroutine dense_eval

  ! Brent's method on the dense output for event ev in [ta, tb].
  real(dp) function locate_root(ev, nx, told, h, yold, F, ta, tb, ga, gb) result(root)
    real(dp), intent(in) :: ev(NEVCOL)
    integer, intent(in) :: nx
    real(dp), intent(in) :: told, h, yold(nx), F(nx, 7), ta, tb, ga, gb
    real(dp) :: a, b, c, fa, fb, fc, d, e, tol1, xm, s, pp, q, r, y(nx)
    integer :: it
    a = ta; b = tb; fa = ga; fb = gb
    c = a; fc = fa; d = b - a; e = d
    do it = 1, 200
       if ((fb > 0.0_dp .and. fc > 0.0_dp) .or. (fb < 0.0_dp .and. fc < 0.0_dp)) then
          c = a; fc = fa; d = b - a; e = d
       end if
       if (abs(fc) < abs(fb)) then
          a = b; b = c; c = a
          fa = fb; fb = fc; fc = fa
       end if
       tol1 = 2.0_dp * epsilon(1.0_dp) * max(abs(b), abs(h))
       xm = 0.5_dp * (c - b)
       if (abs(xm) <= tol1 .or. fb == 0.0_dp) exit
       if (abs(e) >= tol1 .and. abs(fa) > abs(fb)) then
          s = fb / fa
          if (a == c) then
             pp = 2.0_dp * xm * s
             q = 1.0_dp - s
          else
             q = fa / fc
             r = fb / fc
             pp = s * (2.0_dp * xm * q * (q - r) - (b - a) * (r - 1.0_dp))
             q = (q - 1.0_dp) * (r - 1.0_dp) * (s - 1.0_dp)
          end if
          if (pp > 0.0_dp) q = -q
          pp = abs(pp)
          if (2.0_dp * pp < min(3.0_dp * xm * q - abs(tol1 * q), abs(e * q))) then
             e = d
             d = pp / q
          else
             d = xm; e = d
          end if
       else
          d = xm; e = d
       end if
       a = b; fa = fb
       if (abs(d) > tol1) then
          b = b + d
       else
          b = b + sign(tol1, xm)
       end if
       call dense_eval(min(nx, 6), told, h, yold(1:min(nx, 6)), F(1:min(nx, 6), :), b, y(1:min(nx, 6)))
       fb = gfun(ev, b, y(1:min(nx, 6)))
    end do
    root = b
  end function locate_root

  subroutine integrate(model, p, nx, x0, t0, tf, rtol, atol, hmax, maxsteps, &
       nev, evdef, ntev, tev, nrecmax, nrec, trec, xrec, &
       nevmax, nxev, nevf, ievf, tevf, xevf, xf, tfin, nfev, status, trunc)
    integer, intent(in) :: model, nx, maxsteps, nev, ntev, nrecmax, nevmax, nxev
    real(dp), intent(in) :: p(:), x0(nx), t0, tf, rtol, atol, hmax
    real(dp), intent(in) :: evdef(NEVCOL, max(nev, 1)), tev(max(ntev, 1))
    integer, intent(out) :: nrec, nevf, ievf(max(nevmax, 1)), nfev, status
    integer, intent(out), optional :: trunc
    real(dp), intent(out) :: trec(max(nrecmax, 1)), xrec(6, max(nrecmax, 1))
    real(dp), intent(out) :: tevf(max(nevmax, 1)), xevf(nxev, max(nevmax, 1))
    real(dp), intent(out) :: xf(nx), tfin

    real(dp) :: K(nx, 16), F(nx, 7), y(nx), yc(nx), ynew(nx), ycnew(nx), f0(nx), fnew(nx), dy(nx), sc(nx), ys(nx)
    real(dp) :: e3(nx), e5(nx), inc(nx), ytmp(nx)
    real(dp) :: t, tnew, h, habs, hnext, dir, hmx, minstep, err, fac, e5n, e3n
    real(dp) :: d0, d1, d2, h0, h1, tstop, ttmp
    real(dp) :: gold(max(nev, 1)), gnew(max(nev, 1)), troot(max(nev, 1))
    integer :: cnt(max(nev, 1)), cidx(max(nev, 1))
    integer :: istep, s, j, i, itev, ncand, kk, ktmp, nrej, trflags
    logical :: rejected, dense_ok, stop_here

    nrec = 0; nevf = 0; nfev = 0; status = 0; trflags = 0
    if (present(trunc)) trunc = 0
    ievf = 0; tevf = 0.0_dp; xevf = 0.0_dp; trec = 0.0_dp; xrec = 0.0_dp
    xf = x0; tfin = t0
    itev = 1
    if (any(.not. ieee_is_finite(x0)) .or. .not. ieee_is_finite(t0) .or. .not. ieee_is_finite(tf)) then
       status = -1
       return
    end if
    if (tf == t0) then
       if (ntev > 0) then
          do while (itev <= ntev)
             if (tev(itev) /= t0 .or. nrec >= nrecmax) exit
             nrec = nrec + 1; trec(nrec) = t0; xrec(:, nrec) = x0(1:6); itev = itev + 1
          end do
       else if (nrecmax > 0) then
          nrec = 1; trec(1) = t0; xrec(:, 1) = x0(1:6)
       end if
       return
    end if
    dir = sign(1.0_dp, tf - t0)
    hmx = huge(1.0_dp)
    if (hmax > 0.0_dp) hmx = hmax

    t = t0; y = x0; yc = 0.0_dp
    call rhs(model, p, nx, t, y, f0); nfev = 1
    if (any(.not. ieee_is_finite(f0))) then
       status = -1; return
    end if

    ! Initial step (Hairer, Norsett and Wanner, II.4)
    sc = atol + abs(y) * rtol
    d0 = rmsnorm(y / sc); d1 = rmsnorm(f0 / sc)
    if (d0 < 1.0e-5_dp .or. d1 < 1.0e-5_dp) then
       h0 = 1.0e-6_dp
    else
       h0 = 0.01_dp * d0 / d1
    end if
    h0 = min(h0, abs(tf - t0))
    call rhs(model, p, nx, t + dir * h0, y + dir * h0 * f0, fnew); nfev = nfev + 1
    if (any(.not. ieee_is_finite(fnew))) then
       habs = min(1.0e-6_dp, abs(tf - t0), hmx)
    else
       d2 = rmsnorm((fnew - f0) / sc) / max(h0, tiny(1.0_dp))
       if (d1 <= 1.0e-15_dp .and. d2 <= 1.0e-15_dp) then
          h1 = max(1.0e-6_dp, h0 * 1.0e-3_dp)
       else
          h1 = (0.01_dp / max(d1, d2))**(1.0_dp / 8.0_dp)
       end if
       habs = min(100.0_dp * h0, h1, abs(tf - t0), hmx)
    end if

    ! records at t0
    if (ntev > 0) then
       do while (itev <= ntev)
          if (dir * (tev(itev) - t0) > 0.0_dp .or. nrec >= nrecmax) exit
          nrec = nrec + 1; trec(nrec) = t0; xrec(:, nrec) = x0(1:6); itev = itev + 1
       end do
    else if (nrecmax > 0) then
       nrec = 1; trec(1) = t0; xrec(:, 1) = x0(1:6)
    end if

    do i = 1, nev
       gold(i) = gfun(evdef(:, i), t, y)
    end do
    cnt = 0

    do istep = 1, maxsteps
       minstep = 10.0_dp * spacing(max(abs(t), tiny(1.0_dp)))
       habs = min(habs, hmx)
       habs = max(habs, minstep)
       rejected = .false.
       nrej = 0
       do
          if (.not. ieee_is_finite(habs) .or. habs < minstep .or. nrej > 1000) then
             status = -1
             xf = y; tfin = t
             if (present(trunc)) trunc = trflags
             return
          end if
          h = habs * dir
          tnew = t + h
          if (dir * (tnew - tf) >= 0.0_dp) then
             tnew = tf
             h = tf - t
          else
             h = tnew - t
          end if
          habs = abs(h)
          if (habs <= 0.0_dp) then
             status = -1; xf = y; tfin = t
             if (present(trunc)) trunc = trflags
             return
          end if
          ! one DOP853 step
          K(:, 1) = f0
          do s = 2, 12
             dy = 0.0_dp
             do j = 1, s - 1
                if (dA(s, j) /= 0.0_dp) dy = dy + dA(s, j) * K(:, j)
             end do
             call rhs(model, p, nx, t + dC(s) * h, y + h * dy, K(:, s))
          end do
          dy = 0.0_dp
          do j = 1, 12
             if (dB(j) /= 0.0_dp) dy = dy + dB(j) * K(:, j)
          end do
          inc = h * dy
          ! Neumaier compensated state update
          ytmp = y + inc
          where (abs(y) >= abs(inc))
             ycnew = yc + ((y - ytmp) + inc)
          elsewhere
             ycnew = yc + ((inc - ytmp) + y)
          end where
          ynew = ytmp + ycnew
          ycnew = ycnew + (ytmp - ynew)
          call rhs(model, p, nx, tnew, ynew, fnew)
          K(:, 13) = fnew
          nfev = nfev + 12
          if (any(.not. ieee_is_finite(ynew)) .or. any(.not. ieee_is_finite(fnew))) then
             habs = habs * MINFAC
             rejected = .true.
             nrej = nrej + 1
             cycle
          end if
          ! error estimate
          sc = atol + max(abs(y), abs(ynew)) * rtol
          e5 = matmul(K(:, 1:13), dE5) / sc
          e3 = matmul(K(:, 1:13), dE3) / sc
          e5n = sum(e5 * e5); e3n = sum(e3 * e3)
          if (.not. ieee_is_finite(e5n) .or. .not. ieee_is_finite(e3n)) then
             habs = habs * MINFAC
             rejected = .true.
             nrej = nrej + 1
             cycle
          end if
          if (e5n == 0.0_dp .and. e3n == 0.0_dp) then
             err = 0.0_dp
          else
             err = habs * e5n / sqrt((e5n + 0.01_dp * e3n) * real(nx, dp))
          end if
          if (err < 1.0_dp) then
             if (err == 0.0_dp) then
                fac = MAXFAC
             else
                fac = min(MAXFAC, SAFETY * err**EXPO)
             end if
             if (rejected) fac = min(1.0_dp, fac)
             hnext = habs * fac
             exit
          else
             habs = habs * max(MINFAC, SAFETY * err**EXPO)
             rejected = .true.
             nrej = nrej + 1
          end if
       end do

       dense_ok = .false.
       ! ---- events
       ncand = 0
       do i = 1, nev
          gnew(i) = gfun(evdef(:, i), tnew, ynew)
          if ((gold(i) < 0.0_dp .and. gnew(i) >= 0.0_dp .and. evdef(2, i) >= 0.0_dp) .or. &
              (gold(i) > 0.0_dp .and. gnew(i) <= 0.0_dp .and. evdef(2, i) <= 0.0_dp)) then
             if (.not. dense_ok) then
                call build_dense()
                dense_ok = .true.
             end if
             ncand = ncand + 1
             cidx(ncand) = i
             troot(ncand) = locate_root(evdef(:, i), nx, t, h, y, F, t, tnew, gold(i), gnew(i))
          end if
       end do
       ! chronological order
       do kk = 2, ncand
          j = kk
          do while (j > 1)
             if (dir * (troot(j) - troot(j - 1)) >= 0.0_dp) exit
             ttmp = troot(j); troot(j) = troot(j - 1); troot(j - 1) = ttmp
             ktmp = cidx(j); cidx(j) = cidx(j - 1); cidx(j - 1) = ktmp
             j = j - 1
          end do
       end do
       stop_here = .false.
       tstop = tnew
       do kk = 1, ncand
          i = cidx(kk)
          call dense_eval(nx, t, h, y, F, troot(kk), ys)
          if (nevf < nevmax) then
             nevf = nevf + 1
             ievf(nevf) = i
             tevf(nevf) = troot(kk)
             xevf(:, nevf) = ys(1:nxev)
          else
             trflags = ior(trflags, 2)
          end if
          cnt(i) = cnt(i) + 1
          if (nint(evdef(10, i)) > 0 .and. cnt(i) >= nint(evdef(10, i))) then
             stop_here = .true.
             tstop = troot(kk)
             xf = ys
             exit
          end if
       end do

       ! ---- records
       if (ntev > 0) then
          do while (itev <= ntev)
             if (dir * (tev(itev) - tstop) > 0.0_dp .or. nrec >= nrecmax) exit
             if (.not. dense_ok) then
                call build_dense()
                dense_ok = .true.
             end if
             call dense_eval(nx, t, h, y, F, tev(itev), ys)
             nrec = nrec + 1; trec(nrec) = tev(itev); xrec(:, nrec) = ys(1:6)
             itev = itev + 1
          end do
       else if (nrecmax > 0) then
          if (nrec < nrecmax) then
             nrec = nrec + 1
             trec(nrec) = tstop
             if (stop_here) then
                xrec(:, nrec) = xf(1:6)
             else
                xrec(:, nrec) = ynew(1:6)
             end if
          else
             trflags = ior(trflags, 1)
          end if
       end if

       if (stop_here) then
          tfin = tstop
          status = 1
          if (present(trunc)) trunc = trflags
          return
       end if

       t = tnew; y = ynew; yc = ycnew; f0 = fnew
       if (nev > 0) gold(1:nev) = gnew(1:nev)
       habs = hnext
       if (t == tf) then
          xf = y; tfin = t; status = 0
          if (present(trunc)) trunc = trflags
          return
       end if
    end do
    status = -2
    xf = y; tfin = t
    if (present(trunc)) trunc = trflags

  contains

    subroutine build_dense()
      integer :: ss, jj
      real(dp) :: dyy(nx)
      do ss = 14, 16
         dyy = 0.0_dp
         do jj = 1, ss - 1
            if (dA(ss, jj) /= 0.0_dp) dyy = dyy + dA(ss, jj) * K(:, jj)
         end do
         call rhs(model, p, nx, t + dC(ss) * h, y + h * dyy, K(:, ss))
      end do
      nfev = nfev + 3
      F(:, 1) = ynew - y
      F(:, 2) = h * K(:, 1) - F(:, 1)
      F(:, 3) = 2.0_dp * F(:, 1) - h * (fnew + K(:, 1))
      do jj = 1, 4
         F(:, 3 + jj) = h * matmul(K, dD(jj, :))
      end do
    end subroutine build_dense

  end subroutine integrate

end module md_integrator
