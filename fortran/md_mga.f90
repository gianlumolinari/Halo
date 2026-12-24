! Patched-conic MGA and MGA-1DSM fitness, evaluated against planet states from
! an ephemeris table slot (heliocentric, km and km/s, table time in seconds).
!
! Configuration vector cfg (all reals):
!   1 mode (1 MGA, 2 MGA-1DSM)   2 nseq          3 mu_sun [km^3/s^2]
!   4 table slot                 5 time offset [s] so that t_table = 86400 t_days + off
!   6 vinf_free [km/s] (MGA launch allowance)
!   7 arrival (0 flyby/none, 1 rendezvous, 2 orbit insertion)
!   8 rp_target [km]  9 e_target   10 flyby model (1 max-turn, 2 periapsis burn)
!   11 maxrev  12 add_vinf_dep (1DSM)  13 add_vinf_arr
!   then for each node k = 1..nseq, 5 values starting at 14 + 5 (k - 1):
!     table body index, mu_body, rp_min [km], radius [km], unused
!
! Decision vectors (days for epochs and durations, MJD2000-like t0):
!   MGA      x = [t0, T1, ..., Tn]
!   MGA-1DSM x = [t0, u, v, vinf, eta1, T1, beta2, rp2/R2, eta2, T2, ...]
module md_mga
  use md_kinds, only: dp, pi, twopi
  use md_ephem, only: ephem_posvel
  use md_kepler, only: kepler_uv, lambert_izzo, fb_prop, fb_vel_maxturn, fb_vel_rp
  implicit none
  private
  public :: mga_eval, NCFG0

  integer, parameter :: NCFG0 = 13
  real(dp), parameter :: DAY = 86400.0_dp

contains

  subroutine lambert_pick(r1, r2, tof, mu, maxrev, vref, v1, v2, ok, dir_mode)
    real(dp), intent(in) :: r1(3), r2(3), tof, mu, vref(3)
    integer, intent(in) :: maxrev
    integer, intent(in), optional :: dir_mode   ! 0 prograde (default), 1 retrograde, 2 both
    real(dp), intent(out) :: v1(3), v2(3)
    logical, intent(out) :: ok
    real(dp) :: va(3, 2 * maxrev + 1), vb(3, 2 * maxrev + 1), best, c
    integer :: nsol, ierr, i, dm, idir
    logical :: cw
    dm = 0
    if (present(dir_mode)) dm = dir_mode
    ok = .false.; v1 = 0.0_dp; v2 = 0.0_dp; best = huge(1.0_dp)
    do idir = 0, 1
       if (dm == 0 .and. idir == 1) cycle
       if (dm == 1 .and. idir == 0) cycle
       cw = (idir == 1)
       call lambert_izzo(r1, r2, tof, mu, cw, maxrev, va, vb, nsol, ierr)
       if (ierr /= 0 .or. nsol <= 0) cycle
       do i = 1, nsol
          c = norm2(va(:, i) - vref)
          if (c < best) then
             best = c; v1 = va(:, i); v2 = vb(:, i)
          end if
       end do
    end do
    ok = best < huge(1.0_dp)
  end subroutine lambert_pick

  real(dp) function arrival_dv(cfg, vinf, mu) result(dv)
    real(dp), intent(in) :: cfg(:), vinf, mu
    real(dp) :: rp, e
    select case (nint(cfg(7)))
    case (1)
       dv = vinf
    case (2)
       rp = cfg(8); e = cfg(9)
       dv = abs(sqrt(vinf * vinf + 2.0_dp * mu / rp) - sqrt(mu * (1.0_dp + e) / rp))
    case default
       dv = 0.0_dp
    end select
  end function arrival_dv

  ! Evaluate one decision vector. Outputs per node k: epoch (days), position,
  ! spacecraft velocity in/out, Delta-v; per leg: DSM epoch, position, Delta-v.
  subroutine mga_eval(cfg, nx, x, nseq, f, tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm, ok)
    real(dp), intent(in) :: cfg(:)
    integer, intent(in) :: nx, nseq
    real(dp), intent(in) :: x(nx)
    real(dp), intent(out) :: f, tn(nseq), rn(3, nseq), vin(3, nseq), vout(3, nseq), dvn(nseq), rpn(nseq)
    real(dp), intent(out) :: tdsm(nseq), rdsm(3, nseq), dvdsm(nseq)
    logical, intent(out) :: ok
    real(dp) :: musun, off, rp(3, nseq), vp(3, nseq), T(nseq), v1(3), v2(3), vsc(3), r(3), v(3)
    real(dp) :: theta, phi, vinf, vi(3), vo(3), mub, rpmin, rad, eta, dvfb, rpsol, beta, rprat
    integer :: mode, slot, k, ierr, maxrev, fbm, ib
    logical :: lok

    f = 0.0_dp; tn = 0.0_dp; rn = 0.0_dp; vin = 0.0_dp; vout = 0.0_dp; dvn = 0.0_dp; rpn = 0.0_dp
    tdsm = 0.0_dp; rdsm = 0.0_dp; dvdsm = 0.0_dp
    ok = .true.
    mode = nint(cfg(1)); musun = cfg(3); slot = nint(cfg(4)); off = cfg(5)
    fbm = nint(cfg(10)); maxrev = nint(cfg(11))

    ! epochs
    T = 0.0_dp
    if (mode == 1) then
       T(1:nseq - 1) = x(2:nseq)
    else
       T(1) = x(6)
       do k = 2, nseq - 1
          T(k) = x(6 + 4 * (k - 1))
       end do
    end if
    tn(1) = x(1)
    do k = 2, nseq
       tn(k) = tn(k - 1) + T(k - 1)
    end do
    do k = 1, nseq
       ib = nint(cfg(NCFG0 + 1 + 5 * (k - 1)))
       call ephem_posvel(slot, ib, tn(k) * DAY + off, rp(:, k), vp(:, k))
       rn(:, k) = rp(:, k)
    end do

    if (mode == 1) then
       ! ---------------- MGA: Lambert legs, powered flybys
       vi = vp(:, 1)
       do k = 1, nseq - 1
          call lambert_pick(rp(:, k), rp(:, k + 1), T(k) * DAY, musun, maxrev, vi, v1, v2, lok, &
               nint(cfg(NCFG0 + 5 * k)))
          if (.not. lok) then
             ok = .false.; f = 1.0e10_dp; return
          end if
          vout(:, k) = v1
          vin(:, k + 1) = v2
          vi = v2
       end do
       vin(:, 1) = vp(:, 1)
       vout(:, nseq) = vp(:, nseq)
       vinf = norm2(vout(:, 1) - vp(:, 1))
       dvn(1) = max(0.0_dp, vinf - cfg(6))
       do k = 2, nseq - 1
          mub = cfg(NCFG0 + 2 + 5 * (k - 1)); rpmin = cfg(NCFG0 + 3 + 5 * (k - 1))
          vi = vin(:, k) - vp(:, k); vo = vout(:, k) - vp(:, k)
          if (fbm == 2) then
             call fb_vel_rp(vi, vo, mub, dvfb, rpsol)
             if (rpsol < rpmin) then
                dvfb = fb_vel_maxturn(vi, vo, mub, rpmin)
                rpsol = rpmin
             end if
             rpn(k) = rpsol
          else
             dvfb = fb_vel_maxturn(vi, vo, mub, rpmin)
          end if
          dvn(k) = dvfb
       end do
       mub = cfg(NCFG0 + 2 + 5 * (nseq - 1))
       dvn(nseq) = arrival_dv(cfg, norm2(vin(:, nseq) - vp(:, nseq)), mub)
       f = sum(dvn)
    else
       ! ---------------- MGA-1DSM
       theta = twopi * x(2)
       phi = acos(max(-1.0_dp, min(1.0_dp, 2.0_dp * x(3) - 1.0_dp))) - pi / 2.0_dp
       vinf = x(4)
       vsc = vp(:, 1) + vinf * [cos(phi) * cos(theta), cos(phi) * sin(theta), sin(phi)]
       vin(:, 1) = vp(:, 1)
       vout(:, 1) = vsc
       r = rp(:, 1)
       do k = 1, nseq - 1
          if (k == 1) then
             eta = x(5)
          else
             beta = x(7 + 4 * (k - 2))
             rprat = x(8 + 4 * (k - 2))
             eta = x(9 + 4 * (k - 2))
             mub = cfg(NCFG0 + 2 + 5 * (k - 1)); rad = cfg(NCFG0 + 4 + 5 * (k - 1))
             call fb_prop(vin(:, k), vp(:, k), rprat * rad, beta, mub, vsc)
             vout(:, k) = vsc
             rpn(k) = rprat * rad
             r = rp(:, k)
          end if
          call kepler_uv(r, vsc, eta * T(k) * DAY, musun, rdsm(:, k), v, ierr)
          if (ierr /= 0) then
             ok = .false.; f = 1.0e10_dp; return
          end if
          tdsm(k) = tn(k) + eta * T(k)
          call lambert_pick(rdsm(:, k), rp(:, k + 1), (1.0_dp - eta) * T(k) * DAY, musun, maxrev, v, v1, v2, lok, &
               nint(cfg(NCFG0 + 5 * k)))
          if (.not. lok) then
             ok = .false.; f = 1.0e10_dp; return
          end if
          dvdsm(k) = norm2(v1 - v)
          vin(:, k + 1) = v2
       end do
       vout(:, nseq) = vp(:, nseq)
       if (nint(cfg(12)) == 1) dvn(1) = vinf
       if (nint(cfg(13)) == 1) then
          mub = cfg(NCFG0 + 2 + 5 * (nseq - 1))
          dvn(nseq) = arrival_dv(cfg, norm2(vin(:, nseq) - vp(:, nseq)), mub)
          if (nint(cfg(7)) == 0) dvn(nseq) = norm2(vin(:, nseq) - vp(:, nseq))
       end if
       f = sum(dvn) + sum(dvdsm)
    end if
    if (f /= f) then
       ok = .false.; f = 1.0e10_dp
    end if
  end subroutine mga_eval

end module md_mga
