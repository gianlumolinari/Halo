! Flat entry points wrapped by f2py. Arrays in, arrays out; no derived types
! cross the boundary. Only whole batches cross it, never single steps.
!
! Batch drivers parallelise over independent trajectories with OpenMP.

subroutine md_ephem_set(slot, nbody, ncoef, ncomp, nseg, t0, h, coef)
  use md_kinds, only: dp
  use md_ephem, only: ephem_set
  implicit none
  integer, intent(in) :: slot, nbody, ncoef, ncomp, nseg
  real(dp), intent(in) :: t0, h
  real(dp), intent(in) :: coef(ncoef, ncomp, nseg, nbody)
  call ephem_set(slot, nbody, ncoef, ncomp, nseg, t0, h, coef)
end subroutine md_ephem_set

subroutine md_ephem_clear(slot)
  use md_ephem, only: ephem_clear
  implicit none
  integer, intent(in) :: slot
  call ephem_clear(slot)
end subroutine md_ephem_clear

subroutine md_ephem_bounds(slot, tmin, tmax, nbody)
  use md_kinds, only: dp
  use md_ephem, only: ephem_bounds
  implicit none
  !f2py threadsafe
  integer, intent(in) :: slot
  real(dp), intent(out) :: tmin, tmax
  integer, intent(out) :: nbody
  call ephem_bounds(slot, tmin, tmax, nbody)
end subroutine md_ephem_bounds

subroutine md_ephem_eval(slot, body, n, t, rv)
  use md_kinds, only: dp
  use md_ephem, only: ephem_posvel
  implicit none
  !f2py threadsafe
  integer, intent(in) :: slot, body, n
  real(dp), intent(in) :: t(n)
  real(dp), intent(out) :: rv(6, n)
  integer :: i
  do i = 1, n
     call ephem_posvel(slot, body, t(i), rv(1:3, i), rv(4:6, i))
  end do
end subroutine md_ephem_eval

subroutine md_rhs(model, np, p, nx, t, x, dx)
  use md_kinds, only: dp
  use md_models, only: rhs
  implicit none
  !f2py threadsafe
  integer, intent(in) :: model, np, nx
  real(dp), intent(in) :: p(np), t, x(nx)
  real(dp), intent(out) :: dx(nx)
  call rhs(model, p, nx, t, x, dx)
end subroutine md_rhs

subroutine md_propagate(model, np, p, nx, x0, t0, tf, rtol, atol, hmax, maxsteps, &
     nev, evdef, use_tev, ntev, tev, nrecmax, nevmax, &
     nrec, trec, xrec, nevf, ievf, tevf, xevf, xf, tfin, nfev, status, trunc)
  use md_kinds, only: dp
  use md_integrator, only: integrate
  implicit none
  !f2py threadsafe
  integer, intent(in) :: model, np, nx, maxsteps, nev, use_tev, ntev, nrecmax, nevmax
  real(dp), intent(in) :: p(np), x0(nx), t0, tf, rtol, atol, hmax
  real(dp), intent(in) :: evdef(12, nev), tev(ntev)
  integer, intent(out) :: nrec, nevf, ievf(nevmax), nfev, status, trunc
  real(dp), intent(out) :: trec(nrecmax), xrec(6, nrecmax), tevf(nevmax), xevf(nx, nevmax)
  real(dp), intent(out) :: xf(nx), tfin
  integer :: nt, nev_eff
  nt = 0
  if (use_tev /= 0) nt = ntev
  nev_eff = nev
  if (nev == 1 .and. nint(evdef(1, 1)) == 0) nev_eff = 0
  call integrate(model, p, nx, x0, t0, tf, rtol, atol, hmax, maxsteps, &
       nev_eff, evdef, nt, tev, nrecmax, nrec, trec, xrec, &
       nevmax, nx, nevf, ievf, tevf, xevf, xf, tfin, nfev, status, trunc)
end subroutine md_propagate

! Many independent arcs in one model (manifold tubes, family sweeps, grids).
! Event states are stored for the first 6 components only.
subroutine md_propagate_batch(model, np, p, nx, m, x0, t0, tf, rtol, atol, hmax, maxsteps, &
     nev, evdef, nevmax, xf, tfin, nevf, ievf, tevf, xevf, status)
  use md_kinds, only: dp
  use md_integrator, only: integrate
  implicit none
  !f2py threadsafe
  integer, intent(in) :: model, np, nx, m, maxsteps, nev, nevmax
  real(dp), intent(in) :: p(np), x0(nx, m), t0(m), tf(m), rtol, atol, hmax
  real(dp), intent(in) :: evdef(12, nev)
  real(dp), intent(out) :: xf(nx, m), tfin(m), tevf(nevmax, m), xevf(6, nevmax, m)
  integer, intent(out) :: nevf(m), ievf(nevmax, m), status(m)
  integer :: i, nrec, nfev, nev_eff
  real(dp) :: trec(1), xrec(6, 1), tev(1)
  tev = 0.0_dp
  nev_eff = nev
  if (nev == 1 .and. nint(evdef(1, 1)) == 0) nev_eff = 0
  !$omp parallel do schedule(dynamic) private(i, nrec, nfev, trec, xrec)
  do i = 1, m
     call integrate(model, p, nx, x0(:, i), t0(i), tf(i), rtol, atol, hmax, maxsteps, &
          nev_eff, evdef, 0, tev, 0, nrec, trec, xrec, &
          nevmax, 6, nevf(i), ievf(:, i), tevf(:, i), xevf(:, :, i), xf(:, i), tfin(i), nfev, status(i))
  end do
  !$omp end parallel do
end subroutine md_propagate_batch

subroutine md_kepler_batch(m, r0, v0, dt, mu, r, v, ierr)
  use md_kinds, only: dp
  use md_kepler, only: kepler_uv
  implicit none
  !f2py threadsafe
  integer, intent(in) :: m
  real(dp), intent(in) :: r0(3, m), v0(3, m), dt(m), mu
  real(dp), intent(out) :: r(3, m), v(3, m)
  integer, intent(out) :: ierr(m)
  integer :: i
  !$omp parallel do schedule(static)
  do i = 1, m
     call kepler_uv(r0(:, i), v0(:, i), dt(i), mu, r(:, i), v(:, i), ierr(i))
  end do
  !$omp end parallel do
end subroutine md_kepler_batch

subroutine md_lambert(r1, r2, tof, mu, cw, maxrev, v1, v2, nsol, ierr)
  use md_kinds, only: dp
  use md_kepler, only: lambert_izzo
  implicit none
  !f2py threadsafe
  real(dp), intent(in) :: r1(3), r2(3), tof, mu
  integer, intent(in) :: cw, maxrev
  real(dp), intent(out) :: v1(3, 2 * maxrev + 1), v2(3, 2 * maxrev + 1)
  integer, intent(out) :: nsol, ierr
  call lambert_izzo(r1, r2, tof, mu, cw /= 0, maxrev, v1, v2, nsol, ierr)
end subroutine md_lambert

! Porkchop-style batch: best branch per pair under w1 |vinf1| + w2 |vinf2|.
subroutine md_lambert_batch(m, r1, vb1, r2, vb2, tof, mu, maxrev, w1, w2, v1, v2, isol, cost)
  use md_kinds, only: dp
  use md_kepler, only: lambert_best
  implicit none
  !f2py threadsafe
  integer, intent(in) :: m, maxrev
  real(dp), intent(in) :: r1(3, m), vb1(3, m), r2(3, m), vb2(3, m), tof(m), mu, w1, w2
  real(dp), intent(out) :: v1(3, m), v2(3, m), cost(m)
  integer, intent(out) :: isol(m)
  integer :: i
  !$omp parallel do schedule(dynamic, 64)
  do i = 1, m
     call lambert_best(r1(:, i), vb1(:, i), r2(:, i), vb2(:, i), tof(i), mu, maxrev, w1, w2, &
          v1(:, i), v2(:, i), isol(i), cost(i))
  end do
  !$omp end parallel do
end subroutine md_lambert_batch

! Every branch of Lambert's problem (0 to maxrev revolutions, prograde) for many pairs.
subroutine md_lambert_all(m, nmax, r1, r2, tof, mu, maxrev, v1, v2, nsol)
  use md_kinds, only: dp
  use md_kepler, only: lambert_izzo
  implicit none
  !f2py threadsafe
  integer, intent(in) :: m, nmax, maxrev
  real(dp), intent(in) :: r1(3, m), r2(3, m), tof(m), mu
  real(dp), intent(out) :: v1(3, nmax, m), v2(3, nmax, m)
  integer, intent(out) :: nsol(m)
  real(dp) :: w1(3, 2 * maxrev + 1), w2(3, 2 * maxrev + 1)
  integer :: i, ierr, k
  v1 = 0.0_dp; v2 = 0.0_dp
  !$omp parallel do schedule(dynamic, 64) private(w1, w2, ierr, k)
  do i = 1, m
     call lambert_izzo(r1(:, i), r2(:, i), tof(i), mu, .false., maxrev, w1, w2, nsol(i), ierr)
     if (ierr /= 0) nsol(i) = 0
     nsol(i) = min(nsol(i), nmax)
     do k = 1, nsol(i)
        v1(:, k, i) = w1(:, k)
        v2(:, k, i) = w2(:, k)
     end do
  end do
  !$omp end parallel do
end subroutine md_lambert_all

! One flyby of the star search: for each way out, the cheapest way in. The cost of a pair is the burn that is left
! after the largest turn the planet can give at the radius rpmin.
subroutine md_star_step(ni, vin, ci, no, vout, co, mu, rpmin, c, ib)
  use md_kinds, only: dp
  implicit none
  !f2py threadsafe
  integer, intent(in) :: ni, no
  real(dp), intent(in) :: vin(3, ni), ci(ni), vout(3, no), co(no), mu, rpmin
  real(dp), intent(out) :: c(no)
  integer, intent(out) :: ib(no)
  real(dp) :: a(ni), cd(ni), sd(ni), b, cg, sg, q, d
  integer :: i, j
  do i = 1, ni
     a(i) = max(sqrt(sum(vin(:, i)**2)), 1.0e-9_dp)
     q = 1.0_dp / (1.0_dp + rpmin * a(i)**2 / mu)                    ! sin of half the largest turn
     sd(i) = 2.0_dp * q * sqrt(1.0_dp - q * q)
     cd(i) = 1.0_dp - 2.0_dp * q * q
  end do
  !$omp parallel do schedule(static) private(i, b, cg, sg, q, d) if (ni * no > 20000)
  do j = 1, no
     b = max(sqrt(sum(vout(:, j)**2)), 1.0e-9_dp)
     c(j) = huge(1.0_dp); ib(j) = 0
     do i = 1, ni
        if (ci(i) + abs(a(i) - b) >= c(j)) cycle
        cg = min(1.0_dp, max(-1.0_dp, sum(vin(:, i) * vout(:, j)) / (a(i) * b)))
        if (cg >= cd(i)) then
           d = abs(a(i) - b)
        else
           sg = sqrt(1.0_dp - cg * cg)
           q = cg * cd(i) + sg * sd(i)                               ! cos of the angle that is missing
           d = sqrt(max(a(i)**2 + b * b - 2.0_dp * a(i) * b * q, 0.0_dp))
        end if
        if (ci(i) + d < c(j)) then
           c(j) = ci(i) + d
           ib(j) = i
        end if
     end do
     c(j) = c(j) + co(j)
  end do
  !$omp end parallel do
end subroutine md_star_step

subroutine md_flyby(mode, vin, vout, vpla, mu, rp, beta, rpmin, vres, dv, rpsol)
  ! mode 1: unpowered propagation (vres = outgoing heliocentric velocity)
  ! mode 2: max-turn powered Delta-v; mode 3: periapsis-burn Delta-v and rp
  use md_kinds, only: dp
  use md_kepler, only: fb_prop, fb_vel_maxturn, fb_vel_rp
  implicit none
  !f2py threadsafe
  integer, intent(in) :: mode
  real(dp), intent(in) :: vin(3), vout(3), vpla(3), mu, rp, beta, rpmin
  real(dp), intent(out) :: vres(3), dv, rpsol
  vres = 0.0_dp; dv = 0.0_dp; rpsol = 0.0_dp
  select case (mode)
  case (1)
     call fb_prop(vin, vpla, rp, beta, mu, vres)
  case (2)
     dv = fb_vel_maxturn(vin, vout, mu, rpmin)
  case (3)
     call fb_vel_rp(vin, vout, mu, dv, rpsol)
  end select
end subroutine md_flyby

! Population-wise MGA / MGA-1DSM fitness.
subroutine md_mga_fitness(ncfg, cfg, nx, npop, x, f)
  use md_kinds, only: dp
  use md_mga, only: mga_eval
  implicit none
  !f2py threadsafe
  integer, intent(in) :: ncfg, nx, npop
  real(dp), intent(in) :: cfg(ncfg), x(nx, npop)
  real(dp), intent(out) :: f(npop)
  integer :: i, nseq
  real(dp), allocatable :: tn(:), rn(:,:), vin(:,:), vout(:,:), dvn(:), rpn(:), tdsm(:), rdsm(:,:), dvdsm(:)
  logical :: ok
  nseq = nint(cfg(2))
  !$omp parallel private(i, tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm, ok)
  allocate(tn(nseq), rn(3, nseq), vin(3, nseq), vout(3, nseq), dvn(nseq), rpn(nseq), &
       tdsm(nseq), rdsm(3, nseq), dvdsm(nseq))
  !$omp do schedule(dynamic, 16)
  do i = 1, npop
     call mga_eval(cfg, nx, x(:, i), nseq, f(i), tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm, ok)
  end do
  !$omp end do
  deallocate(tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm)
  !$omp end parallel
end subroutine md_mga_fitness

subroutine md_mga_decode(ncfg, cfg, nx, x, nseq, f, tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm, ok)
  use md_kinds, only: dp
  use md_mga, only: mga_eval
  implicit none
  !f2py threadsafe
  integer, intent(in) :: ncfg, nx, nseq
  real(dp), intent(in) :: cfg(ncfg), x(nx)
  real(dp), intent(out) :: f, tn(nseq), rn(3, nseq), vin(3, nseq), vout(3, nseq), dvn(nseq), rpn(nseq)
  real(dp), intent(out) :: tdsm(nseq), rdsm(3, nseq), dvdsm(nseq)
  integer, intent(out) :: ok
  logical :: lok
  call mga_eval(cfg, nx, x, nseq, f, tn, rn, vin, vout, dvn, rpn, tdsm, rdsm, dvdsm, lok)
  ok = merge(1, 0, lok)
end subroutine md_mga_decode

! Taylor-series propagation (two-body: model 1, CR3BP: model 2), state only.
subroutine md_taylor(model, np, p, x0, t0, tf, eps, xf, nsteps, status)
  use md_kinds, only: dp
  use md_taylor, only: taylor_propagate
  implicit none
  !f2py threadsafe
  integer, intent(in) :: model, np
  real(dp), intent(in) :: p(np), x0(6), t0, tf, eps
  real(dp), intent(out) :: xf(6)
  integer, intent(out) :: nsteps, status
  call taylor_propagate(model, p, x0, t0, tf, eps, xf, nsteps, status)
end subroutine md_taylor

! Taylor-series propagation with exact 6x6 STM (two-body: model 1, CR3BP: model 2).
subroutine md_taylor_stm(model, np, p, x0, phi0, t0, tf, eps, xf, phif, nsteps, status)
  use md_kinds, only: dp
  use md_taylor, only: taylor_propagate_stm
  implicit none
  !f2py threadsafe
  integer, intent(in) :: model, np
  real(dp), intent(in) :: p(np), x0(6), phi0(6, 6), t0, tf, eps
  real(dp), intent(out) :: xf(6), phif(6, 6)
  integer, intent(out) :: nsteps, status
  call taylor_propagate_stm(model, p, x0, phi0, t0, tf, eps, xf, phif, nsteps, status)
end subroutine md_taylor_stm

! Spherical-harmonic gravity field slots (Pines nonsingular algorithm, normalized Stokes).
subroutine md_grav_set(slot, nd, mmax, mu, rref, rpole, w0, wdot, cbar, sbar)
  use md_kinds, only: dp
  use md_gravity, only: grav_set
  implicit none
  integer, intent(in) :: slot, nd, mmax
  real(dp), intent(in) :: mu, rref, rpole(3, 3), w0, wdot
  real(dp), intent(in) :: cbar(nd, nd), sbar(nd, nd)
  call grav_set(slot, nd - 1, mmax, mu, rref, rpole, w0, wdot, cbar, sbar)
end subroutine md_grav_set

subroutine md_grav_clear(slot)
  use md_gravity, only: grav_clear
  implicit none
  integer, intent(in) :: slot
  call grav_clear(slot)
end subroutine md_grav_clear

subroutine md_grav_eval(slot, t, r, a, G)
  use md_kinds, only: dp
  use md_gravity, only: grav_eval
  implicit none
  !f2py threadsafe
  integer, intent(in) :: slot
  real(dp), intent(in) :: t, r(3)
  real(dp), intent(out) :: a(3), G(3, 3)
  a = 0.0_dp; G = 0.0_dp
  call grav_eval(slot, t, r, a, G, .true.)
end subroutine md_grav_eval

! Fixed-step integrators (md_fixed): the state after each block of `every` steps and the largest energy error in it.
subroutine md_fixed_run(method, nc, c, gm1, gm2, w, x0, h, every, nrec, xrec, emax, status)
  use md_kinds, only: dp
  use md_fixed, only: fixed_run
  implicit none
  !f2py threadsafe
  integer, intent(in) :: method, nc, every, nrec
  real(dp), intent(in) :: c(nc), gm1, gm2, w, x0(6), h
  real(dp), intent(out) :: xrec(6, nrec), emax(nrec)
  integer, intent(out) :: status
  call fixed_run(method, nc, c, gm1, gm2, w, x0, h, int(every, 8), nrec, xrec, emax, status)
end subroutine md_fixed_run

! Sims-Flanagan leg mismatch (forward/backward Kepler arcs with mid-segment impulses).
subroutine md_sf_mismatch(n, x0, m0, x1, m1, u, dt, thrust, veff, mu, mm)
  use ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use md_kinds, only: dp
  use md_kepler, only: kepler_uv
  implicit none
  !f2py threadsafe
  integer, intent(in) :: n
  real(dp), intent(in) :: x0(6), m0, x1(6), m1, u(3, n), dt, thrust, veff, mu
  real(dp), intent(out) :: mm(7)
  real(dp) :: r(3), v(3), m, dv(3), rr(3), vv(3)
  integer :: i, nf, ierr
  nf = (n + 1) / 2
  r = x0(1:3); v = x0(4:6); m = m0
  do i = 1, nf
     call kepler_uv(r, v, dt / 2.0_dp, mu, rr, vv, ierr)
     if (ierr /= 0) then; mm = ieee_value(0.0_dp, ieee_quiet_nan); return; end if
     r = rr; v = vv
     dv = u(:, i) * thrust / m * dt / 1000.0_dp
     v = v + dv
     m = m * exp(-norm2(dv) / veff)
     call kepler_uv(r, v, dt / 2.0_dp, mu, rr, vv, ierr)
     if (ierr /= 0) then; mm = ieee_value(0.0_dp, ieee_quiet_nan); return; end if
     r = rr; v = vv
  end do
  mm(1:3) = r; mm(4:6) = v; mm(7) = m
  r = x1(1:3); v = x1(4:6); m = m1
  do i = n, nf + 1, -1
     call kepler_uv(r, v, -dt / 2.0_dp, mu, rr, vv, ierr)
     if (ierr /= 0) then; mm = ieee_value(0.0_dp, ieee_quiet_nan); return; end if
     r = rr; v = vv
     dv = u(:, i) * thrust / m * dt / 1000.0_dp
     v = v - dv
     m = m * exp(norm2(dv) / veff)
     call kepler_uv(r, v, -dt / 2.0_dp, mu, rr, vv, ierr)
     if (ierr /= 0) then; mm = ieee_value(0.0_dp, ieee_quiet_nan); return; end if
     r = rr; v = vv
  end do
  mm(1:3) = mm(1:3) - r; mm(4:6) = mm(4:6) - v; mm(7) = mm(7) - m
end subroutine md_sf_mismatch
