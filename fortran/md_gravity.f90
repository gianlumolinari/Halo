! Nonsingular spherical-harmonic gravity field using Pines' algorithm
! (Pines 1973, AIAA J. 11(11):1538-1542; Lundberg & Schutz 1988, JGCD 11(1):31-38)
! with fully normalized Stokes coefficients (Cbar_nm, Sbar_nm, geodesy convention).
!
! Evaluates the perturbing acceleration (degrees 2..nmax, orders 0..mmax) and
! its exact analytical 3x3 gravity gradient G = da/dr in inertial axes, rotating
! between inertial and body-fixed frames via IAU pole (alpha0, delta0) and
! prime-meridian rotation W(t) = W0 + Wdot * t (or fixed frame when Wdot = 0).
!
! Slots are read-only during propagation, so OpenMP batch drivers evaluate them
! concurrently without locking.
module md_gravity
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use md_kinds, only: dp
  implicit none
  private
  public :: grav_set, grav_clear, grav_eval, MAXGSLOT

  integer, parameter :: MAXGSLOT = 8

  type :: grav_t
     integer :: nmax = 0, mmax = 0
     real(dp) :: mu = 0.0_dp, rref = 0.0_dp
     ! Inertial-to-body-fixed rotation: R_bf(t) = Rz(W0 + Wdot * t) * R_pole
     ! where R_pole maps inertial vectors to body-equator frame (z along body pole).
     real(dp) :: rpole(3, 3) = 0.0_dp
     real(dp) :: w0 = 0.0_dp, wdot = 0.0_dp
     real(dp), allocatable :: C(:, :), S(:, :)         ! (0:nmax, 0:nmax) fully normalized
     real(dp), allocatable :: gnm(:, :), hnm(:, :)     ! vertical recursion coefficients
     real(dp), allocatable :: alpha(:, :)              ! derivative scale factor N_nm / N_{n,m+1}
     real(dp), allocatable :: diag(:), subdiag(:)      ! diagonal & subdiagonal factors
  end type grav_t

  type(grav_t), save :: gtab(MAXGSLOT)

contains

  subroutine grav_set(slot, nmax, mmax, mu, rref, rpole, w0, wdot, Cbar, Sbar)
    integer, intent(in) :: slot, nmax, mmax
    real(dp), intent(in) :: mu, rref, rpole(3, 3), w0, wdot
    real(dp), intent(in) :: Cbar(0:nmax, 0:nmax), Sbar(0:nmax, 0:nmax)
    integer :: n, m, mm
    if (slot < 1 .or. slot > MAXGSLOT) return
    call grav_clear(slot)
    if (nmax < 2) return
    mm = min(max(mmax, 0), nmax)
    associate (g => gtab(slot))
      g%nmax = nmax
      g%mmax = mm
      g%mu = mu
      g%rref = rref
      g%rpole = rpole
      g%w0 = w0
      g%wdot = wdot
      allocate(g%C(0:nmax, 0:nmax), g%S(0:nmax, 0:nmax))
      allocate(g%gnm(0:nmax, 0:nmax), g%hnm(0:nmax, 0:nmax), g%alpha(0:nmax, 0:nmax))
      allocate(g%diag(0:nmax), g%subdiag(0:nmax))
      g%C = Cbar
      g%S = Sbar
      ! Zero degree 0 and 1 (central point mass is handled by pm_term)
      g%C(0:1, :) = 0.0_dp
      g%S(0:1, :) = 0.0_dp
      g%gnm = 0.0_dp; g%hnm = 0.0_dp; g%alpha = 0.0_dp
      g%diag = 0.0_dp; g%subdiag = 0.0_dp
      g%diag(0) = 1.0_dp
      g%diag(1) = sqrt(3.0_dp)
      do n = 2, nmax
         g%diag(n) = sqrt(real(2 * n + 1, dp) / real(2 * n, dp))
      end do
      do n = 1, nmax
         g%subdiag(n) = sqrt(real(2 * n + 1, dp))
      end do
      do n = 2, nmax
         do m = 0, n - 2
            g%gnm(n, m) = sqrt(real((2 * n + 1) * (2 * n - 1), dp) / real((n - m) * (n + m), dp))
            g%hnm(n, m) = sqrt(real((2 * n + 1) * (n - m - 1) * (n + m - 1), dp) / &
                               real((2 * n - 3) * (n - m) * (n + m), dp))
         end do
      end do
      do n = 1, nmax
         g%alpha(n, 0) = sqrt(real(n * (n + 1), dp) / 2.0_dp)
         do m = 1, n - 1
            g%alpha(n, m) = sqrt(real((n - m) * (n + m + 1), dp))
         end do
      end do
    end associate
  end subroutine grav_set

  subroutine grav_clear(slot)
    integer, intent(in) :: slot
    if (slot < 1 .or. slot > MAXGSLOT) return
    associate (g => gtab(slot))
      if (allocated(g%C)) deallocate(g%C)
      if (allocated(g%S)) deallocate(g%S)
      if (allocated(g%gnm)) deallocate(g%gnm)
      if (allocated(g%hnm)) deallocate(g%hnm)
      if (allocated(g%alpha)) deallocate(g%alpha)
      if (allocated(g%diag)) deallocate(g%diag)
      if (allocated(g%subdiag)) deallocate(g%subdiag)
      g%nmax = 0; g%mmax = 0
    end associate
  end subroutine grav_clear

  ! Evaluate perturbing spherical-harmonic acceleration a_in and gravity gradient G_in
  ! at inertial position r_in and model time t, adding into (a, G).
  subroutine grav_eval(slot, t, r_in, a_in, G_in, want)
    integer, intent(in) :: slot
    real(dp), intent(in) :: t, r_in(3)
    real(dp), intent(inout) :: a_in(3), G_in(3, 3)
    logical, intent(in) :: want
    real(dp) :: W, cW, sW, Rz(3, 3), Rmat(3, 3), rbf(3)
    real(dp) :: rn2, rn, inv_r, s, tv, u, rho, rhop, ratio, rhop_n
    real(dp) :: a1, a2, a3, a4, abf(3), Gbf(3, 3)
    real(dp) :: a11, a12, a13, a23, a33, a14, a24, a34, a44
    real(dp) :: Dnm, Enm, Fnm, G2, H2, Anm, Ap, App, kfac, xhat(3)
    real(dp), allocatable :: A(:, :), rm(:), im(:)
    integer :: nmax, mmax, n, m, mlim, i, j

    if (slot < 1 .or. slot > MAXGSLOT) then
       a_in = ieee_value(0.0_dp, ieee_quiet_nan)
       if (want) G_in = ieee_value(0.0_dp, ieee_quiet_nan)
       return
    end if

    associate (g => gtab(slot))
      nmax = g%nmax
      mmax = g%mmax
      if (nmax < 2 .or. .not. allocated(g%C)) return

      ! Rotation matrix from inertial to body-fixed: Rmat = Rz(W(t)) * R_pole
      W = g%w0 + g%wdot * t
      cW = cos(W); sW = sin(W)
      Rz = 0.0_dp
      Rz(1, 1) = cW;  Rz(1, 2) = sW
      Rz(2, 1) = -sW; Rz(2, 2) = cW
      Rz(3, 3) = 1.0_dp
      Rmat = matmul(Rz, g%rpole)
      rbf = matmul(Rmat, r_in)

      rn2 = dot_product(rbf, rbf)
      if (rn2 <= tiny(1.0_dp)) then
         a_in = ieee_value(0.0_dp, ieee_quiet_nan)
         if (want) G_in = ieee_value(0.0_dp, ieee_quiet_nan)
         return
      end if
      rn = sqrt(rn2)
      inv_r = 1.0_dp / rn
      s = rbf(1) * inv_r
      tv = rbf(2) * inv_r
      u = rbf(3) * inv_r
      xhat = [s, tv, u]

      ! Allocate up to nmax + 2 columns? No, we only need m <= min(n, mmax + 2) capped at n
      allocate(A(0:nmax, 0:nmax), rm(0:nmax), im(0:nmax))
      A = 0.0_dp
      ! Cartesian powers (s + i*tv)^m
      rm(0) = 1.0_dp; im(0) = 0.0_dp
      do m = 1, nmax
         rm(m) = s * rm(m - 1) - tv * im(m - 1)
         im(m) = s * im(m - 1) + tv * rm(m - 1)
      end do

      ! Normalized Helmholtz polynomials Abar(n, m)
      A(0, 0) = 1.0_dp
      A(1, 1) = g%diag(1)
      A(1, 0) = g%subdiag(1) * u * A(0, 0)
      do n = 2, nmax
         A(n, n) = g%diag(n) * A(n - 1, n - 1)
         A(n, n - 1) = g%subdiag(n) * u * A(n - 1, n - 1)
         do m = 0, n - 2
            A(n, m) = g%gnm(n, m) * u * A(n - 1, m) - g%hnm(n, m) * A(n - 2, m)
         end do
      end do

      ratio = g%rref * inv_r
      rho = g%mu * inv_r * inv_r * ratio            ! at n=1; multiplied by ratio each step
      a1 = 0.0_dp; a2 = 0.0_dp; a3 = 0.0_dp; a4 = 0.0_dp
      a11 = 0.0_dp; a12 = 0.0_dp; a13 = 0.0_dp; a23 = 0.0_dp; a33 = 0.0_dp
      a14 = 0.0_dp; a24 = 0.0_dp; a34 = 0.0_dp; a44 = 0.0_dp

      do n = 2, nmax
         rho = rho * ratio                           ! mu/r^2 * (R/r)^n
         rhop_n = rho * inv_r                        ! mu/r^3 * (R/r)^n
         mlim = min(n, mmax)
         do m = 0, mlim
            if (g%C(n, m) == 0.0_dp .and. g%S(n, m) == 0.0_dp) cycle
            Anm = A(n, m)
            if (m < n) then
               Ap = g%alpha(n, m) * A(n, m + 1)
            else
               Ap = 0.0_dp
            end if
            Dnm = g%C(n, m) * rm(m) + g%S(n, m) * im(m)
            if (m >= 1) then
               Enm = g%C(n, m) * rm(m - 1) + g%S(n, m) * im(m - 1)
               Fnm = g%S(n, m) * rm(m - 1) - g%C(n, m) * im(m - 1)
               a1 = a1 + rho * real(m, dp) * Anm * Enm
               a2 = a2 + rho * real(m, dp) * Anm * Fnm
            end if
            a3 = a3 + rho * Ap * Dnm
            kfac = real(n + m + 1, dp)
            a4 = a4 - rho * (kfac * Anm + u * Ap) * Dnm

            if (want) then
               if (m + 2 <= n) then
                  App = g%alpha(n, m) * g%alpha(n, m + 1) * A(n, m + 2)
               else
                  App = 0.0_dp
               end if
               if (m >= 2) then
                  G2 = g%C(n, m) * rm(m - 2) + g%S(n, m) * im(m - 2)
                  H2 = g%S(n, m) * rm(m - 2) - g%C(n, m) * im(m - 2)
                  a11 = a11 + rhop_n * real(m * (m - 1), dp) * Anm * G2
                  a12 = a12 + rhop_n * real(m * (m - 1), dp) * Anm * H2
               end if
               if (m >= 1) then
                  a13 = a13 + rhop_n * real(m, dp) * Ap * Enm
                  a23 = a23 + rhop_n * real(m, dp) * Ap * Fnm
                  a14 = a14 - rhop_n * real(m, dp) * (kfac * Anm + u * Ap) * Enm
                  a24 = a24 - rhop_n * real(m, dp) * (kfac * Anm + u * Ap) * Fnm
               end if
               a33 = a33 + rhop_n * App * Dnm
               a34 = a34 - rhop_n * ((kfac + 1.0_dp) * Ap + u * App) * Dnm
               a44 = a44 + rhop_n * (kfac * (kfac + 2.0_dp) * Anm + (2.0_dp * kfac + 3.0_dp) * u * Ap + u * u * App) * Dnm
            end if
         end do
      end do

      abf(1) = a1 + s * a4
      abf(2) = a2 + tv * a4
      abf(3) = a3 + u * a4
      a_in = a_in + matmul(transpose(Rmat), abf)

      if (want) then
         rhop = a4 * inv_r
         do j = 1, 3
            do i = 1, 3
               Gbf(i, j) = a44 * xhat(i) * xhat(j)
            end do
            Gbf(j, j) = Gbf(j, j) + rhop
         end do
         Gbf(1, 1) = Gbf(1, 1) + a11 + 2.0_dp * s * a14
         Gbf(2, 2) = Gbf(2, 2) - a11 + 2.0_dp * tv * a24
         Gbf(3, 3) = Gbf(3, 3) + a33 + 2.0_dp * u * a34
         Gbf(1, 2) = Gbf(1, 2) + a12 + s * a24 + tv * a14
         Gbf(2, 1) = Gbf(1, 2)
         Gbf(1, 3) = Gbf(1, 3) + a13 + s * a34 + u * a14
         Gbf(3, 1) = Gbf(1, 3)
         Gbf(2, 3) = Gbf(2, 3) + a23 + tv * a34 + u * a24
         Gbf(3, 2) = Gbf(2, 3)

         G_in = G_in + matmul(transpose(Rmat), matmul(Gbf, Rmat))
      end if

      deallocate(A, rm, im)
    end associate
  end subroutine grav_eval

end module md_gravity
