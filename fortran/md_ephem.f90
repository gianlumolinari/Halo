! Chebyshev ephemeris tables.
!
! Body states are fitted once per run from SPICE (or any other source) on the
! Python side and uploaded here. During propagation the tables are read-only,
! so OpenMP workers can evaluate them concurrently. SPICE itself is never
! called from inside an integration step.
!
! A table "slot" holds nbody bodies, each split into nseg segments of equal
! length h starting at t0, with ncoef Chebyshev coefficients per coordinate.
module md_ephem
  use md_kinds, only: dp
  implicit none
  private
  public :: ephem_set, ephem_clear, ephem_pos, ephem_posvel, ephem_nbody, ephem_bounds, MAXSLOT

  integer, parameter :: MAXSLOT = 8

  type :: table_t
     integer :: nbody = 0, ncoef = 0, nseg = 0, ncomp = 3
     real(dp) :: t0 = 0.0_dp, h = 1.0_dp
     real(dp), allocatable :: c(:,:,:,:)   ! (ncoef, ncomp, nseg, nbody); ncomp = 6 stores velocity fits
  end type table_t

  type(table_t), save :: tab(MAXSLOT)

contains

  subroutine ephem_set(slot, nbody, ncoef, ncomp, nseg, t0, h, coef)
    integer, intent(in) :: slot, nbody, ncoef, ncomp, nseg
    real(dp), intent(in) :: t0, h
    real(dp), intent(in) :: coef(ncoef, ncomp, nseg, nbody)
    if (slot < 1 .or. slot > MAXSLOT) return
    if (allocated(tab(slot)%c)) deallocate(tab(slot)%c)
    allocate(tab(slot)%c(ncoef, ncomp, nseg, nbody))
    tab(slot)%c = coef
    tab(slot)%ncomp = ncomp
    tab(slot)%nbody = nbody
    tab(slot)%ncoef = ncoef
    tab(slot)%nseg = nseg
    tab(slot)%t0 = t0
    tab(slot)%h = h
  end subroutine ephem_set

  subroutine ephem_clear(slot)
    integer, intent(in) :: slot
    if (slot < 1 .or. slot > MAXSLOT) return
    if (allocated(tab(slot)%c)) deallocate(tab(slot)%c)
    tab(slot)%nbody = 0
  end subroutine ephem_clear

  integer function ephem_nbody(slot)
    integer, intent(in) :: slot
    ephem_nbody = 0
    if (slot >= 1 .and. slot <= MAXSLOT) ephem_nbody = tab(slot)%nbody
  end function ephem_nbody

  subroutine ephem_bounds(slot, tmin, tmax, nbody)
    integer, intent(in) :: slot
    real(dp), intent(out) :: tmin, tmax
    integer, intent(out) :: nbody
    tmin = 0.0_dp; tmax = 0.0_dp; nbody = 0
    if (slot < 1 .or. slot > MAXSLOT) return
    if (.not. allocated(tab(slot)%c)) return
    tmin = tab(slot)%t0
    tmax = tab(slot)%t0 + real(tab(slot)%nseg, dp) * tab(slot)%h
    nbody = tab(slot)%nbody
  end subroutine ephem_bounds

  ! Locate the segment and the local Chebyshev variable s in [-1, 1].
  ! Optional `oob` is set when t falls outside [t0, t0 + nseg*h].
  pure subroutine locate(t, tb, k, s, oob)
    real(dp), intent(in) :: t
    type(table_t), intent(in) :: tb
    integer, intent(out) :: k
    real(dp), intent(out) :: s
    logical, intent(out), optional :: oob
    real(dp) :: u
    u = (t - tb%t0) / tb%h
    if (present(oob)) oob = (u < -1.0e-12_dp .or. u > real(tb%nseg, dp) + 1.0e-12_dp)
    k = int(floor(u)) + 1
    if (k < 1) k = 1
    if (k > tb%nseg) k = tb%nseg
    s = 2.0_dp * (u - real(k - 1, dp)) - 1.0_dp
  end subroutine locate

  subroutine ephem_pos(slot, j, t, r)
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
    integer, intent(in) :: slot, j
    real(dp), intent(in) :: t
    real(dp), intent(out) :: r(3)
    integer :: k, n
    real(dp) :: s, two_s, b0(3), b1(3), b2(3)
    if (slot < 1 .or. slot > MAXSLOT) then
       r = ieee_value(0.0_dp, ieee_quiet_nan); return
    end if
    associate (tb => tab(slot))
      if (.not. allocated(tb%c) .or. j < 1 .or. j > tb%nbody) then
         r = ieee_value(0.0_dp, ieee_quiet_nan); return
      end if
      call locate(t, tb, k, s)
      b1 = 0.0_dp; b2 = 0.0_dp
      two_s = 2.0_dp * s
      do n = tb%ncoef, 2, -1
         b0 = two_s * b1 - b2 + tb%c(n, 1:3, k, j)
         b2 = b1
         b1 = b0
      end do
      r = s * b1 - b2 + tb%c(1, 1:3, k, j)
    end associate
  end subroutine ephem_pos

  subroutine ephem_posvel(slot, j, t, r, v)
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
    integer, intent(in) :: slot, j
    real(dp), intent(in) :: t
    real(dp), intent(out) :: r(3), v(3)
    integer :: k, n
    real(dp) :: s, two_s, b0(3), b1(3), b2(3), d0(3), d1(3), d2(3)
    if (slot < 1 .or. slot > MAXSLOT) then
       r = ieee_value(0.0_dp, ieee_quiet_nan); v = r; return
    end if
    associate (tb => tab(slot))
      if (.not. allocated(tb%c) .or. j < 1 .or. j > tb%nbody) then
         r = ieee_value(0.0_dp, ieee_quiet_nan); v = r; return
      end if
      call locate(t, tb, k, s)
      two_s = 2.0_dp * s
      if (tb%ncomp >= 6) then
         ! fitted velocities (sources whose velocity is not d(position)/dt)
         b1 = 0.0_dp; b2 = 0.0_dp
         d1 = 0.0_dp; d2 = 0.0_dp
         do n = tb%ncoef, 2, -1
            b0 = two_s * b1 - b2 + tb%c(n, 1:3, k, j)
            b2 = b1; b1 = b0
            d0 = two_s * d1 - d2 + tb%c(n, 4:6, k, j)
            d2 = d1; d1 = d0
         end do
         r = s * b1 - b2 + tb%c(1, 1:3, k, j)
         v = s * d1 - d2 + tb%c(1, 4:6, k, j)
         return
      end if
      ! Clenshaw evaluation of position and its Chebyshev derivative
      b1 = 0.0_dp; b2 = 0.0_dp
      d1 = 0.0_dp; d2 = 0.0_dp
      do n = tb%ncoef, 2, -1
         d0 = 2.0_dp * b1 + two_s * d1 - d2
         b0 = two_s * b1 - b2 + tb%c(n, 1:3, k, j)
         b2 = b1; b1 = b0
         d2 = d1; d1 = d0
      end do
      r = s * b1 - b2 + tb%c(1, 1:3, k, j)
      v = (b1 + s * d1 - d2) * (2.0_dp / tb%h)
    end associate
  end subroutine ephem_posvel

end module md_ephem
