! Fixed-step integrators for one light body near one or two heavy ones, symplectic methods included.
!
! Body 1 is at the origin, body 2 (if gm2 > 0) at (1, 0, 0) in axes that turn with the rate w about z.
! With q the position and p = dq/dt + w x q (the velocity without the turning of the axes) the energy is
!     H = p^2/2 - w (x p_y - y p_x) - gm1/|q| + V2(q),    V2 = -gm2/|q - (1,0,0)| + gm2 x
! The last term is there because body 1 is accelerated by body 2. w = 0, gm2 = 0 is the two-body problem;
! gm1 = 1 - mu, gm2 = mu, w = 1 is the circular restricted three-body problem, seen from its larger body.
!
! H is split into parts that can be solved exactly:
!   drift: p^2/2 - w L_z, straight motion and a rotation;   kick: the potentials, a change of p at fixed q
!   for the method of Wisdom and Holman the drift is the motion on a conic about body 1, the kick only V2.
module md_fixed
  use md_kinds, only: dp
  use md_kepler, only: kepler_uv
  implicit none
  private
  public :: fixed_run

contains

  pure subroutine drift(w, h, q, p)
    real(dp), intent(in) :: w, h
    real(dp), intent(inout) :: q(3), p(3)
    q = q + h * p
    if (w /= 0.0_dp) call turn(w * h, q, p)
  end subroutine drift

  ! The axes turn by the angle a: the components change by the opposite rotation.
  pure subroutine turn(a, q, p)
    real(dp), intent(in) :: a
    real(dp), intent(inout) :: q(3), p(3)
    real(dp) :: c, s
    c = cos(a); s = sin(a)
    q(1:2) = [c * q(1) + s * q(2), -s * q(1) + c * q(2)]
    p(1:2) = [c * p(1) + s * p(2), -s * p(1) + c * p(2)]
  end subroutine turn

  pure function force(gm1, gm2, q) result(f)
    real(dp), intent(in) :: gm1, gm2, q(3)
    real(dp) :: f(3), d(3)
    f = 0.0_dp
    if (gm1 /= 0.0_dp) f = -gm1 * q / norm2(q)**3
    if (gm2 /= 0.0_dp) then
       d = [q(1) - 1.0_dp, q(2), q(3)]
       f = f - gm2 * d / norm2(d)**3
       f(1) = f(1) - gm2
    end if
  end function force

  pure real(dp) function energy(gm1, gm2, w, q, p)
    real(dp), intent(in) :: gm1, gm2, w, q(3), p(3)
    energy = 0.5_dp * dot_product(p, p) - w * (q(1) * p(2) - q(2) * p(1)) - gm1 / norm2(q)
    if (gm2 /= 0.0_dp) energy = energy - gm2 / norm2([q(1) - 1.0_dp, q(2), q(3)]) + gm2 * q(1)
  end function energy

  pure subroutine rates(gm1, gm2, w, q, p, dq, dp_)
    real(dp), intent(in) :: gm1, gm2, w, q(3), p(3)
    real(dp), intent(out) :: dq(3), dp_(3)
    dq = p + w * [q(2), -q(1), 0.0_dp]
    dp_ = force(gm1, gm2, q) + w * [p(2), -p(1), 0.0_dp]
  end subroutine rates

  ! method: 1 Euler, 2 symplectic Euler, 3 composition of leapfrog steps with the weights c(1:nc)
  !         (nc = 1, c = 1: leapfrog itself), 4 classical Runge-Kutta, 5 Wisdom-Holman (same composition)
  ! x0 = (q, dq/dt). The state is stored after every `every` steps, nrec times; emax is the largest
  ! |H - H0| over all the steps since the last stored state.
  subroutine fixed_run(method, nc, c, gm1, gm2, w, x0, h, every, nrec, xrec, emax, status)
    integer, intent(in) :: method, nc, nrec
    integer(8), intent(in) :: every
    real(dp), intent(in) :: c(nc), gm1, gm2, w, x0(6), h
    real(dp), intent(out) :: xrec(6, nrec), emax(nrec)
    integer, intent(out) :: status
    real(dp) :: q(3), p(3), e0, e, a, b, k1(3), k2(3), k3(3), k4(3), l1(3), l2(3), l3(3), l4(3)
    integer :: i, j
    integer(8) :: n
    q = x0(1:3)
    p = x0(4:6) + w * [-q(2), q(1), 0.0_dp]
    e0 = energy(gm1, gm2, w, q, p)
    xrec = 0.0_dp; emax = 0.0_dp; status = 0
    do i = 1, nrec
       e = 0.0_dp
       do n = 1, every
          select case (method)
          case (1)
             call rates(gm1, gm2, w, q, p, k1, l1)
             q = q + h * k1
             p = p + h * l1
          case (2)
             p = p + h * force(gm1, gm2, q)
             call drift(w, h, q, p)
          case (3)
             ! half a drift, kick, half a drift; the drifts of neighbouring stages are joined
             b = 0.0_dp
             do j = 1, nc
                a = 0.5_dp * c(j) * h
                call drift(w, b + a, q, p)
                p = p + c(j) * h * force(gm1, gm2, q)
                b = a
             end do
             call drift(w, b, q, p)
          case (4)
             call rates(gm1, gm2, w, q, p, k1, l1)
             call rates(gm1, gm2, w, q + 0.5_dp * h * k1, p + 0.5_dp * h * l1, k2, l2)
             call rates(gm1, gm2, w, q + 0.5_dp * h * k2, p + 0.5_dp * h * l2, k3, l3)
             call rates(gm1, gm2, w, q + h * k3, p + h * l3, k4, l4)
             q = q + h / 6.0_dp * (k1 + 2.0_dp * (k2 + k3) + k4)
             p = p + h / 6.0_dp * (l1 + 2.0_dp * (l2 + l3) + l4)
          case (5)
             b = 0.0_dp
             do j = 1, nc
                a = 0.5_dp * c(j) * h
                call conic(b + a)
                p = p + c(j) * h * force(0.0_dp, gm2, q)
                b = a
             end do
             call conic(b)
          end select
          if (status /= 0) return
          e = max(e, abs(energy(gm1, gm2, w, q, p) - e0))
       end do
       xrec(1:3, i) = q
       xrec(4:6, i) = p + w * [q(2), -q(1), 0.0_dp]
       emax(i) = e
       if (.not. (e < huge(1.0_dp))) then
          status = 1
          return
       end if
    end do

  contains

    subroutine conic(dt)
      real(dp), intent(in) :: dt
      real(dp) :: r1(3), v1(3)
      integer :: ierr
      call kepler_uv(q, p, dt, gm1, r1, v1, ierr)
      if (ierr /= 0) then
         status = 2
         return
      end if
      q = r1; p = v1
      if (w /= 0.0_dp) call turn(w * dt, q, p)
    end subroutine conic

  end subroutine fixed_run

end module md_fixed
