! Kinds and constants shared by every kernel.
module md_kinds
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  private
  public :: dp, pi, twopi

  integer, parameter :: dp = real64
  real(dp), parameter :: pi = 3.14159265358979323846264338327950288_dp
  real(dp), parameter :: twopi = 2.0_dp * pi
end module md_kinds
