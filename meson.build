project('halo', 'c', 'fortran',
  version : '0.12.0',
  meson_version : '>= 1.1.0',
  default_options : ['warning_level=1', 'buildtype=release', 'optimization=3'])

py = import('python').find_installation(pure : false)
py_dep = py.dependency()

# The folders of NumPy. Meson refuses absolute paths to folders inside the source tree, where a virtual environment may be:
# those are given relative to it.
in_tree = '''import os, sys, numpy, numpy.f2py; p = getattr(sys.modules[sys.argv[1]], 'get_include')(); a, b = os.path.realpath(p), os.path.realpath(os.getcwd()); print(os.path.relpath(a, b) if os.path.normcase(a).startswith(os.path.normcase(b) + os.sep) else p)'''
incdir_numpy = run_command(py, ['-c', in_tree, 'numpy'], check : true).stdout().strip()
incdir_f2py = run_command(py, ['-c', in_tree, 'numpy.f2py'], check : true).stdout().strip()
inc_np = include_directories(incdir_numpy, incdir_f2py)

# OpenMP for the Fortran batch drivers only (Apple clang has no -fopenmp, and the
# C wrapper never needs it). gfortran links libgomp itself.
fc = meson.get_compiler('fortran')
omp_args = []
if get_option('openmp') and fc.has_argument('-fopenmp')
  omp_args = ['-fopenmp']
endif
add_project_arguments(omp_args, language : 'fortran')

add_project_arguments('-fno-math-errno', language : 'c')
add_project_arguments('-ffree-line-length-none', '-fimplicit-none', language : 'fortran')

kernel_src = files(
  'fortran/md_kinds.f90',
  'fortran/md_dop853_coeffs.f90',
  'fortran/md_ephem.f90',
  'fortran/md_gravity.f90',
  'fortran/md_models.f90',
  'fortran/md_integrator.f90',
  'fortran/md_kepler.f90',
  'fortran/md_mga.f90',
  'fortran/md_taylor.f90',
  'fortran/md_fixed.f90',
  'fortran/md_api.f90',
)

f2py_out = custom_target('_kernelsmodule.c',
  input : ['fortran/md_api.f90', 'fortran/.f2py_f2cmap'],
  output : ['_kernelsmodule.c', '_kernels-f2pywrappers.f'],
  command : [py, '-m', 'numpy.f2py', '@INPUT0@', '-m', '_kernels', '--lower',
             # a relative path: f2py ignores the file, and makes every real single precision,
             # when its path contains a space
             '--f2cmap', '@INPUT1@',
             '--build-dir', '@OUTDIR@'],
)

py.extension_module('_kernels',
  [kernel_src, f2py_out, incdir_f2py / 'fortranobject.c'],
  include_directories : inc_np,
  dependencies : [py_dep],
  link_args : omp_args,
  link_language : 'fortran',
  install : true,
  subdir : 'halo',
)

install_subdir('src/halo', install_dir : py.get_install_dir(), exclude_directories : ['__pycache__'])
