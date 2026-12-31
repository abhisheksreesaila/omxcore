"""The engine's thread pool, for packages built on the core (omxcore_robot): the public names of kernels/_fpenv.mojo and _libc.mojo."""
from .kernels._fpenv import core_count, par_n, start_pool
from ._libc import pthread_join as join_thread
