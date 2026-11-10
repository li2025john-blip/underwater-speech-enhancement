"""Functions spawned pool workers can import (spawn pickles functions by module name)."""
import os
import signal


def die(_):
    os.kill(os.getpid(), signal.SIGKILL)   # what the OOM killer does


def blas_threads(_):
    from threadpoolctl import threadpool_info
    return sorted({i["num_threads"] for i in threadpool_info()})
