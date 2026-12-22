"""AMP-PD experiment platform."""

import os

# The sandbox denies POSIX semaphores; force joblib/sklearn to run serially.
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

__version__ = "0.1.0"
