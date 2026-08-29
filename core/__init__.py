"""HeatDoc core pipeline.

Importing this package sets a small number of process-wide environment
defaults. They are set here, before any submodule imports torch or faiss,
because both libraries ship their own copy of the OpenMP runtime and macOS
aborts the process when the second one initialises:

    OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib
    already initialized.

The failure is order-dependent and therefore intermittent -- a query path that
loads faiss first survives, one that loads torch first does not -- which makes
it exactly the kind of fault that would kill a long evaluation sweep halfway
through and leave a partial results file behind. Setting the variables at
package import removes the ordering dependence entirely.

Thread counts are pinned for the same reason reproducibility matters elsewhere
in this project: the latency table in the paper should describe the pipeline,
not whatever else the laptop happened to be doing. Callers that want more
threads can set the variables in the environment before importing, and these
defaults will not override them.
"""

from __future__ import annotations

import os

# Allow the duplicate OpenMP runtime rather than aborting. This is the
# documented workaround for the faiss/torch collision on macOS; the alternative
# is to build one of them from source against the other's runtime, which is not
# a reasonable requirement for reproducing an academic result.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Single-threaded OpenMP. This is not a tuning choice -- it is required for the
# process to survive. Measured on this machine (Apple M4, faiss-cpu 1.15,
# torch 2.13): with faiss loaded first, the first sentence-transformers encode
# aborts the process at OMP_NUM_THREADS=2 and 4, and succeeds only at 1.
# KMP_DUPLICATE_LIB_OK alone silences the diagnostic but does not prevent the
# abort. The cost is a slower one-time index build; the alternative is an
# evaluation sweep that dies at an unpredictable point.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__all__: list[str] = []
