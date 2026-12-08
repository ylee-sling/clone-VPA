# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Command line of the native Stage-A kernel (:mod:`cma_vpa.safety.native_qp`).

::

    python -m cma_vpa.safety.native_build --build             # compile (or reuse the cached library), print the status
    python -m cma_vpa.safety.native_build --build --force     # recompile
    python -m cma_vpa.safety.native_build --bench             # time one Stage-A team decision against PyTorch
    python -m cma_vpa.safety.native_build --build --require   # exit code 1 if the kernel is not available

This module is not imported by the package, so ``python -m`` runs it without
the "found in sys.modules" warning that running ``native_qp`` itself gives.
"""

from __future__ import annotations

from .native_qp import main

if __name__ == "__main__":
    raise SystemExit(main())
