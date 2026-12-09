# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Staged training pipeline (Section 4.8): losses, data and the five stages.

One command runs expert collection and Stages 1-5 with checkpoints, JSON metrics
and a deployable bundle (:mod:`cma_vpa.training.pipeline`), for Task T1 and, with
the arm clone and :mod:`cma_vpa.training.t2_task`, for Task T2::

    python run_t1_training.py --profile smoke  --out runs/smoke      # tiny networks, minutes on a CPU
    python run_t1_training.py --profile ncp-l4 --out runs/t1         # full networks, one NVIDIA L4
    python run_sitl_demo.py --checkpoint runs/t1/bundle.pt --eval-suite t1
    python run_t2_training.py --profile ncp-l4 --out runs/t2         # dual-arm assembly
    python run_sitl_demo.py --task t2 --checkpoint runs/t2/bundle.pt --eval-suite t2

The stage scripts remain available one by one (each loads the previous checkpoint)::

    python -m cma_vpa.training.data          --out t1.pt --episodes 40
    python -m cma_vpa.training.stage1_repr   --data t1.pt --out ckpt/stage1.pt
    python -m cma_vpa.training.stage2_bus    --data t1.pt --init ckpt/stage1.pt --out ckpt/stage2.pt
    python -m cma_vpa.training.stage3_master --data t1.pt --init ckpt/stage2.pt --out ckpt/stage3.pt
    python -m cma_vpa.training.stage4_policy --data t1.pt --init ckpt/stage3.pt --out ckpt/stage4.pt
    python -m cma_vpa.training.stage5_dagger --data t1.pt --init ckpt/stage4.pt --out ckpt/stage5.pt
"""

from .losses import (bootstrap_weights, bus_loss, cfm_loss, jepa_loss, master_loss, policy_loss, sigreg,
                     vicreg_covariance, vicreg_variance)

__all__ = ["bootstrap_weights", "bus_loss", "cfm_loss", "jepa_loss", "master_loss", "policy_loss", "sigreg",
           "vicreg_covariance", "vicreg_variance"]
