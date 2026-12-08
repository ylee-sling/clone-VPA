#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""End-to-end training of CMA-VPA on Task T1 (antipodal crossing): data collection and Stages 1-5.

One command collects privileged-expert trajectories on a balanced grid (team
size x wind x passing side), runs the staged training of Section 4.8

    Stage 1  representation      E_psi, P_omega   (JEPA + EMA target + VICReg), then frozen
    Stage 2  bus space           P_bus, RVQ       (on frozen latents, true FP32), then frozen
    Stage 3  master              J_Omega, heads   (decoded quantized uplinks, EMA target), then frozen
    Stage 4  clone policy        selector, v_theta (plans of the frozen master, plan dropout 0.1)
    Stage 5  DAgger              closed-loop rollouts behind the safety layer, expert relabelling

and writes a checkpoint bundle for ``run_sitl_demo.py --checkpoint``. Every stage
is checkpointed, metrics go to ``<out>/metrics.jsonl`` and ``<out>/summary.json``.
The barrier (CBF-DeGG-Flow) acts only in the Stage-5 rollouts, never in a loss.

Profiles::

    python run_t1_training.py --profile smoke  --out runs/smoke     # minutes, CPU or GPU, tiny networks
    python run_t1_training.py --profile ncp-l4 --out runs/t1 --data-dir /dev/shm/cma_vpa_t1
    python run_t1_training.py --profile ncp-l4 --out runs/t1 --data-dir /dev/shm/cma_vpa_t1 --resume

Any field of the profile can be overridden (``--s1-steps 40000``, ``--episodes-per-cell 20``,
``--amp off``, ...); ``python run_t1_training.py --help`` lists them. The
implementation is :mod:`cma_vpa.training.pipeline`.
"""

from cma_vpa.training.pipeline import main

if __name__ == "__main__":
    main()
