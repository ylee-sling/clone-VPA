#!/usr/bin/env python
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""End-to-end training of CMA-VPA on Task T2 (collaborative dual-arm assembly): data collection and Stages 1-5.

One command collects privileged-expert episodes on a balanced grid - the two
instructed assembly orders ("insert the red part first ..." / "insert the blue
part first ...") times the occlusion levels none / moderate / severe - with
wrist and third-person RGB-D views of each arm, runs the staged training of
Section 4.8 on the arm clone (:meth:`CloneConfig.arm`: 8 input channels,
twist + gripper chunks, ``d_a = 7``)

    Stage 1  representation      E_psi, P_omega   (JEPA + EMA target + VICReg, B = 512 >= d + 1), then frozen
    Stage 2  bus space           P_bus, RVQ       (on frozen latents, true FP32), then frozen
    Stage 3  master              J_Omega, heads   (decoded quantized uplinks, EMA target), then frozen
    Stage 4  clone policy        selector, v_theta (plans of the frozen master, plan dropout 0.1)
    Stage 5  DAgger              batched closed-loop rollouts behind twist-space Stage A and the arm
                                 executor's Stage B, expert relabelling

and writes a checkpoint bundle for ``run_sitl_demo.py --task t2 --checkpoint``.
The parameter count of the clone must equal the closed form of Table 3 for the
arm configuration (19,071,949). The barrier acts only in the Stage-5 rollouts,
never in a loss.

Profiles::

    python run_t2_training.py --profile smoke  --out runs/t2_smoke     # minutes, CPU or GPU, tiny networks
    python run_t2_training.py --profile ncp-l4 --out runs/t2 --data-dir /dev/shm/cma_vpa_t2
    python run_t2_training.py --profile ncp-l4 --out runs/t2 --data-dir /dev/shm/cma_vpa_t2 --resume

Any field of the profile can be overridden (``--episodes-per-cell 32``,
``--s1-steps 16000``, ``--occlusions none severe``, ...); ``--help`` lists them.
The implementation is :mod:`cma_vpa.training.pipeline` with
:mod:`cma_vpa.training.t2_task`.
"""

from cma_vpa.training.pipeline import main

if __name__ == "__main__":
    main(task="t2")
