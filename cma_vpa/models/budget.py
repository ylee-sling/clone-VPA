# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Closed-form parameter counts of the clone in the layout of Table 3.

:func:`analytic_budget` counts every module of :class:`~cma_vpa.models.ClonePolicy`
from the configuration alone (no module is built). For the defaults it gives
Table 3 (18,669,514 parameters, Task T1); for :meth:`CloneConfig.arm` (8 input
channels, ``d_a = 7``, Task T2) it gives 19,071,949: the patch embedding sees
twice the channels (+393,216), and the predictor input (+7,680) and the flow
field's action input and output layers (+1,539) see three more action channels.
The embedding tables (primitive and mode tokens) are not in Table 3.
"""

from __future__ import annotations

from typing import Dict

__all__ = ["analytic_budget", "TABLE3_T1_TOTAL", "TABLE3_T2_TOTAL"]

TABLE3_T1_TOTAL = 18_669_514
TABLE3_T2_TOTAL = 19_071_949


def _transformer_layer(width: int, ffn: int) -> int:
    """``nn.TransformerEncoderLayer``: attention ``4 W^2 + 4 W``, feed-forward ``2 W F + F + W``, two LayerNorms ``4 W``."""
    return 4 * width * width + 4 * width + 2 * width * ffn + ffn + width + 4 * width


def analytic_budget(cfg) -> Dict[str, int]:
    """Per-module parameter counts ``{encoder, text_proj, selector, predictor, solver, rvq, bus, plan_decoder}``
    and their ``total`` for a :class:`~cma_vpa.models.CloneConfig`."""
    W, p, C = cfg.vit_width, cfg.patch_size, cfg.in_channels
    h, w = cfg.image_size
    n_patches = (h // p) * (w // p)
    L = cfg.latent_dim
    encoder = (C * p * p * W + W) + W + (n_patches + 1) * W + cfg.vit_depth * _transformer_layer(W, 4 * W) \
        + 2 * W + (W * L + L)
    text_proj = cfg.text_dim * cfg.text_proj_dim + cfg.text_proj_dim
    width_in = L + cfg.goal_dim + cfg.proprio_dim + cfg.text_proj_dim + cfg.emb_dim
    selector = 0
    for hid in cfg.selector_hidden:
        selector += width_in * hid + hid
        width_in = hid
    selector += width_in * cfg.num_primitives + cfg.num_primitives
    a, hp = cfg.action_dim, cfg.pred_hidden
    predictor = cfg.n_heads * ((L + cfg.emb_dim + a) * hp + hp + (cfg.pred_layers - 1) * (hp * hp + hp) + hp * L + L)
    F, H = cfg.field_width, cfg.horizon
    solver = (a * F + F) + (H + 1) * F + ((cfg.cond_dim + cfg.time_dim) * F + F) \
        + cfg.field_depth * _transformer_layer(F, 4 * F) + len(cfg.cross_after) * (4 * F * F + 6 * F) \
        + 2 * F + (F * a + a) + F
    rvq = cfg.rvq_stages * cfg.rvq_size * cfg.bus_dim
    bus = L * cfg.bus_dim + cfg.bus_dim
    plan_decoder = cfg.bus_dim * cfg.n_plan_tokens * F + cfg.n_plan_tokens * F + cfg.num_modes * F
    out = {"encoder": encoder, "text_proj": text_proj, "selector": selector, "predictor": predictor,
           "solver": solver, "rvq": rvq, "bus": bus, "plan_decoder": plan_decoder}
    out["total"] = sum(out.values())
    return out
