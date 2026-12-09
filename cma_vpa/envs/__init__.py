# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Simulation environments: Task T1 (multi-UAV antipodal crossing) and Task T2 (dual-arm assembly)."""

from .quadrotor_sim import DrydenGust, QuadrotorTeam, WindConfig, WindModel, clip_norm
from .render import from_uint8, render_rgbd, to_uint8
from .expert import CrossingExpert, ExpertConfig, handedness_label, local_mode_labels, primitive_labels
from .dual_arm_sim import DualArmSim, PandaKinematics, matrix_to_quat, matrix_to_rotvec, rotvec_to_matrix
from .dual_arm_assembly import (AGENT_UIDS, INSTRUCTIONS as T2_INSTRUCTIONS, OCCLUSION_LEVELS, T2_PRIMITIVES,
                                T2_PROPRIO_STD_FLOOR, AssemblyConfig, AssemblyExpert, AssemblyModeMaster,
                                AssemblyResult, AssemblyRunner, DualArmAssemblyEnv, ExpertAssemblyPolicy,
                                LearnedAssemblyMaster, LearnedAssemblyPolicy, order_label, pd_ee_delta_pose_to_twist,
                                render_arm_views, role_labels, third_person_cameras, twist_to_pd_ee_delta_pose)
from .antipodal_crossing import (PROPRIO_STD_FLOOR, V_SCALE, YAW_RATE_SCALE, AntipodalCrossing, CrossingConfig,
                                 CrossingRunner, EpisodeResult, ExpertChunkPolicy, LearnedChunkPolicy, LearnedMaster,
                                 ModeMaster, ReservationGate, normalize_setpoint, proprio_scale, proprio_state)

__all__ = [
    "DualArmSim", "PandaKinematics", "matrix_to_quat", "matrix_to_rotvec", "rotvec_to_matrix",
    "AGENT_UIDS", "T2_INSTRUCTIONS", "OCCLUSION_LEVELS", "T2_PRIMITIVES", "AssemblyConfig", "AssemblyExpert",
    "AssemblyModeMaster", "AssemblyResult", "AssemblyRunner", "DualArmAssemblyEnv", "ExpertAssemblyPolicy",
    "LearnedAssemblyPolicy", "LearnedAssemblyMaster", "order_label", "pd_ee_delta_pose_to_twist", "role_labels",
    "twist_to_pd_ee_delta_pose", "render_arm_views", "third_person_cameras", "T2_PROPRIO_STD_FLOOR",
    "DrydenGust", "QuadrotorTeam", "WindConfig", "WindModel", "clip_norm",
    "from_uint8", "render_rgbd", "to_uint8",
    "CrossingExpert", "ExpertConfig", "handedness_label", "local_mode_labels", "primitive_labels",
    "V_SCALE", "YAW_RATE_SCALE", "AntipodalCrossing", "CrossingConfig", "CrossingRunner", "EpisodeResult",
    "ExpertChunkPolicy", "LearnedChunkPolicy", "LearnedMaster", "ModeMaster", "normalize_setpoint", "proprio_state",
    "PROPRIO_STD_FLOOR", "proprio_scale", "ReservationGate",
]
