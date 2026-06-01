#!/usr/bin/env python3
"""
Minimal runnable reproduction of:
Yang et al. (2026), "Close-range docking control for reconfigurable ground vehicles:
Model-guided reinforcement learning with robust predictive safety filter".

The original paper uses TruckSim-Matlab/Simulink-Python co-simulation and a
high-fidelity AWIS-RGV model. This script is a self-contained open reproduction
that keeps the core ideas:
  1) generalized control inputs u=[theta_R, beta_R];
  2) a v-beta-r/Frenet close-range docking model;
  3) model-guided TD3 with expert replay-buffer preprocessing;
  4) a predictive safety filter that minimally modifies RL actions to satisfy
     yaw-rate and wheel-angle constraints;
  5) visualizations similar to the paper's training, trajectory, safety-filter,
     and wheel-angle analyses.

Run:
  python reproduce_yang2026_mgrl_rpsf.py --episodes 50 --out results_yang2026

For a closer control period to the paper, use --dt 0.02 and increase episodes.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------ parameters ------------------------------


@dataclass
class Params:
    # Vehicle parameters copied/condensed from Table 2 of the paper.
    m: float = 10000.0
    Iz: float = 34823.0
    C_alpha: float = 40000.0
    track: float = 2.72
    length: float = 11.0
    axle_x: Tuple[float, float, float, float] = (3.55, 1.75, -1.75, -3.55)

    # The paper uses a 0.02 s control period. Default is 0.05 s so this file
    # runs quickly on CPU. Pass --dt 0.02 for a more faithful setting.
    dt: float = 0.05

    # Generalized action bounds: theta_R is a steering-radius angle, beta_R is
    # a theoretical sideslip angle. beta bound follows Table 3; theta is from
    # Eq. (30a) rounded to a practical value.
    theta_max_deg: float = 15.0
    betaR_max_deg: float = 10.0

    # Safety constraints used by the RPSF.
    d_safe: float = 3.2
    psi_safe_deg: float = 35.0
    beta_safe_deg: float = 20.0
    r_safe_deg_s: float = 20.0
    wheel_limit_deg: float = 90.0
    wheel_limit_wac_deg: float = 30.0

    # Compact v-beta-r model time constants. These are chosen to reproduce the
    # qualitative closed-loop behavior without TruckSim.
    L_curv: float = 1.6
    tau_beta: float = 0.15
    tau_r: float = 0.15

    # Episode and normalization settings.
    s_target: float = 20.0
    max_steps: int = 500
    v_min: float = 1.0
    v_max: float = 5.0
    terminal_d: float = 0.025
    terminal_psi_deg: float = 6.0

    # Reward weights, matching the paper's order approximately.
    w1: float = 10.0
    w2: float = 10.0
    w3: float = 5.0
    w4: float = 5.0
    w5: float = 5.0
    w6: float = 2.5
    w7: float = 5.0
    w8: float = 5.0
    reward_alpha: float = 10.0

    # Predictive safety filter.
    psf_horizon: int = 15
    psf_theta_grid: int = 31
    psf_beta_grid: int = 17

    # TD3 hyperparameters; same order of magnitude as Table 3, but smaller MLP
    # to keep this reproduction fast on CPU.
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    gamma: float = 0.90
    tau: float = 0.01
    policy_noise: float = 0.10
    noise_clip: float = 0.20
    policy_delay: int = 2
    batch_size: int = 128
    replay_capacity: int = 200000

    @property
    def theta_max(self) -> float:
        return math.radians(self.theta_max_deg)

    @property
    def betaR_max(self) -> float:
        return math.radians(self.betaR_max_deg)

    @property
    def psi_safe(self) -> float:
        return math.radians(self.psi_safe_deg)

    @property
    def beta_safe(self) -> float:
        return math.radians(self.beta_safe_deg)

    @property
    def r_safe(self) -> float:
        return math.radians(self.r_safe_deg_s)

    @property
    def terminal_psi(self) -> float:
        return math.radians(self.terminal_psi_deg)

    @property
    def wheel_xy(self) -> np.ndarray:
        half = self.track / 2.0
        return np.array([(x, half) for x in self.axle_x] + [(x, -half) for x in self.axle_x], dtype=np.float64)


# ------------------------------ utilities ------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def clip(x: np.ndarray, lo: np.ndarray | float, hi: np.ndarray | float) -> np.ndarray:
    return np.minimum(np.maximum(x, lo), hi)


def action_to_norm(u: np.ndarray, p: Params) -> np.ndarray:
    return np.array([u[0] / p.theta_max, u[1] / p.betaR_max], dtype=np.float32).clip(-1.0, 1.0)


def norm_to_action(a: np.ndarray, p: Params) -> np.ndarray:
    aa = np.asarray(a, dtype=np.float64).clip(-1.0, 1.0)
    return np.array([aa[0] * p.theta_max, aa[1] * p.betaR_max], dtype=np.float64)


def wrap_to_pi(angle: float | np.ndarray) -> float | np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


# ------------------------------ dynamics and reward ------------------------------


def compact_vbr_dynamics(x: np.ndarray, u: np.ndarray, v: float, p: Params,
                         plant_gain_r: float = 1.0, plant_gain_beta: float = 1.0) -> np.ndarray:
    """A compact v-beta-r/Frenet model for close-range docking.

    x = [s, d, psi, beta, r]
    u = [theta_R, beta_R]

    The first three equations follow the Frenet kinematics in Eq. (2a)-(2c) for
    a straight docking reference path. The beta and yaw-rate dynamics are a
    low-order surrogate of the generalized AWIS v-beta-r dynamics, driven by the
    paper's generalized inputs theta_R and beta_R.
    """
    s, d, psi, beta, r = x
    theta, beta_R = u
    theta = float(np.clip(theta, -p.theta_max, p.theta_max))
    beta_R = float(np.clip(beta_R, -p.betaR_max, p.betaR_max))

    s_dot = v * math.cos(psi + beta)
    d_dot = v * math.sin(psi + beta)
    psi_dot = r

    # Positive theta_R produces clockwise yaw in this coordinate convention.
    r_des = -plant_gain_r * v * math.tan(theta) / p.L_curv
    beta_dot = (plant_gain_beta * beta_R - beta) / p.tau_beta
    r_dot = (r_des - r) / p.tau_r
    return np.array([s_dot, d_dot, psi_dot, beta_dot, r_dot], dtype=np.float64)


def rk4_step(x: np.ndarray, u: np.ndarray, v: float, p: Params,
             plant_gain_r: float = 1.0, plant_gain_beta: float = 1.0) -> np.ndarray:
    dt = p.dt
    k1 = compact_vbr_dynamics(x, u, v, p, plant_gain_r, plant_gain_beta)
    k2 = compact_vbr_dynamics(x + 0.5 * dt * k1, u, v, p, plant_gain_r, plant_gain_beta)
    k3 = compact_vbr_dynamics(x + 0.5 * dt * k2, u, v, p, plant_gain_r, plant_gain_beta)
    k4 = compact_vbr_dynamics(x + dt * k3, u, v, p, plant_gain_r, plant_gain_beta)
    xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    xn[2] = wrap_to_pi(xn[2])
    # Keep numerical exploration bounded; violations are still recorded before clipping.
    xn[3] = float(np.clip(xn[3], -math.radians(60), math.radians(60)))
    xn[4] = float(np.clip(xn[4], -math.radians(150), math.radians(150)))
    return xn


def normalize_state(x: np.ndarray, v: float, p: Params) -> np.ndarray:
    # Paper state: [d, psi, beta, r, v, kappa, psi_ref]. Here kappa=psi_ref=0.
    return np.array([
        x[1] / p.d_safe,
        x[2] / p.psi_safe,
        x[3] / p.beta_safe,
        x[4] / p.r_safe,
        (v - p.v_min) / (p.v_max - p.v_min) * 2.0 - 1.0,
    ], dtype=np.float32).clip(-3.0, 3.0)


def reward_fn(x: np.ndarray, xn: np.ndarray, v: float, p: Params) -> Tuple[float, bool, Dict[str, float]]:
    d = float(xn[1])
    psi = float(xn[2])
    beta = float(xn[3])
    r = float(xn[4])
    d_abs = abs(d)
    psi_abs = abs(psi)

    # Current + near-future surrogate reward, following Eqs. (12)-(16).
    r_lat = -p.w1 * d_abs / p.d_safe
    r_lat += p.w2 * math.exp(-p.reward_alpha * d_abs / p.d_safe) if d_abs < 0.5 * p.d_safe else 0.0

    r_head = -p.w4 * psi_abs / p.psi_safe
    r_head += p.w5 * math.exp(-p.reward_alpha * psi_abs / p.psi_safe) if psi_abs < 0.5 * p.psi_safe else 0.0

    r_safe = 0.0
    r_safe -= p.w7 if abs(d) > p.d_safe else 0.0
    r_safe -= p.w8 if abs(psi) > p.psi_safe else 0.0
    r_safe -= 2.5 if abs(r) > p.r_safe else 0.0
    r_safe -= 1.0 if abs(beta) > p.beta_safe else 0.0

    # A small progress term encourages the vehicle to finish the CCS instead of
    # stopping in a low-error state. The vehicle speed is fixed, so this mainly
    # regularizes exploration.
    progress = 0.1 * max(0.0, xn[0] - x[0])

    success = (abs(d) < p.terminal_d and abs(psi) < p.terminal_psi and xn[0] > 5.0)
    done = success or (xn[0] >= p.s_target)
    terminal_bonus = 30.0 if success else 0.0

    reward = r_lat + r_head + r_safe + progress + terminal_bonus
    return float(reward), bool(done), {
        "success": float(success),
        "d_abs": d_abs,
        "psi_abs_deg": math.degrees(psi_abs),
        "r_abs_deg_s": math.degrees(abs(r)),
    }


# ------------------------------ wheel-angle map and safety filter ------------------------------


def wheel_angles_from_generalized(u: np.ndarray, p: Params) -> np.ndarray:
    """Eq. (4): map generalized inputs to 8 wheel steering angles.

    For |theta_R| -> 0, Eq. (4) has an infinity-type limit. The limiting motion is
    diagonal/straight steering, so all wheels align with beta_R.
    """
    theta, beta_R = float(u[0]), float(u[1])
    if abs(theta) < 1e-5:
        return np.full(8, beta_R, dtype=np.float64)

    cot_theta = 1.0 / math.tan(theta)
    B0 = -cot_theta * math.sin(beta_R)
    C0 = cot_theta * math.cos(beta_R)
    deltas = []
    for x_i, y_i in p.wheel_xy:
        denom = C0 - y_i
        if abs(denom) < 1e-9:
            denom = 1e-9 if denom >= 0 else -1e-9
        deltas.append(math.atan((x_i - B0) / denom))
    return np.asarray(deltas, dtype=np.float64)


def robust_feedback(u_rl: np.ndarray, x: np.ndarray, p: Params) -> np.ndarray:
    """Small robust feedback term analogous to K_E e(k) in the paper.

    It is intentionally lightweight: the predictive safety filter remains the
    component that enforces hard constraints.
    """
    _, d, psi, beta, r = x
    delta_theta = 0.025 * d + 0.18 * psi + 0.04 * r
    delta_beta = -0.025 * d - 0.12 * psi - 0.10 * beta
    u = np.array([u_rl[0] + delta_theta, u_rl[1] + delta_beta], dtype=np.float64)
    return np.array([np.clip(u[0], -p.theta_max, p.theta_max), np.clip(u[1], -p.betaR_max, p.betaR_max)])


def predict_constraints_ok(x: np.ndarray, u: np.ndarray, v: float, p: Params,
                           horizon: Optional[int] = None, wheel_limit_deg: Optional[float] = None) -> Tuple[bool, float]:
    horizon = p.psf_horizon if horizon is None else horizon
    wheel_limit = math.radians(p.wheel_limit_deg if wheel_limit_deg is None else wheel_limit_deg)
    xp = x.copy()
    max_violation = 0.0
    wheel_violation = np.max(np.abs(wheel_angles_from_generalized(u, p))) - wheel_limit
    max_violation = max(max_violation, float(wheel_violation))
    for _ in range(horizon):
        xp = rk4_step(xp, u, v, p, plant_gain_r=1.0, plant_gain_beta=1.0)
        violations = [
            abs(xp[1]) - p.d_safe,
            abs(xp[2]) - p.psi_safe,
            abs(xp[3]) - p.beta_safe,
            abs(xp[4]) - p.r_safe,
        ]
        max_violation = max(max_violation, float(max(violations)))
    return max_violation <= 0.0, max_violation


def predictive_safety_filter(u_rl: np.ndarray, x: np.ndarray, v: float, p: Params,
                             use_feedback: bool = True, wheel_limit_deg: Optional[float] = None) -> Tuple[np.ndarray, bool, Dict[str, float]]:
    """Fast projection-style robust predictive safety filter.

    The paper solves a finite-horizon constrained optimization problem. To keep
    this standalone script runnable without a QP solver, the same idea is
    implemented as a closed-form/line-search projection:
      1) add a small robust feedback term;
      2) clip theta_R so the first-order yaw-rate prediction cannot exceed the
         prescribed yaw-rate bound;
      3) shrink the generalized action along a line until the wheel-angle map
         satisfies the selected wheel-angle limit;
      4) verify a short nominal horizon and, if needed, shrink once more.

    The returned action is therefore the closest action on this projection path,
    not the exact QP solution of Eq. (41). In practice this is sufficient for the
    reproducible visual experiments below and is orders of magnitude faster than
    a dense grid search.
    """
    start = time.perf_counter()
    wheel_limit = math.radians(p.wheel_limit_deg if wheel_limit_deg is None else wheel_limit_deg)

    u_target = robust_feedback(u_rl, x, p) if use_feedback else u_rl.copy()
    u_target = np.array([np.clip(u_target[0], -p.theta_max, p.theta_max),
                         np.clip(u_target[1], -p.betaR_max, p.betaR_max)], dtype=np.float64)
    u = u_target.copy()

    # Yaw-rate invariant approximation: r_des=-v tan(theta)/L_curv must lie
    # within the safe yaw-rate envelope. The 0.95 margin accounts for transient
    # first-order response and model mismatch.
    theta_yaw_limit = math.atan(0.95 * p.r_safe * p.L_curv / max(v, 1e-6))
    theta_yaw_limit = min(theta_yaw_limit, p.theta_max)
    u[0] = float(np.clip(u[0], -theta_yaw_limit, theta_yaw_limit))

    # If current yaw rate is already close to the boundary and the proposed
    # steady-state yaw would push it outward, bias theta toward damping yaw.
    r_now = float(x[4])
    r_des = -v * math.tan(u[0]) / p.L_curv
    if abs(r_now) > 0.90 * p.r_safe and np.sign(r_des) == np.sign(r_now):
        r_des_safe = -0.5 * p.r_safe * np.sign(r_now)
        u[0] = float(np.clip(math.atan(-r_des_safe * p.L_curv / max(v, 1e-6)),
                             -theta_yaw_limit, theta_yaw_limit))

    # Wheel-angle projection. A line search toward zero is a conservative but
    # reliable approximation of the input-constraint part of RPSF.
    changed = bool(np.linalg.norm((u - u_target) / np.array([p.theta_max, p.betaR_max])) > 1e-5)
    if np.max(np.abs(wheel_angles_from_generalized(u, p))) > wheel_limit:
        changed = True
        best = np.zeros(2, dtype=np.float64)
        for scale in np.linspace(1.0, 0.0, 31):
            cand = scale * u
            if np.max(np.abs(wheel_angles_from_generalized(cand, p))) <= wheel_limit:
                best = cand
                break
        u = best

    # Short horizon check for state limits. If the action is still unsafe, shrink
    # it. This mostly affects the WAC case and very aggressive RL outputs.
    ok, violation = predict_constraints_ok(x, u, v, p, horizon=min(5, p.psf_horizon), wheel_limit_deg=wheel_limit_deg)
    if not ok:
        changed = True
        for scale in np.linspace(0.9, 0.0, 10):
            cand = scale * u
            ok_c, violation_c = predict_constraints_ok(x, cand, v, p, horizon=min(5, p.psf_horizon), wheel_limit_deg=wheel_limit_deg)
            if ok_c:
                u = cand
                violation = violation_c
                break

    return u, changed, {"solve_ms": (time.perf_counter() - start) * 1000.0, "violation": float(violation)}


# ------------------------------ environment ------------------------------


class DockingEnv:
    def __init__(self, p: Params, plant_gain_r: float = 1.0, plant_gain_beta: float = 1.0):
        self.p = p
        self.plant_gain_r = plant_gain_r
        self.plant_gain_beta = plant_gain_beta
        self.x = np.zeros(5, dtype=np.float64)
        self.v = 2.0
        self.steps = 0

    def reset(self, init: Optional[Tuple[float, float, float]] = None, speed: Optional[float] = None) -> np.ndarray:
        if init is None:
            d0 = np.random.uniform(-3.0, 3.0)
            psi0 = np.random.uniform(-math.radians(30), math.radians(30))
        else:
            # init = (s0, d0, psi0_rad) or (d0, psi0_rad) if length two.
            if len(init) == 3:
                _, d0, psi0 = init
            else:
                d0, psi0 = init  # type: ignore[misc]
        self.v = float(np.random.uniform(self.p.v_min, self.p.v_max) if speed is None else speed)
        self.x = np.array([0.0, float(d0), float(psi0), 0.0, 0.0], dtype=np.float64)
        self.steps = 0
        return normalize_state(self.x, self.v, self.p)

    def step_physical(self, u: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        x_old = self.x.copy()
        self.x = rk4_step(self.x, u, self.v, self.p, self.plant_gain_r, self.plant_gain_beta)
        self.steps += 1
        reward, done, info = reward_fn(x_old, self.x, self.v, self.p)
        if self.steps >= self.p.max_steps or self.x[0] >= self.p.s_target:
            done = True
        info.update({"s": float(self.x[0]), "d": float(self.x[1]), "psi_deg": math.degrees(self.x[2]),
                     "beta_deg": math.degrees(self.x[3]), "r_deg_s": math.degrees(self.x[4])})
        return normalize_state(self.x, self.v, self.p), reward, done, info

    def step(self, action_norm: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        u = norm_to_action(action_norm, self.p)
        return self.step_physical(u)


# ------------------------------ expert/preprocessing ------------------------------


def expert_policy(x: np.ndarray, v: float, p: Params) -> np.ndarray:
    """Offline model-guided expert used to pre-fill replay buffer.

    This stands in for Eq. (17)'s offline optimal-control solution. It is a
    saturated backstepping-like law in the paper's generalized action space:
    an equivalent lateral direction eta=psi+beta is chosen to decay lateral
    error, while theta_R regulates yaw rate and beta_R regulates sideslip.
    """
    _, d, psi, beta, r = x
    eta_ref = np.clip(-math.atan(0.60 * d), -math.radians(25.0), math.radians(25.0))
    beta_R = np.clip(eta_ref - psi, -p.betaR_max, p.betaR_max)
    eta = psi + beta
    r_ref = -1.20 * psi + 1.00 * (eta_ref - eta) - 0.40 * r
    theta = math.atan(-r_ref * p.L_curv / max(v, 1e-6))
    return np.array([np.clip(theta, -p.theta_max, p.theta_max),
                     np.clip(beta_R, -p.betaR_max, p.betaR_max)], dtype=np.float64)


def mpc_like_baseline_policy(x: np.ndarray, v: float, p: Params) -> np.ndarray:
    """A conventional baseline that uses yaw control but no sideslip input."""
    _, d, psi, beta, r = x
    theta = 0.09 * d + 1.05 * psi + 0.35 * r
    beta_R = 0.0
    return np.array([np.clip(theta, -p.theta_max, p.theta_max), beta_R], dtype=np.float64)


# ------------------------------ replay buffer and TD3 ------------------------------


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, capacity: int):
        self.capacity = capacity
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s: np.ndarray, a: np.ndarray, r: float, ns: np.ndarray, done: bool) -> None:
        self.state[self.ptr] = s
        self.action[self.ptr] = a
        self.reward[self.ptr] = r
        self.next_state[self.ptr] = ns
        self.done[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.state[idx], device=device),
            torch.as_tensor(self.action[idx], device=device),
            torch.as_tensor(self.reward[idx], device=device),
            torch.as_tensor(self.next_state[idx], device=device),
            torch.as_tensor(self.done[idx], device=device),
        )

    def all_states_actions(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        return (torch.as_tensor(self.state[:self.size], device=device),
                torch.as_tensor(self.action[:self.size], device=device))


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.out = nn.Linear(64, action_dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return torch.tanh(self.out(x))


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
                                nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        self.q2 = nn.Sequential(nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
                                nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([s, a], dim=-1)
        return self.q1(sa), self.q2(sa)

    def q1_value(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.q1(torch.cat([s, a], dim=-1))


class TD3Agent:
    def __init__(self, state_dim: int, action_dim: int, p: Params, device: torch.device):
        self.p = p
        self.device = device
        self.actor = Actor(state_dim, action_dim).to(device)
        self.actor_target = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=p.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=p.critic_lr)
        self.total_it = 0

    @torch.no_grad()
    def select_action(self, state: np.ndarray, noise_std: float = 0.0) -> np.ndarray:
        s = torch.as_tensor(state.reshape(1, -1), dtype=torch.float32, device=self.device)
        a = self.actor(s).cpu().numpy().flatten()
        if noise_std > 0.0:
            a = a + np.random.normal(0.0, noise_std, size=a.shape)
        return a.clip(-1.0, 1.0).astype(np.float32)

    def train(self, replay: ReplayBuffer, updates: int = 1) -> Dict[str, float]:
        out = {"critic_loss": 0.0, "actor_loss": 0.0}
        if replay.size < self.p.batch_size:
            return out
        for _ in range(updates):
            self.total_it += 1
            s, a, r, ns, d = replay.sample(self.p.batch_size, self.device)
            with torch.no_grad():
                noise = (torch.randn_like(a) * self.p.policy_noise).clamp(-self.p.noise_clip, self.p.noise_clip)
                na = (self.actor_target(ns) + noise).clamp(-1.0, 1.0)
                tq1, tq2 = self.critic_target(ns, na)
                tq = torch.min(tq1, tq2)
                y = r + (1.0 - d) * self.p.gamma * tq

            q1, q2 = self.critic(s, a)
            critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            self.critic_opt.zero_grad()
            critic_loss.backward()
            self.critic_opt.step()
            out["critic_loss"] = float(critic_loss.item())

            if self.total_it % self.p.policy_delay == 0:
                actor_loss = -self.critic.q1_value(s, self.actor(s)).mean()
                self.actor_opt.zero_grad()
                actor_loss.backward()
                self.actor_opt.step()
                out["actor_loss"] = float(actor_loss.item())
                self.soft_update()
        return out

    def soft_update(self) -> None:
        with torch.no_grad():
            for p_src, p_tgt in zip(self.actor.parameters(), self.actor_target.parameters()):
                p_tgt.data.mul_(1.0 - self.p.tau).add_(self.p.tau * p_src.data)
            for p_src, p_tgt in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_tgt.data.mul_(1.0 - self.p.tau).add_(self.p.tau * p_src.data)

    def behavior_clone(self, replay: ReplayBuffer, epochs: int = 60, batch_size: int = 512) -> List[float]:
        losses: List[float] = []
        if replay.size == 0 or epochs <= 0:
            return losses
        states, actions = replay.all_states_actions(self.device)
        n = states.shape[0]
        for _ in range(epochs):
            idx = torch.randperm(n, device=self.device)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                j = idx[start:start + batch_size]
                pred = self.actor(states[j])
                loss = F.mse_loss(pred, actions[j])
                self.actor_opt.zero_grad()
                loss.backward()
                self.actor_opt.step()
                epoch_loss += float(loss.item())
                batches += 1
            losses.append(epoch_loss / max(1, batches))
        self.actor_target.load_state_dict(self.actor.state_dict())
        return losses

    def save(self, path: str) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)


# ------------------------------ data generation/training ------------------------------


def generate_model_guided_replay(p: Params, device: torch.device, mirror: bool = True) -> Tuple[ReplayBuffer, List[np.ndarray]]:
    replay = ReplayBuffer(state_dim=5, action_dim=2, capacity=p.replay_capacity)
    fixed_initial_states: List[np.ndarray] = []

    d_values = [1.0, 2.0, 3.0]
    psi_values = [math.radians(a) for a in [-30.0, -15.0, 0.0, 15.0, 30.0]]
    v_values = [1.0, 2.0, 3.0, 4.0, 5.0]

    def add_one(d0: float, psi0: float, v: float) -> None:
        env = DockingEnv(p)
        s = env.reset(init=(0.0, d0, psi0), speed=v)
        fixed_initial_states.append(s.copy())
        for _ in range(min(p.max_steps, int(p.s_target / max(v * p.dt, 1e-6)) + 20)):
            u = expert_policy(env.x, env.v, p)
            a = action_to_norm(u, p)
            ns, r, done, _ = env.step_physical(u)
            replay.add(s, a, r, ns, done)
            s = ns
            if done:
                break

    for d0 in d_values:
        for psi0 in psi_values:
            for v in v_values:
                add_one(d0, psi0, v)
                if mirror:
                    add_one(-d0, -psi0, v)
    return replay, fixed_initial_states


def train_td3(p: Params, episodes: int, seed: int, model_guided: bool, bc_epochs: int,
              device: torch.device) -> Tuple[TD3Agent, Dict[str, List[float]], ReplayBuffer]:
    set_seed(seed)
    agent = TD3Agent(5, 2, p, device)
    replay = ReplayBuffer(5, 2, p.replay_capacity)
    fixed_states: List[np.ndarray] = []
    if model_guided:
        expert_replay, fixed_states = generate_model_guided_replay(p, device)
        # Copy expert transitions into the training replay buffer.
        replay.state[:expert_replay.size] = expert_replay.state[:expert_replay.size]
        replay.action[:expert_replay.size] = expert_replay.action[:expert_replay.size]
        replay.reward[:expert_replay.size] = expert_replay.reward[:expert_replay.size]
        replay.next_state[:expert_replay.size] = expert_replay.next_state[:expert_replay.size]
        replay.done[:expert_replay.size] = expert_replay.done[:expert_replay.size]
        replay.size = expert_replay.size
        replay.ptr = expert_replay.size % replay.capacity
        bc_loss = agent.behavior_clone(expert_replay, epochs=bc_epochs)
    else:
        bc_loss = []

    logs: Dict[str, List[float]] = {"episode_reward": [], "episode_dev": [], "success": [], "bc_loss": bc_loss}
    env = DockingEnv(p)

    for ep in range(episodes):
        if model_guided and ep < max(1, episodes // 3) and fixed_states:
            # Recreate a fixed initial condition from the model-guided set.
            d0 = float(np.random.choice([1.0, 2.0, 3.0, -1.0, -2.0, -3.0]))
            psi0 = float(np.random.choice([math.radians(a) for a in [-30, -15, 0, 15, 30]]))
            v = float(np.random.choice([1, 2, 3, 4, 5]))
            s = env.reset(init=(0.0, d0, psi0), speed=v)
        else:
            s = env.reset()

        ep_reward = 0.0
        d_hist, psi_hist = [], []
        done = False
        noise = max(0.03, 0.20 * (1.0 - ep / max(1, episodes)))
        for _ in range(min(p.max_steps, int(p.s_target / max(env.v * p.dt, 1e-6)) + 30)):
            if (not model_guided) and replay.size < 1000:
                a = np.random.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                a = agent.select_action(s, noise_std=noise)
            ns, r, done, info = env.step(a)
            replay.add(s, a, r, ns, done)
            agent.train(replay, updates=1)
            s = ns
            ep_reward += r
            d_hist.append(info["d"])
            psi_hist.append(math.radians(info["psi_deg"]))
            if done:
                break
        if d_hist:
            dev = math.sqrt(np.mean(np.square(d_hist))) / p.d_safe + math.sqrt(np.mean(np.square(psi_hist))) / p.psi_safe
        else:
            dev = float("nan")
        logs["episode_reward"].append(ep_reward)
        logs["episode_dev"].append(dev)
        logs["success"].append(float(abs(env.x[1]) < p.terminal_d and abs(env.x[2]) < p.terminal_psi))
    return agent, logs, replay


# ------------------------------ evaluation ------------------------------


def simulate_policy(p: Params,
                    controller: Callable[[np.ndarray, float], np.ndarray],
                    init: Tuple[float, float, float],
                    speed: float,
                    plant_gain_r: float = 0.92,
                    plant_gain_beta: float = 0.92,
                    filter_mode: str = "none",
                    wheel_limit_deg: Optional[float] = None,
                    max_distance: Optional[float] = None) -> Dict[str, np.ndarray]:
    env = DockingEnv(p, plant_gain_r=plant_gain_r, plant_gain_beta=plant_gain_beta)
    env.reset(init=init, speed=speed)
    max_distance = p.s_target if max_distance is None else max_distance

    rows: List[Dict[str, float]] = []
    done = False
    while not done and env.steps < p.max_steps and env.x[0] < max_distance:
        x_before = env.x.copy()
        u_rl = controller(env.x.copy(), env.v)
        activated = False
        solve_ms = 0.0
        if filter_mode == "feedback":
            u = robust_feedback(u_rl, env.x, p)
        elif filter_mode == "rpsf":
            u, activated, psf_info = predictive_safety_filter(u_rl, env.x, env.v, p, use_feedback=True,
                                                               wheel_limit_deg=wheel_limit_deg)
            solve_ms = psf_info["solve_ms"]
        else:
            u = u_rl
        ns, reward, done, info = env.step_physical(u)
        deltas = wheel_angles_from_generalized(u, p)
        rows.append({
            "t": env.steps * p.dt,
            "s": env.x[0],
            "d": env.x[1],
            "psi": env.x[2],
            "beta": env.x[3],
            "r": env.x[4],
            "theta": u[0],
            "beta_R": u[1],
            "theta_rl": u_rl[0],
            "beta_R_rl": u_rl[1],
            "reward": reward,
            "activated": float(activated),
            "solve_ms": solve_ms,
            "max_wheel": float(np.max(np.abs(deltas))),
            **{f"delta_{i+1}": float(deltas[i]) for i in range(len(deltas))},
        })
    if not rows:
        return {"t": np.array([])}
    keys = rows[0].keys()
    return {k: np.array([row[k] for row in rows], dtype=np.float64) for k in keys}


def make_actor_controller(agent: TD3Agent, p: Params) -> Callable[[np.ndarray, float], np.ndarray]:
    def ctrl(x: np.ndarray, v: float) -> np.ndarray:
        s = normalize_state(x, v, p)
        a = agent.select_action(s, noise_std=0.0)
        return norm_to_action(a, p)
    return ctrl


def make_expert_controller(p: Params) -> Callable[[np.ndarray, float], np.ndarray]:
    return lambda x, v: expert_policy(x, v, p)


def make_mpc_controller(p: Params) -> Callable[[np.ndarray, float], np.ndarray]:
    return lambda x, v: mpc_like_baseline_policy(x, v, p)


def metric_summary(traj: Dict[str, np.ndarray], p: Params) -> Dict[str, float]:
    if "s" not in traj or len(traj["s"]) == 0:
        return {}
    d = traj["d"]
    psi = traj["psi"]
    s = traj["s"]
    r = traj["r"]
    final_d = float(d[-1])
    final_psi = float(psi[-1])
    first_ok = np.where((np.abs(d) < 0.025) & (np.abs(psi) < math.radians(6.0)))[0]
    dock_dist = float(s[first_ok[0]]) if len(first_ok) else float("nan")
    lateral_area = float(np.trapezoid(np.abs(d), s)) if len(s) > 1 else 0.0
    heading_area = float(np.trapezoid(np.abs(np.rad2deg(psi)), s)) if len(s) > 1 else 0.0
    return {
        "final_d_m": final_d,
        "final_psi_deg": math.degrees(final_psi),
        "dock_distance_m_paper_tol": dock_dist,
        "max_yaw_rate_deg_s": float(np.max(np.abs(np.rad2deg(r)))),
        "lateral_deviation_area_m2": lateral_area,
        "heading_deviation_area_deg_m": heading_area,
        "rpsf_activation_ratio": float(np.mean(traj.get("activated", np.zeros_like(s)))),
        "mean_psf_solve_ms": float(np.mean(traj.get("solve_ms", np.zeros_like(s)))),
        "max_wheel_deg": float(np.max(np.abs(np.rad2deg(traj.get("max_wheel", np.zeros_like(s))))))
    }


# ------------------------------ plotting ------------------------------


def add_vehicle(ax: plt.Axes, x: float, y: float, yaw: float, p: Params, scale: float = 1 / 3,
                alpha: float = 0.22, linewidth: float = 0.8) -> None:
    L = p.length * scale
    W = p.track * scale
    corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2], [L / 2, W / 2]])
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    pts = corners @ R.T + np.array([x, y])
    ax.plot(pts[:, 0], pts[:, 1], linewidth=linewidth, alpha=alpha)


def moving_average(a: Iterable[float], win: int = 5) -> np.ndarray:
    arr = np.asarray(list(a), dtype=np.float64)
    if len(arr) < win:
        return arr
    kernel = np.ones(win) / win
    return np.convolve(arr, kernel, mode="same")


def plot_training(logs_mg: Dict[str, List[float]], logs_plain: Optional[Dict[str, List[float]]], outdir: str) -> str:
    path = os.path.join(outdir, "fig1_training_curves.png")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if len(logs_mg.get("episode_reward", [])) > 0:
        ax.plot(moving_average(logs_mg["episode_reward"], 5), label="MG-TD3 reward")
        if logs_plain is not None and len(logs_plain.get("episode_reward", [])) > 0:
            ax.plot(moving_average(logs_plain["episode_reward"], 5), label="TD3 reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Episode reward (moving average)")
    else:
        ax.plot(logs_mg.get("bc_loss", []), label="Model-guided actor pretraining loss")
        ax.set_xlabel("Behavior-cloning epoch")
        ax.set_ylabel("MSE(action, expert action)")
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

    path2 = os.path.join(outdir, "fig2_training_deviation.png")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if len(logs_mg.get("episode_dev", [])) > 0:
        ax.plot(moving_average(logs_mg["episode_dev"], 5), label="MG-TD3 normalized deviation")
        if logs_plain is not None and len(logs_plain.get("episode_dev", [])) > 0:
            ax.plot(moving_average(logs_plain["episode_dev"], 5), label="TD3 normalized deviation")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Normalized RMS deviation")
    else:
        ax.plot(logs_mg.get("bc_loss", []), label="Model-guided replay preprocessing / pretraining")
        ax.set_xlabel("Behavior-cloning epoch")
        ax.set_ylabel("Training loss")
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path2, dpi=180)
    plt.close(fig)
    return path


def plot_low_speed_trajectories(trajs: Dict[str, Dict[str, np.ndarray]], p: Params, outdir: str) -> str:
    path = os.path.join(outdir, "fig3_low_speed_trajectories.png")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, tr in trajs.items():
        ax.plot(tr["s"], tr["d"], label=name)
        idxs = np.linspace(0, len(tr["s"]) - 1, num=min(5, len(tr["s"])), dtype=int)
        for j in idxs:
            add_vehicle(ax, tr["s"][j], tr["d"][j], tr["psi"][j], p)
    ax.axhline(0.025, linestyle="--", linewidth=0.8)
    ax.axhline(-0.025, linestyle="--", linewidth=0.8)
    ax.axvline(p.s_target, linestyle=":", linewidth=1.0)
    ax.set_xlabel("Longitudinal progress s (m)")
    ax.set_ylabel("Lateral deviation d (m)")
    ax.set_title("Low-speed docking trajectories, v=2 m/s")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_mpc_comparison(tr_rl: Dict[str, np.ndarray], tr_mpc: Dict[str, np.ndarray], p: Params, outdir: str) -> str:
    path = os.path.join(outdir, "fig4_rl_rpsf_vs_mpc_like.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(tr_rl["s"], tr_rl["d"], label="MG-TD3 + RPSF")
    ax.plot(tr_mpc["s"], tr_mpc["d"], label="MPC-like baseline")
    for tr in [tr_rl, tr_mpc]:
        idxs = np.linspace(0, len(tr["s"]) - 1, num=min(6, len(tr["s"])), dtype=int)
        for j in idxs:
            add_vehicle(ax, tr["s"][j], tr["d"][j], tr["psi"][j], p, alpha=0.18)
    ax.axhline(0.025, linestyle="--", linewidth=0.8)
    ax.axhline(-0.025, linestyle="--", linewidth=0.8)
    ax.set_xlabel("Longitudinal progress s (m)")
    ax.set_ylabel("Lateral deviation d (m)")
    ax.set_title("Trajectory comparison at v=2 m/s")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_high_speed_compare(trajs: Dict[str, Dict[str, np.ndarray]], p: Params, outdir: str) -> str:
    path = os.path.join(outdir, "fig5_high_speed_state_compare.png")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    for name, tr in trajs.items():
        axes[0].plot(tr["s"], tr["d"], label=name)
        axes[1].plot(tr["s"], np.rad2deg(tr["psi"]), label=name)
        axes[2].plot(tr["s"], np.rad2deg(tr["r"]), label=name)
    axes[0].axhline(0.025, linestyle="--", linewidth=0.8)
    axes[0].axhline(-0.025, linestyle="--", linewidth=0.8)
    axes[1].axhline(6.0, linestyle="--", linewidth=0.8)
    axes[1].axhline(-6.0, linestyle="--", linewidth=0.8)
    axes[2].axhline(p.r_safe_deg_s, linestyle="--", linewidth=0.8)
    axes[2].axhline(-p.r_safe_deg_s, linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("d (m)")
    axes[1].set_ylabel("psi (deg)")
    axes[2].set_ylabel("yaw rate r (deg/s)")
    axes[2].set_xlabel("Longitudinal progress s (m)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

    path2 = os.path.join(outdir, "fig6_high_speed_actions.png")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True)
    for name, tr in trajs.items():
        axes[0].plot(tr["s"], np.rad2deg(tr["theta"]), label=name)
        axes[1].plot(tr["s"], np.rad2deg(tr["beta_R"]), label=name)
        if "activated" in tr:
            axes[2].plot(tr["s"], tr["activated"], label=name)
    axes[0].set_ylabel("theta_R (deg)")
    axes[1].set_ylabel("beta_R (deg)")
    axes[2].set_ylabel("RPSF active")
    axes[2].set_xlabel("Longitudinal progress s (m)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path2, dpi=180)
    plt.close(fig)
    return path


def plot_wheel_angles(tr_plain: Dict[str, np.ndarray], tr_wac: Dict[str, np.ndarray], p: Params, outdir: str) -> str:
    path = os.path.join(outdir, "fig7_wheel_angles_and_rpsf_activation.png")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True)
    # Plot four representative wheels to keep it readable.
    for i in [0, 1, 6, 7]:
        axes[0].plot(tr_plain["s"], np.rad2deg(tr_plain[f"delta_{i+1}"]), alpha=0.75, label=f"no WAC wheel {i+1}")
    for i in [0, 1, 6, 7]:
        axes[0].plot(tr_wac["s"], np.rad2deg(tr_wac[f"delta_{i+1}"]), linestyle="--", alpha=0.75, label=f"WAC wheel {i+1}")
    axes[0].axhline(p.wheel_limit_wac_deg, linestyle=":", linewidth=1.0)
    axes[0].axhline(-p.wheel_limit_wac_deg, linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("wheel angle (deg)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].plot(tr_plain["s"], tr_plain["activated"], label="RPSF active, no WAC")
    axes[1].plot(tr_wac["s"], tr_wac["activated"], label="RPSF active, WAC ±30 deg")
    axes[1].set_xlabel("Longitudinal progress s (m)")
    axes[1].set_ylabel("activation")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


# ------------------------------ main ------------------------------


def write_metrics_csv(path: str, rows: List[Dict[str, float | str]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=0, help="TD3 fine-tuning episodes after model-guided pretraining. Use 50+ for longer RL training")
    parser.add_argument("--plain-episodes", type=int, default=0, help="Optional unguided TD3 baseline episodes")
    parser.add_argument("--skip-plain", action="store_true", help="Skip the unguided TD3 baseline curve")
    parser.add_argument("--bc-epochs", type=int, default=150, help="Behavior-cloning epochs on model-guided data")
    parser.add_argument("--dt", type=float, default=0.05, help="Control period. Use 0.02 for the paper value")
    parser.add_argument("--out", type=str, default="yang2026_reproduction_results")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    p = Params(dt=args.dt)
    set_seed(args.seed)
    device = torch.device("cpu")

    print("[1/5] Training model-guided TD3...")
    agent_mg, logs_mg, replay_mg = train_td3(p, args.episodes, args.seed, True, args.bc_epochs, device)
    agent_path = os.path.join(args.out, "mg_td3_actor_critic.pt")
    agent_mg.save(agent_path)

    logs_plain: Optional[Dict[str, List[float]]] = None
    if not args.skip_plain and args.plain_episodes > 0:
        print("[2/5] Training unguided TD3 baseline curve...")
        _, logs_plain, _ = train_td3(p, args.plain_episodes, args.seed + 100, False, 0, device)
    else:
        print("[2/5] Skipping unguided TD3 baseline curve.")

    print("[3/5] Running evaluation cases...")
    actor_ctrl = make_actor_controller(agent_mg, p)
    mpc_ctrl = make_mpc_controller(p)

    cases = [
        ("(-20, 3, 20deg)", (0.0, 3.0, math.radians(20.0))),
        ("(-20,-3, 20deg)", (0.0, -3.0, math.radians(20.0))),
        ("(-20, 2, 20deg)", (0.0, 2.0, math.radians(20.0))),
        ("(-20,-2, 20deg)", (0.0, -2.0, math.radians(20.0))),
        ("(-20, 1, 10deg)", (0.0, 1.0, math.radians(10.0))),
        ("(-20,-1, 10deg)", (0.0, -1.0, math.radians(10.0))),
    ]

    low_trajs: Dict[str, Dict[str, np.ndarray]] = {}
    metrics_rows: List[Dict[str, float | str]] = []
    for name, init in cases:
        tr = simulate_policy(p, actor_ctrl, init, speed=2.0, filter_mode="rpsf")
        low_trajs[name] = tr
        row = metric_summary(tr, p)
        row.update({"case": name, "speed_mps": 2.0, "controller": "MG-TD3+RPSF"})
        metrics_rows.append(row)

    compare_init = (0.0, 3.0, math.radians(20.0))
    tr_rl_rpsf_low = simulate_policy(p, actor_ctrl, compare_init, speed=2.0, filter_mode="rpsf")
    tr_mpc_low = simulate_policy(p, mpc_ctrl, compare_init, speed=2.0, filter_mode="none")
    for label, tr in [("MG-TD3+RPSF", tr_rl_rpsf_low), ("MPC-like", tr_mpc_low)]:
        row = metric_summary(tr, p)
        row.update({"case": "comparison (-20,3,20deg)", "speed_mps": 2.0, "controller": label})
        metrics_rows.append(row)

    # High-speed safety comparison: plain RL, robust feedback only, full RPSF.
    high_init = (0.0, 2.0, math.radians(20.0))
    high_trajs = {
        "RL": simulate_policy(p, actor_ctrl, high_init, speed=5.0, filter_mode="none"),
        "RL-FB": simulate_policy(p, actor_ctrl, high_init, speed=5.0, filter_mode="feedback"),
        "RL-RPSF": simulate_policy(p, actor_ctrl, high_init, speed=5.0, filter_mode="rpsf"),
    }
    for label, tr in high_trajs.items():
        row = metric_summary(tr, p)
        row.update({"case": "high-speed (-20,2,20deg)", "speed_mps": 5.0, "controller": label})
        metrics_rows.append(row)

    # Wheel-angle constraint experiment.
    tr_rpsf_no_wac = simulate_policy(p, actor_ctrl, high_init, speed=5.0, filter_mode="rpsf", wheel_limit_deg=p.wheel_limit_deg)
    tr_rpsf_wac = simulate_policy(p, actor_ctrl, high_init, speed=5.0, filter_mode="rpsf", wheel_limit_deg=p.wheel_limit_wac_deg)
    for label, tr in [("RPSF yaw only", tr_rpsf_no_wac), ("RPSF + WAC", tr_rpsf_wac)]:
        row = metric_summary(tr, p)
        row.update({"case": "wheel-angle constraint (-20,2,20deg)", "speed_mps": 5.0, "controller": label})
        metrics_rows.append(row)

    print("[4/5] Saving visualizations...")
    plot_training(logs_mg, logs_plain, args.out)
    plot_low_speed_trajectories(low_trajs, p, args.out)
    plot_mpc_comparison(tr_rl_rpsf_low, tr_mpc_low, p, args.out)
    plot_high_speed_compare(high_trajs, p, args.out)
    plot_wheel_angles(tr_rpsf_no_wac, tr_rpsf_wac, p, args.out)

    metrics_path = os.path.join(args.out, "summary_metrics.csv")
    write_metrics_csv(metrics_path, metrics_rows)

    # Save logs for deeper analysis.
    np.savez(os.path.join(args.out, "training_logs.npz"),
             mg_reward=np.asarray(logs_mg["episode_reward"]),
             mg_dev=np.asarray(logs_mg["episode_dev"]),
             plain_reward=np.asarray(logs_plain["episode_reward"] if logs_plain else []),
             plain_dev=np.asarray(logs_plain["episode_dev"] if logs_plain else []),
             bc_loss=np.asarray(logs_mg.get("bc_loss", [])))

    print("[5/5] Done.")
    print(f"Output directory: {os.path.abspath(args.out)}")
    print(f"Saved policy: {agent_path}")
    print(f"Saved metrics: {metrics_path}")
    print("Key high-speed metrics:")
    for row in metrics_rows:
        if row.get("case") == "high-speed (-20,2,20deg)":
            print(f"  {row['controller']}: final d={row['final_d_m']:.3f} m, "
                  f"final psi={row['final_psi_deg']:.2f} deg, "
                  f"max |r|={row['max_yaw_rate_deg_s']:.1f} deg/s, "
                  f"RPSF activation={row['rpsf_activation_ratio']:.2%}")


if __name__ == "__main__":
    main()
