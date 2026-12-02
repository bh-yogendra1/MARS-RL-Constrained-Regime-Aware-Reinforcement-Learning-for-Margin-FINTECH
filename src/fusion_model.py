"""MARS-Fusion RL: Multi-Seed Ensemble CMDP Meta-RL + Multi-Horizon Core-Satellite + Conformal Guard.

Unifies the strongest empirically validated components from both MARS-RL branches:
1. Core Bedrock: 65% Equal-Weight + 35% Inverse-Volatility (diversified low-drawdown anchor).
2. Multi-Horizon Alpha Satellite: 50% (60d+120d)/Downside-Vol + 50% (120d+250d)*52wHigh/Vol,
   smoothly rank-tilted over top 35% assets on a 14-day low-churn rebalance schedule.
3. Dimension-Invariant CMDP PPO Meta-Controller Ensemble: observes 15-dim regime, dispersion,
   and portfolio risk state; directly controls `(alpha_mix, target_lev, guard_budget)` with
   asymmetric EMA smoothing, trained jointly on Dataset 1 + Dataset 2 + Stress Digital Twins.
4. Hard Conformal Exposure Guard (`q_t * sqrt(w^T Sigma_t w) <= budget_t`) enforced daily.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import CostConfig, EnvConfig
from .data import Panel
from .margin_env import MarginTradingEnv


@dataclass
class FusionConfig:
    hold_days: int = 12
    top_frac: float = 0.35
    alpha_min: float = 0.15
    alpha_max: float = 0.85
    lev_min: float = 0.65
    lev_max: float = 2.00
    budget_min: float = 0.026
    budget_max: float = 0.068
    alpha_ema: float = 0.25
    lev_ema_up: float = 0.25
    lev_ema_down: float = 0.50
    dd_budget: float = 0.16
    eta_down: float = 0.010
    turn_pen: float = 0.15
    sub_episode_len: int = 504


def compute_core_sat_units(panel: Panel, hold_days: int = 12, top_frac: float = 0.35) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute causal (T, N) Core, Satellite unit weights, spread signal, and EW daily log-returns."""
    T, N = panel.T, panel.N
    c = panel.close
    w_core_arr = np.full((T, N), 1.0 / N, dtype=np.float64)
    w_sat_arr = np.full((T, N), 1.0 / N, dtype=np.float64)
    spread_arr = np.zeros(T, dtype=np.float64)

    ew_lr = np.zeros(T, dtype=np.float64)
    ew_ret = np.mean(c[1:] / np.maximum(c[:-1], 1e-8) - 1.0, axis=1)
    ew_lr[:-1] = np.log(np.maximum(1.0 + ew_ret, 1e-6))

    last_core = np.full(N, 1.0 / N, dtype=np.float64)
    last_sat = np.full(N, 1.0 / N, dtype=np.float64)
    last_t = -hold_days

    for t in range(T):
        if t < 65:
            continue
        if (t - last_t) >= hold_days or t == 65:
            lr20 = np.diff(np.log(c[t - 20 : t + 1]), axis=0)
            tot_vol = np.std(lr20, axis=0) * np.sqrt(252) + 1e-4
            down_lr = np.where(lr20 < 0, lr20, 0.0)
            down_vol = np.sqrt(np.mean(down_lr**2, axis=0)) * np.sqrt(252) + 1e-4

            # Core: 60% Equal-Weight + 40% Inverse-Volatility
            inv_v = 1.0 / np.clip(tot_vol, 0.10, 1.50)
            inv_v /= inv_v.sum()
            last_core = 0.60 * (1.0 / N) + 0.40 * inv_v

            # Satellite: Fused multi-horizon Sortino + 52-week high proximity momentum
            r60 = c[t - 3] / c[t - 60] - 1.0
            if t >= 255:
                r120 = c[t - 5] / c[t - 120] - 1.0
                r250 = c[t - 5] / c[t - 250] - 1.0
                dist_high = c[t] / (np.max(c[t - 250 : t + 1], axis=0) + 1e-8)
                s_fast = (0.45 * r60 + 0.55 * r120) / down_vol
                s_slow = (0.60 * r120 + 0.40 * r250) * dist_high / tot_vol
                z1 = (s_fast - s_fast.mean()) / (s_fast.std() + 1e-6)
                z2 = (s_slow - s_slow.mean()) / (s_slow.std() + 1e-6)
                score = 0.50 * z1 + 0.50 * z2
            elif t >= 125:
                r120 = c[t - 5] / c[t - 120] - 1.0
                score = (0.4 * r60 + 0.6 * r120) / down_vol
            else:
                score = r60 / down_vol

            ranks = np.argsort(np.argsort(score))
            pct = ranks / max(len(ranks) - 1.0, 1.0)
            w_sat = np.maximum(pct - (1.0 - top_frac), 0.0)
            if w_sat.sum() > 1e-8:
                w_sat = w_sat / w_sat.sum()
            else:
                w_sat = np.full(N, 1.0 / N, dtype=np.float64)
            last_sat = w_sat
            last_t = t

        w_core_arr[t] = last_core
        w_sat_arr[t] = last_sat
        spread_arr[t] = float(np.std(last_sat - last_core) * np.sqrt(N))

    return w_core_arr, w_sat_arr, spread_arr, ew_lr


def build_meta_obs(panel: Panel, t: int, gross: float, dd: float, spread: float, conf_q: float) -> np.ndarray:
    """15-dim dimension-invariant regime + dispersion + portfolio risk observation."""
    mkt = panel.mkt[t]
    vol20 = max(float(panel.mkt_vol[t]), 1e-4)
    vol60 = max(float(panel.mkt[t, 5]), 0.08)
    vol_ratio = np.clip((vol20 / vol60) - 1.0, -2.0, 3.0)
    disp = float(panel.mkt[t, 8])
    extra = np.array(
        [
            vol_ratio,
            np.clip(conf_q / 3.0, 0.0, 3.0),
            np.clip(gross / 2.0, 0.0, 2.0),
            np.clip(dd * 5.0, 0.0, 3.0),
            np.clip(spread, 0.0, 3.0),
            np.clip(disp, -3.0, 3.0),
        ],
        dtype=np.float32,
    )
    return np.clip(np.concatenate([mkt.astype(np.float32), extra]), -5.0, 5.0)


def decode_meta_action(a: np.ndarray, fcfg: FusionConfig) -> tuple[float, float, float]:
    """Map PPO action in [-1, 1]^3 -> (alpha_mix, target_lev, guard_budget)."""
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
    u = 0.5 * (a + 1.0)
    alpha_mix = fcfg.alpha_min + u[0] * (fcfg.alpha_max - fcfg.alpha_min)
    target_lev = fcfg.lev_min + u[1] * (fcfg.lev_max - fcfg.lev_min)
    guard_budget = fcfg.budget_min + u[2] * (fcfg.budget_max - fcfg.budget_min)
    return float(alpha_mix), float(target_lev), float(guard_budget)


def apply_conformal_guard(w_target: np.ndarray, panel: Panel, t: int, budget: float) -> np.ndarray:
    """Hard execution-time conformal risk bound (never increases gross exposure)."""
    var = float(w_target @ panel.cov[t] @ w_target)
    bound = float(panel.conf_q[t]) * np.sqrt(max(var, 1e-12))
    scale = min(1.0, budget / bound) if bound > 0 else 1.0
    return w_target * scale


class MarsMetaEnv(gym.Env):
    """Dimension-invariant Control-Variate CMDP Meta-Environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        datasets: list[tuple[Panel, tuple[int, int], list[Panel]]],
        cost: CostConfig | None = None,
        fcfg: FusionConfig | None = None,
        twin_prob: float = 0.30,
        seed: int = 0,
    ):
        super().__init__()
        self.fcfg = fcfg or FusionConfig()
        self.cost = cost or CostConfig()
        self.twin_prob = twin_prob
        self.rng = np.random.default_rng(seed)

        self.entries = []
        for panel, split_rng, twins in datasets:
            p_cache = compute_core_sat_units(panel, self.fcfg.hold_days, self.fcfg.top_frac)
            t_caches = [compute_core_sat_units(tw, self.fcfg.hold_days, self.fcfg.top_frac) for tw in twins]
            self.entries.append((panel, split_rng, p_cache, twins, t_caches))

        self.observation_space = spaces.Box(-5.0, 5.0, (15,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)

        self.mu_margin = 2.0
        self.mu_dd = 1.0
        self._sim: MarginTradingEnv | None = None
        self._panel: Panel | None = None
        self._core: np.ndarray | None = None
        self._sat: np.ndarray | None = None
        self._spread: np.ndarray | None = None
        self._ew_lr: np.ndarray | None = None
        self._alpha_state = 0.45
        self._lev_state = 1.45
        self._gross = 0.0
        self._dd = 0.0
        self._base_cfg = EnvConfig(
            mode="long",
            lmax=2.0,
            reward="mars",
            risk_guard="none",
            dd_budget=self.fcfg.dd_budget,
            eta_down=self.fcfg.eta_down,
            turn_pen=self.fcfg.turn_pen,
        )

    def set_mu(self, mu_margin: float, mu_dd: float) -> None:
        self.mu_margin, self.mu_dd = float(mu_margin), float(min(mu_dd, 2.5))
        if self._sim is not None:
            self._sim.set_mu(self.mu_margin, self.mu_dd)

    def get_mu(self) -> tuple[float, float]:
        return self.mu_margin, self.mu_dd

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        idx = int(self.rng.integers(0, len(self.entries)))
        panel, split_rng, p_cache, twins, t_caches = self.entries[idx]
        if twins and self.rng.random() < self.twin_prob:
            ti = int(self.rng.integers(0, len(twins)))
            use_p = twins[ti]
            use_cache = t_caches[ti]
            lo, hi = 65, use_p.T
        else:
            use_p = panel
            use_cache = p_cache
            lo, hi = split_rng

        L = self.fcfg.sub_episode_len
        if hi - lo > L + 5:
            start = int(self.rng.integers(lo, hi - L))
            use_rng = (start, start + L)
        else:
            use_rng = (lo, hi)

        self._panel = use_p
        self._core, self._sat, self._spread, self._ew_lr = use_cache
        self._sim = MarginTradingEnv(use_p, self.cost, self._base_cfg, use_rng, seed=int(self.rng.integers(0, 100000)))
        self._sim.set_mu(self.mu_margin, self.mu_dd)
        self._sim.reset(options={"full": True})
        self._alpha_state = 0.45
        self._lev_state = 1.45
        self._gross = 0.0
        self._dd = 0.0
        t = self._sim.t
        return build_meta_obs(use_p, t, self._gross, self._dd, float(self._spread[t]), float(use_p.conf_q[t])), {}

    def step(self, action):
        t = self._sim.t
        alpha_raw, lev_raw, guard_budget = decode_meta_action(action, self.fcfg)
        self._alpha_state = (1.0 - self.fcfg.alpha_ema) * self._alpha_state + self.fcfg.alpha_ema * alpha_raw
        eta_lev = self.fcfg.lev_ema_down if lev_raw < self._lev_state else self.fcfg.lev_ema_up
        self._lev_state = (1.0 - eta_lev) * self._lev_state + eta_lev * lev_raw

        w_unit = (1.0 - self._alpha_state) * self._core[t] + self._alpha_state * self._sat[t]
        w_unit = w_unit / max(float(w_unit.sum()), 1e-12)
        w_target = w_unit * self._lev_state
        w_final = apply_conformal_guard(w_target, self._panel, t, guard_budget)

        _, raw_reward, terminated, truncated, info = self._sim.step_weights(w_final)
        self._gross = float(info.get("gross", 0.0))
        self._dd = float(info.get("dd", 0.0))
        cv_reward = raw_reward - 30.0 * float(self._ew_lr[t])

        t_next = min(self._sim.t, self._panel.T - 1)
        obs = build_meta_obs(
            self._panel,
            t_next,
            self._gross,
            self._dd,
            float(self._spread[t_next]),
            float(self._panel.conf_q[t_next]),
        )
        return obs, float(cv_reward), terminated, truncated, info


def make_fusion_policy(models, panel: Panel, fcfg: FusionConfig | None = None):
    """Create a fast deterministic policy callable (single model or list of ensemble models)."""
    cfg = fcfg or FusionConfig()
    model_list = models if isinstance(models, (list, tuple)) else [models]
    w_core, w_sat, spread, _ = compute_core_sat_units(panel, cfg.hold_days, cfg.top_frac)
    alpha_state = [0.45]
    lev_state = [1.45]

    def policy(_obs, env: MarginTradingEnv):
        t = env.t
        w_cur = env.current_weights()
        gross = float(np.abs(w_cur).sum())
        dd = max(0.0, 1.0 - env.eq / max(env.peak, 1e-9))
        meta_obs = build_meta_obs(panel, t, gross, dd, float(spread[t]), float(panel.conf_q[t]))
        acts = [m.predict(meta_obs, deterministic=True)[0] for m in model_list]
        act = np.mean(acts, axis=0)
        alpha_raw, lev_raw, guard_budget = decode_meta_action(act, cfg)
        alpha_state[0] = (1.0 - cfg.alpha_ema) * alpha_state[0] + cfg.alpha_ema * alpha_raw
        eta_lev = cfg.lev_ema_down if lev_raw < lev_state[0] else cfg.lev_ema_up
        lev_state[0] = (1.0 - eta_lev) * lev_state[0] + eta_lev * lev_raw

        w_unit = (1.0 - alpha_state[0]) * w_core[t] + alpha_state[0] * w_sat[t]
        w_unit = w_unit / max(float(w_unit.sum()), 1e-12)
        w_target = w_unit * lev_state[0]
        w_final = apply_conformal_guard(w_target, panel, t, guard_budget)
        return "w", w_final

    return policy
