"""MARS-Fusion RL: Risk-Aware Regime-Adaptive Constrained RL.

Five core risk-aware & regime-adaptive mechanisms:
1. CVaR-Aware Reward: Penalizes rolling left-tail losses (worst-10% 20d return tail) in CMDP training.
2. Dynamic Leverage Controller: Full [0.25x, 1.85x] continuous leverage range with fast-cut Asymmetric EMA.
3. Drawdown-Aware Constraints: Tighter CMDP dd_budget (0.11) + smooth causal drawdown throttle above 10% DD.
4. Early Crash Detection: 22-dim state with Mahalanobis Turbulence, Vol-Acceleration (vol5/vol20), & DD-Velocity,
   activating the Defensive Crash-Shield (w_def) on early regime transitions.
5. Adaptive Regime Risk Budget: Scales Conformal Guard budget across Normal, Volatile, & Crash regimes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import CostConfig, EnvConfig
from .data import Panel
from .margin_env import MarginTradingEnv


@dataclass
class FusionConfig:
    hold_days: int = 15
    top_frac: float = 0.65
    alpha_min: float = 0.25
    alpha_max: float = 0.70
    def_min: float = 0.00
    def_max: float = 0.35
    lev_min: float = 0.25
    lev_max: float = 1.85
    budget_min: float = 0.010
    budget_max: float = 0.072
    mix_ema: float = 0.25
    lev_ema_up: float = 0.25
    lev_ema_down: float = 0.65
    dd_budget: float = 0.13
    eta_down: float = 0.012
    turn_pen: float = 0.12
    cvar_pen: float = 25.0
    sub_episode_len: int = 504
    # v2_mode flags (default False preserves all legacy behavior)
    v2_mode: bool = False
    decision_every: int = 5
    core_mode: str = "hrp"
    use_alpha: bool = True
    hard_overrides: bool = True
    operating_point: str = "aggressive"
    reward_mode: str = "mars"
    kappa_mv: float = 0.03
    lev_deadband: float = 0.0
    def_deadband: float = 0.0
    act_pen: float = 0.0


def compute_core_sat_units(
    panel: Panel,
    hold_days: int = 15,
    top_frac: float = 0.65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute causal (T, N) HRP Core, Residual Momentum, Defensive sleeves + Turbulence, Vol-Accel & macro signals."""
    T, N = panel.T, panel.N
    c = panel.close
    w_core_arr = np.full((T, N), 1.0 / N, dtype=np.float64)
    w_alpha_arr = np.full((T, N), 1.0 / N, dtype=np.float64)
    w_def_arr = np.full((T, N), 1.0 / N, dtype=np.float64)
    spread_alpha = np.zeros(T, dtype=np.float64)
    spread_def = np.zeros(T, dtype=np.float64)
    breadth200 = np.zeros(T, dtype=np.float64)
    trend120 = np.zeros(T, dtype=np.float64)
    turb_arr = np.zeros(T, dtype=np.float64)
    vol_accel_arr = np.zeros(T, dtype=np.float64)

    ew_lr = np.zeros(T, dtype=np.float64)
    ew_ret = np.mean(c[1:] / np.maximum(c[:-1], 1e-8) - 1.0, axis=1)
    ew_lr[:-1] = np.log(np.maximum(1.0 + ew_ret, 1e-6))
    daily_lr = np.zeros((T, N), dtype=np.float64)
    daily_lr[1:] = np.log(np.maximum(c[1:] / np.maximum(c[:-1], 1e-8), 1e-6))

    last_core = np.full(N, 1.0 / N, dtype=np.float64)
    last_alpha = np.full(N, 1.0 / N, dtype=np.float64)
    last_def = np.full(N, 1.0 / N, dtype=np.float64)
    last_t = -hold_days

    for t in range(T):
        if t >= 25:
            ew_5 = float(np.std(ew_lr[t - 5 : t]) * np.sqrt(252))
            ew_20 = max(float(panel.mkt_vol[t]), 1e-4)
            vol_accel_arr[t] = float(np.clip((ew_5 / ew_20) - 1.0, -1.5, 3.0))

        if t >= 65:
            mu_60 = np.mean(daily_lr[t - 60 : t], axis=0)
            diff_t = daily_lr[t] - mu_60
            reg_cov = panel.cov[t] + 1e-6 * np.eye(N)
            try:
                inv_d = np.linalg.solve(reg_cov, diff_t)
                turb_arr[t] = float(np.clip(np.log1p(max(float(diff_t @ inv_d) / N, 0.0)), 0.0, 4.0))
            except np.linalg.LinAlgError:
                turb_arr[t] = 0.0

        if t >= 200:
            sma200 = np.mean(c[t - 200 : t + 1], axis=0)
            breadth200[t] = float(np.mean(c[t] > sma200) * 2.0 - 1.0)
        if t >= 120:
            trend120[t] = float(np.mean(c[t] / np.maximum(c[t - 120], 1e-8) - 1.0) * 3.0)

        if t < 65:
            continue
        if (t - last_t) >= hold_days or t == 65:
            cov = panel.cov[t]
            std = np.sqrt(np.maximum(np.diag(cov), 1e-10))
            corr = cov / np.outer(std, std)
            avg_corr = np.clip(np.mean(corr, axis=1), 0.15, 1.0)
            rp = 1.0 / (std * np.sqrt(252) * avg_corr)
            rp = np.clip(rp, 0.2 * np.median(rp), 3.0 * np.median(rp))
            rp /= rp.sum()

            # Sleeve 1: Correlation-Adjusted HRP Core
            raw_core = 0.45 * (1.0 / N) + 0.55 * rp
            last_core = 0.50 * last_core + 0.50 * raw_core
            last_core /= last_core.sum()

            # Sleeve 2: Residual Idiosyncratic Momentum + 52w-High Proximity
            ret_win = daily_lr[t - 60 : t + 1]
            mkt_w = np.mean(ret_win, axis=1)
            m_var = np.var(mkt_w) + 1e-10
            betas = np.array([np.cov(ret_win[:, i], mkt_w)[0, 1] / m_var for i in range(N)])
            res_win = ret_win - np.outer(mkt_w, betas)
            res_vol = np.std(res_win, axis=0) * np.sqrt(252) + 1e-4

            r60 = c[t - 3] / c[t - 60] - 1.0
            res60 = (r60 - betas * np.mean(r60)) / res_vol
            if t >= 255:
                r120 = c[t - 5] / c[t - 120] - 1.0
                res120 = (r120 - betas * np.mean(r120)) / res_vol
                dist_h = c[t] / (np.max(c[t - 250 : t + 1], axis=0) + 1e-8)
                z1 = (res60 - res60.mean()) / (res60.std() + 1e-6)
                z2 = (res120 - res120.mean()) / (res120.std() + 1e-6)
                z3 = (dist_h - dist_h.mean()) / (dist_h.std() + 1e-6)
                score = 0.45 * z1 + 0.35 * z2 + 0.20 * z3
            elif t >= 125:
                r120 = c[t - 5] / c[t - 120] - 1.0
                res120 = (r120 - betas * np.mean(r120)) / res_vol
                score = 0.55 * res60 + 0.45 * res120
            else:
                score = res60

            ranks = np.argsort(np.argsort(score)) / max(N - 1.0, 1.0)
            raw_alpha = np.maximum(ranks - (1.0 - top_frac), 0.0) * rp
            if raw_alpha.sum() > 1e-8:
                raw_alpha /= raw_alpha.sum()
            else:
                raw_alpha = last_core.copy()
            last_alpha = 0.40 * last_alpha + 0.60 * raw_alpha
            last_alpha /= last_alpha.sum()

            # Sleeve 3: Defensive Low-Downside-Vol Crash Shield
            down_lr = np.where(ret_win < 0, ret_win, 0.0)
            down_vol = np.sqrt(np.mean(down_lr**2, axis=0)) * np.sqrt(252) + 1e-4
            def_score = 1.0 / np.clip(down_vol, 0.08, 1.50) ** 1.5
            d_ranks = np.argsort(np.argsort(def_score)) / max(N - 1.0, 1.0)
            raw_def = np.where(d_ranks >= 0.55, def_score, 0.0)
            if raw_def.sum() > 1e-8:
                raw_def /= raw_def.sum()
            else:
                raw_def = rp.copy()
            last_def = 0.50 * last_def + 0.50 * raw_def
            last_def /= last_def.sum()

            last_t = t

        w_core_arr[t] = last_core
        w_alpha_arr[t] = last_alpha
        w_def_arr[t] = last_def
        spread_alpha[t] = float(np.std(last_alpha - last_core) * np.sqrt(N))
        spread_def[t] = float(np.std(last_def - last_core) * np.sqrt(N))

    return w_core_arr, w_alpha_arr, w_def_arr, spread_alpha, spread_def, breadth200, trend120, turb_arr, vol_accel_arr, ew_lr


def build_meta_obs(
    panel: Panel,
    t: int,
    gross: float,
    dd: float,
    dd_vel: float,
    sp_alpha: float,
    sp_def: float,
    b200: float,
    tr120: float,
    turb: float,
    vol_accel: float,
) -> np.ndarray:
    """22-dim dimension-invariant regime, early-crash, breadth, & portfolio risk observation."""
    mkt = panel.mkt[t]
    vol20 = max(float(panel.mkt_vol[t]), 1e-4)
    vol60 = max(float(panel.mkt[t, 5]), 0.08)
    vol_ratio = np.clip((vol20 / vol60) - 1.0, -2.0, 3.0)
    conf_q = float(panel.conf_q[t])
    disp = float(panel.mkt[t, 8])
    m_ret20 = float(panel.mkt[t, 2])
    extra = np.array(
        [
            vol_ratio,
            np.clip(vol_accel, -1.5, 3.0),
            np.clip(turb, 0.0, 4.0),
            np.clip(tr120, -3.0, 3.0),
            np.clip(b200, -1.0, 1.0),
            np.clip(conf_q / 3.0, 0.0, 3.0),
            np.clip(gross / 2.0, 0.0, 2.0),
            np.clip(dd * 5.0, 0.0, 3.0),
            np.clip(dd_vel * 20.0, -3.0, 3.0),
            np.clip(sp_alpha, 0.0, 3.0),
            np.clip(sp_def, 0.0, 3.0),
            np.clip(m_ret20, -3.0, 3.0),
            np.clip(disp, -3.0, 3.0),
        ],
        dtype=np.float32,
    )
    return np.clip(np.concatenate([mkt.astype(np.float32), extra]), -5.0, 5.0)


def decode_meta_action(a: np.ndarray, fcfg: FusionConfig) -> tuple[float, float, float, float]:
    """Map PPO action in [-1, 1]^4 -> (alpha_mix, def_mix, target_lev, guard_budget)."""
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
    u = 0.5 * (a + 1.0)
    alpha_mix = fcfg.alpha_min + u[0] * (fcfg.alpha_max - fcfg.alpha_min)
    def_mix = fcfg.def_min + u[1] * (fcfg.def_max - fcfg.def_min)
    target_lev = fcfg.lev_min + u[2] * (fcfg.lev_max - fcfg.lev_min)
    guard_budget = fcfg.budget_min + u[3] * (fcfg.budget_max - fcfg.budget_min)
    return float(alpha_mix), float(def_mix), float(target_lev), float(guard_budget)


def _apply_regime_risk_controls(
    alpha_raw: float,
    def_raw: float,
    lev_raw: float,
    budget_raw: float,
    panel: Panel,
    t: int,
    dd: float,
    turb: float,
    vol_accel: float,
    fcfg: FusionConfig,
) -> tuple[float, float, float, float]:
    """Early crash detection, drawdown-aware throttle, & 3-regime adaptive risk budget."""
    vol20 = max(float(panel.mkt_vol[t]), 1e-4)
    vol60 = max(float(panel.mkt[t, 5]), 0.08)
    vol_ratio = vol20 / vol60

    # Priority 1 & 2: Unthrottled in Normal Expansion; Sharp Defensive Cut in Crash
    is_crash_regime = (turb > 2.30) or (vol_accel > 0.90 and vol_ratio > 1.45) or (dd > 0.16)
    is_volatile_regime = (turb > 1.65) or (vol_ratio > 1.30) or (dd > 0.12)

    if is_crash_regime:
        def_raw = max(def_raw, 0.45)
        alpha_raw = min(alpha_raw, 0.25)
        lev_raw = min(lev_raw, 0.45)
        budget_raw = min(budget_raw, 0.012)
    elif is_volatile_regime:
        def_raw = max(def_raw, 0.20)
        lev_raw = min(lev_raw, 1.15)
        budget_raw = min(budget_raw, 0.036)

    # Continuous Drawdown-Aware Constraint Throttle (only above 12% DD)
    if dd > 0.12:
        dd_scale = max(fcfg.lev_min, 1.0 - 3.5 * (dd - 0.12))
        lev_raw = min(lev_raw, dd_scale)
        budget_raw = min(budget_raw, max(fcfg.budget_min, 0.036 - 0.20 * (dd - 0.12)))

    return alpha_raw, def_raw, lev_raw, budget_raw


def _blend_sleeves(w_core: np.ndarray, w_alpha: np.ndarray, w_def: np.ndarray, alpha_mix: float, def_mix: float) -> np.ndarray:
    """Convex combination of (HRP Core, Residual Alpha, Defensive) normalized to sum=1."""
    tot = alpha_mix + def_mix
    if tot > 0.85:
        scale = 0.85 / tot
        alpha_mix *= scale
        def_mix *= scale
    core_mix = max(1.0 - alpha_mix - def_mix, 0.15)
    w = core_mix * w_core + alpha_mix * w_alpha + def_mix * w_def
    return w / max(float(w.sum()), 1e-12)


def apply_conformal_guard(w_target: np.ndarray, panel: Panel, t: int, budget: float) -> np.ndarray:
    """Hard execution-time conformal risk bound (never increases gross exposure)."""
    var = float(w_target @ panel.cov[t] @ w_target)
    bound = float(panel.conf_q[t]) * np.sqrt(max(var, 1e-12))
    scale = min(1.0, budget / bound) if bound > 0 else 1.0
    return w_target * scale


def v2_operating_params(cfg: FusionConfig) -> tuple[float, float]:
    """Return (guard_budget, lev_cap) for v2_mode operating_point."""
    if cfg.operating_point == "conservative":
        return 0.025, 1.5
    return 0.045, 2.0


def v2_decode_action(action: np.ndarray, cfg: FusionConfig) -> tuple[float, float]:
    """Decode v2 Box(-1,1,(2,)) action into (target_lev, def_mix)."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    _, lev_cap = v2_operating_params(cfg)
    lev = 0.5 * (float(a[0]) + 1.0) * lev_cap
    def_mix = 0.5 * (float(a[1]) + 1.0) * 0.6
    return float(lev), float(def_mix)


def v2_build_obs(
    panel: Panel, t: int, gross: float, dd: float, dd_vel: float,
    sp_a: float, sp_d: float, b200: float, tr120: float, turb: float, vol_acc: float,
    cur_lev: float, cur_def_mix: float,
) -> np.ndarray:
    """26-dim observation for v2_mode: 22-dim base + cur_lev/2, cur_def_mix, is_crash, is_volatile."""
    base22 = build_meta_obs(panel, t, gross, dd, dd_vel, sp_a, sp_d, b200, tr120, turb, vol_acc)
    vol_ratio = float(panel.mkt[t, 0] / max(panel.mkt[t, 1], 1e-6))
    is_crash = 1.0 if (turb > 2.00 or (vol_acc > 0.55 and vol_ratio > 1.25)) else 0.0
    is_volatile = 1.0 if (vol_ratio > 1.25 or turb > 1.60) else 0.0
    extra4 = np.array([cur_lev / 2.0, cur_def_mix, is_crash, is_volatile], dtype=np.float32)
    return np.concatenate([base22, extra4])


def v2_target_weights(w_ew: np.ndarray, w_def_t: np.ndarray, lev: float, def_mix: float) -> np.ndarray:
    """v2 portfolio target weights before conformal guard."""
    w_unit = (1.0 - def_mix) * w_ew + def_mix * w_def_t
    return w_unit * lev


class MarsMetaEnv(gym.Env):
    """Dimension-invariant Risk-Aware CVaR CMDP Meta-Environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        datasets: list[tuple[Panel, tuple[int, int], list[Panel]]],
        cost: CostConfig | None = None,
        fcfg: FusionConfig | None = None,
        twin_prob: float = 0.35,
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

        if self.fcfg.v2_mode:
            self.observation_space = spaces.Box(-5.0, 5.0, (26,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        else:
            self.observation_space = spaces.Box(-5.0, 5.0, (22,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.lam_dd = 0.0
        self.lam_mg = 0.0
        self._v2_lev = 1.0
        self._v2_def = 0.3

        self.mu_margin = 2.0
        self.mu_dd = 2.0
        self._sim: MarginTradingEnv | None = None
        self._panel: Panel | None = None
        self._core: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._def: np.ndarray | None = None
        self._sp_a: np.ndarray | None = None
        self._sp_d: np.ndarray | None = None
        self._b200: np.ndarray | None = None
        self._tr120: np.ndarray | None = None
        self._turb: np.ndarray | None = None
        self._vol_acc: np.ndarray | None = None
        self._ew_lr: np.ndarray | None = None
        self._ret_hist: deque[float] = deque(maxlen=20)
        self._alpha_state = 0.40
        self._def_state = 0.05
        self._lev_state = 1.20
        self._gross = 0.0
        self._dd = 0.0
        self._prev_dd = 0.0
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
        self.mu_margin, self.mu_dd = float(mu_margin), float(min(mu_dd, 3.5))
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
        (
            self._core, self._alpha, self._def, self._sp_a, self._sp_d,
            self._b200, self._tr120, self._turb, self._vol_acc, self._ew_lr,
        ) = use_cache
        self._sim = MarginTradingEnv(use_p, self.cost, self._base_cfg, use_rng, seed=int(self.rng.integers(0, 100000)))
        self._sim.set_mu(self.mu_margin, self.mu_dd)
        self._sim.reset(options={"full": True})
        self._ret_hist.clear()
        self._alpha_state = 0.40
        self._def_state = 0.05
        self._lev_state = 1.20
        self._gross = 0.0
        self._dd = 0.0
        self._prev_dd = 0.0
        t = self._sim.t
        if self.fcfg.v2_mode:
            self._v2_lev = 1.0
            self._v2_def = 0.3
            obs = v2_build_obs(
                use_p, t, self._gross, self._dd, 0.0,
                float(self._sp_a[t]), float(self._sp_d[t]), float(self._b200[t]),
                float(self._tr120[t]), float(self._turb[t]), float(self._vol_acc[t]),
                self._v2_lev, self._v2_def,
            )
            return obs, {}
        obs = build_meta_obs(
            use_p, t, self._gross, self._dd, 0.0,
            float(self._sp_a[t]), float(self._sp_d[t]), float(self._b200[t]),
            float(self._tr120[t]), float(self._turb[t]), float(self._vol_acc[t]),
        )
        return obs, {}

    def step(self, action):
        if self.fcfg.v2_mode:
            return self._step_v2(action)
        t = self._sim.t
        alpha_raw, def_raw, lev_raw, guard_budget = decode_meta_action(action, self.fcfg)
        alpha_raw, def_raw, lev_raw, guard_budget = _apply_regime_risk_controls(
            alpha_raw, def_raw, lev_raw, guard_budget,
            self._panel, t, self._dd, float(self._turb[t]), float(self._vol_acc[t]), self.fcfg,
        )
        self._alpha_state = (1.0 - self.fcfg.mix_ema) * self._alpha_state + self.fcfg.mix_ema * alpha_raw
        self._def_state = (1.0 - self.fcfg.mix_ema) * self._def_state + self.fcfg.mix_ema * def_raw
        eta_lev = self.fcfg.lev_ema_down if lev_raw < self._lev_state else self.fcfg.lev_ema_up
        self._lev_state = (1.0 - eta_lev) * self._lev_state + eta_lev * lev_raw

        w_unit = _blend_sleeves(self._core[t], self._alpha[t], self._def[t], self._alpha_state, self._def_state)
        w_target = w_unit * self._lev_state
        w_final = apply_conformal_guard(w_target, self._panel, t, guard_budget)

        _, raw_reward, terminated, truncated, info = self._sim.step_weights(w_final)
        self._gross = float(info.get("gross", 0.0))
        self._prev_dd = self._dd
        self._dd = float(info.get("dd", 0.0))
        dd_vel = self._dd - self._prev_dd

        # CVaR-aware tail-risk penalty (rolling worst-10% of last 20 daily log-returns)
        port_lr = float(info.get("port_ret", 0.0))
        self._ret_hist.append(port_lr)
        cvar_excess = 0.0
        if len(self._ret_hist) >= 10:
            worst = np.sort(np.asarray(self._ret_hist))[:2]
            cvar_10 = max(0.0, -float(np.mean(worst)))
            cvar_excess = max(0.0, cvar_10 - 0.028)

        cv_reward = raw_reward - 5.0 * float(self._ew_lr[t]) - self.fcfg.cvar_pen * cvar_excess

        t_next = min(self._sim.t, self._panel.T - 1)
        if self.fcfg.v2_mode:
            self._v2_lev = 1.0
            self._v2_def = 0.3
            obs = v2_build_obs(
                use_p, t, self._gross, self._dd, 0.0,
                float(self._sp_a[t]), float(self._sp_d[t]), float(self._b200[t]),
                float(self._tr120[t]), float(self._turb[t]), float(self._vol_acc[t]),
                self._v2_lev, self._v2_def,
            )
            return obs, {}
        obs = build_meta_obs(
            self._panel, t_next, self._gross, self._dd, dd_vel,
            float(self._sp_a[t_next]), float(self._sp_d[t_next]), float(self._b200[t_next]),
            float(self._tr120[t_next]), float(self._turb[t_next]), float(self._vol_acc[t_next]),
        )
        return obs, float(cv_reward), terminated, truncated, info

    def _step_v2(self, action):
        t = self._sim.t
        lev_new, def_new = v2_decode_action(action, self.fcfg)
        lev = lev_new if abs(lev_new - self._v2_lev) > self.fcfg.lev_deadband else self._v2_lev
        def_mix = def_new if abs(def_new - self._v2_def) > self.fcfg.def_deadband else self._v2_def
        dlev = abs(lev - self._v2_lev)
        ddef = abs(def_mix - self._v2_def)
        self._v2_lev, self._v2_def = lev, def_mix
        guard_budget, _ = v2_operating_params(self.fcfg)
        w_ew = np.full(self._panel.N, 1.0 / self._panel.N, dtype=np.float64)
        w_target = v2_target_weights(w_ew, self._def[t], lev, def_mix)

        eq_start = float(self._sim.eq)
        eq_ratio_min = 1.0
        terminated = False
        truncated = False
        info = {}
        for day_i in range(self.fcfg.decision_every):
            t_cur = self._sim.t
            w_cur_target = w_target if day_i == 0 else self._sim.current_weights()
            w_exec = apply_conformal_guard(w_cur_target, self._panel, t_cur, guard_budget)
            _, _, term, trunc, info = self._sim.step_weights(w_exec)
            eq_ratio_min = min(eq_ratio_min, float(info.get("margin_level", 1.0)))
            terminated = bool(term)
            truncated = bool(trunc)
            if terminated or truncated:
                break

        eq_end = float(self._sim.eq)
        R_k = float(np.log(max(eq_end, 1e-9) / max(eq_start, 1e-9)))
        u_k = 100.0 * R_k - 0.5 * self.fcfg.kappa_mv * ((100.0 * R_k) ** 2)
        self._gross = float(info.get("gross", 0.0))
        self._prev_dd = self._dd
        self._dd = float(info.get("dd", 0.0))
        dd_vel = self._dd - self._prev_dd
        c_dd = float(np.clip((self._dd - 0.15) / 0.10, 0.0, 1.0))
        c_mg = float(np.clip((0.45 - eq_ratio_min) / 0.15, 0.0, 1.0))
        r_k = float(u_k - self.lam_dd * c_dd - self.lam_mg * c_mg - self.fcfg.act_pen * (dlev + ddef))

        info = dict(info)
        info["u_k"] = u_k
        info["c_dd"] = c_dd
        info["c_mg"] = c_mg
        info["R_k"] = R_k

        t_next = min(self._sim.t, self._panel.T - 1)
        obs = v2_build_obs(
            self._panel, t_next, self._gross, self._dd, dd_vel,
            float(self._sp_a[t_next]), float(self._sp_d[t_next]), float(self._b200[t_next]),
            float(self._tr120[t_next]), float(self._turb[t_next]), float(self._vol_acc[t_next]),
            self._v2_lev, self._v2_def,
        )
        return obs, r_k, terminated, truncated, info


def make_fusion_policy(models, panel: Panel, fcfg: FusionConfig | None = None, debug_log: list | None = None):
    """Create a fast deterministic policy callable (single model or list of ensemble models)."""
    cfg = fcfg or FusionConfig()
    model_list = models if isinstance(models, (list, tuple)) else [models]
    w_core, w_alpha, w_def, sp_a, sp_d, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(
        panel, cfg.hold_days, cfg.top_frac
    )
    alpha_state = [0.40]
    def_state = [0.05]
    lev_state = [1.20]
    prev_dd = [0.0]

    def policy(_obs, env: MarginTradingEnv):
        t = env.t
        w_cur = env.current_weights()
        gross = float(np.abs(w_cur).sum())
        dd = max(0.0, 1.0 - env.eq / max(env.peak, 1e-9))
        dd_vel = dd - prev_dd[0]
        prev_dd[0] = dd
        if cfg.v2_mode:
            meta_obs = v2_build_obs(
                panel, t, gross, dd, dd_vel,
                float(sp_a[t]), float(sp_d[t]), float(b200[t]),
                float(tr120[t]), float(turb[t]), float(vol_acc[t]),
                lev_state[0], def_state[0],
            )
            acts = [m.predict(meta_obs, deterministic=True)[0] for m in model_list]
            decoded = [v2_decode_action(a, cfg) for a in acts]
            lev_new = float(np.median([d[0] for d in decoded]))
            def_new = float(np.median([d[1] for d in decoded]))
            lev = lev_new if abs(lev_new - lev_state[0]) > cfg.lev_deadband else lev_state[0]
            def_mix = def_new if abs(def_new - def_state[0]) > cfg.def_deadband else def_state[0]
            lev_state[0], def_state[0] = lev, def_mix
            guard_budget, _ = v2_operating_params(cfg)
            w_ew = np.full(panel.N, 1.0 / panel.N, dtype=np.float64)
            w_target = v2_target_weights(w_ew, w_def[t], lev, def_mix)
            w_final = apply_conformal_guard(w_target, panel, t, guard_budget)
            return "w", w_final
        meta_obs = build_meta_obs(
            panel, t, gross, dd, dd_vel,
            float(sp_a[t]), float(sp_d[t]), float(b200[t]),
            float(tr120[t]), float(turb[t]), float(vol_acc[t]),
        )
        acts = [m.predict(meta_obs, deterministic=True)[0] for m in model_list]
        act = np.mean(acts, axis=0)
        alpha_raw, def_raw, lev_raw, guard_budget = decode_meta_action(act, cfg)
        lev_raw_decoded = float(lev_raw)
        alpha_raw, def_raw, lev_raw, guard_budget = _apply_regime_risk_controls(
            alpha_raw, def_raw, lev_raw, guard_budget,
            panel, t, dd, float(turb[t]), float(vol_acc[t]), cfg,
        )
        lev_raw_controlled = float(lev_raw)
        alpha_state[0] = (1.0 - cfg.mix_ema) * alpha_state[0] + cfg.mix_ema * alpha_raw
        def_state[0] = (1.0 - cfg.mix_ema) * def_state[0] + cfg.mix_ema * def_raw
        eta_lev = cfg.lev_ema_down if lev_raw < lev_state[0] else cfg.lev_ema_up
        lev_state[0] = (1.0 - eta_lev) * lev_state[0] + eta_lev * lev_raw

        w_unit = _blend_sleeves(w_core[t], w_alpha[t], w_def[t], alpha_state[0], def_state[0])
        w_target = w_unit * lev_state[0]
        w_final = apply_conformal_guard(w_target, panel, t, guard_budget)
        if debug_log is not None:
            sig = float(np.sqrt(max(float(w_target @ panel.cov[t] @ w_target), 1e-12)))
            bound = float(panel.conf_q[t]) * sig
            guard_scale = float(min(1.0, guard_budget / max(bound, 1e-12)))
            vol_ratio = float(panel.mkt[t, 0] / max(panel.mkt[t, 1], 1e-6))
            is_crash = bool(float(turb[t]) > 2.00 or (float(vol_acc[t]) > 0.55 and vol_ratio > 1.25))
            is_volatile = bool(vol_ratio > 1.25 or float(turb[t]) > 1.60)
            dd_throttle_active = bool(dd > 0.14)
            row = {
                "t": int(t),
                "date": str(panel.dates[t])[:10],
                "ens_act": [float(x) for x in act],
                "seed_acts": [[float(x) for x in a] for a in acts],
                "lev_raw_decoded": lev_raw_decoded,
                "lev_raw_controlled": lev_raw_controlled,
                "lev_state": float(lev_state[0]),
                "alpha_state": float(alpha_state[0]),
                "def_state": float(def_state[0]),
                "guard_budget": float(guard_budget),
                "guard_scale": guard_scale,
                "final_gross": float(np.abs(w_final).sum()),
                "is_crash": is_crash,
                "is_volatile": is_volatile,
                "dd_throttle_active": dd_throttle_active,
                "portfolio_dd": float(dd),
                "w_unit": w_unit.copy(),
                "w_final": w_final.copy(),
            }
            debug_log.append(row)
        return "w", w_final

    return policy
