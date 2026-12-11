#!/usr/bin/env python3
"""Task 3 Part 5: Learnability Sanity Test on S+ (+12%/yr) and S- (-12%/yr) synthetic GBM panels."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from src.config import CostConfig
from src.data import build_panel
from src.fusion_model import FusionConfig, MarsMetaEnv, v2_decode_action


def make_gbm_panel(drift_ann: float, T: int = 1500, N: int = 28, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-01", periods=T).to_numpy()
    tickers = [f"A{i:02d}" for i in range(N)]
    vol_d = 0.18 / np.sqrt(252.0)
    mu_d = drift_ann / 252.0
    corr = np.full((N, N), 0.5)
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    z = rng.normal(size=(T, N)) @ L.T
    rets = (mu_d - 0.5 * vol_d * vol_d) + vol_d * z
    close = 100.0 * np.exp(np.cumsum(rets, axis=0))
    open_ = close * 0.999
    high_ = close * 1.005
    low_ = close * 0.995
    vol_ = np.full((T, N), 1_000_000.0)
    return build_panel(dates, tickers, open_, high_, low_, close, vol_)


class SanityCallback(BaseCallback):
    def __init__(self, fcfg: FusionConfig, log_every: int = 10000):
        super().__init__()
        self.fcfg = fcfg
        self.log_every = log_every
        self.rews = []
        self.levs = []
        self.next_log = log_every

    def _on_step(self) -> bool:
        for r in self.locals.get("rewards", []):
            self.rews.append(float(r))
        for a in self.locals.get("actions", []):
            lev, _ = v2_decode_action(a, self.fcfg)
            self.levs.append(lev)
        if self.num_timesteps >= self.next_log:
            mr = float(np.mean(self.rews[-2000:])) if self.rews else 0.0
            ml = float(np.mean(self.levs[-2000:])) if self.levs else 0.0
            print(f"    step={self.num_timesteps:6d} | mean_rew={mr:7.3f} | mean_lev={ml:.3f}", flush=True)
            self.next_log += self.log_every
        return True


def run_one(name: str, drift: float):
    print(f"\n--- Training v2 PPO 100k steps on {name} (drift={drift*100:+.0f}%/yr) ---", flush=True)
    p_tr = make_gbm_panel(drift, T=1500, N=28, seed=10 if drift > 0 else 20)
    p_te = make_gbm_panel(drift, T=600, N=28, seed=110 if drift > 0 else 120)
    fcfg = FusionConfig(v2_mode=True, decision_every=5, core_mode="ew", use_alpha=False, hard_overrides=False, reward_mode="mv_utility", kappa_mv=0.03)

    def make_env():
        return MarsMetaEnv([(p_tr, (60, 1450), [])], cost=CostConfig(), fcfg=fcfg, twin_prob=0.0, seed=0)

    venv = VecNormalize(DummyVecEnv([make_env for _ in range(4)]), norm_obs=False, norm_reward=True, gamma=0.95)
    model = PPO(
        "MlpPolicy", venv, learning_rate=3e-4, n_steps=512, batch_size=128, n_epochs=10,
        gamma=0.95, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[64, 64]), seed=0, verbose=0, device="cpu",
    )
    cb = SanityCallback(fcfg, log_every=10000)
    model.learn(total_timesteps=100_000, callback=cb)

    # Held-out evaluation
    env_te = MarsMetaEnv([(p_te, (60, 580), [])], cost=CostConfig(), fcfg=fcfg, twin_prob=0.0, seed=1)
    obs, _ = env_te.reset(options={"full": True}) if hasattr(env_te, "reset") else (None, None)
    done = False
    levs = []
    while not done:
        act, _ = model.predict(obs, deterministic=True)
        lev, _ = v2_decode_action(act, fcfg)
        levs.append(lev)
        obs, _, term, trunc, _ = env_te.step(act)
        done = term or trunc
    mean_lev = float(np.mean(levs))
    print(f"  Held-out {name} mean decoded leverage = {mean_lev:.3f}")
    return mean_lev


def main():
    lev_pos = run_one("S+", +0.12)
    lev_neg = run_one("S-", -0.12)
    passed = (lev_pos > 1.6) and (lev_neg < 0.4)
    print(f"\nPART 5 SANITY RESULT: S+ lev={lev_pos:.3f} (>1.6), S- lev={lev_neg:.3f} (<0.4) => {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
