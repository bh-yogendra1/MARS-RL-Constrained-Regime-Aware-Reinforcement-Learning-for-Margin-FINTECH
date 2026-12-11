#!/usr/bin/env python3
"""Task 3 Parts 6 & 7: Real training of v2_mode PPO and Val-only evaluation."""
from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.eval.metrics import compute_metrics
from src.fusion_model import (
    FusionConfig,
    MarsMetaEnv,
    compute_core_sat_units,
    make_fusion_policy,
    v2_decode_action,
)
from src.margin_env import MarginTradingEnv
from src.twin import DigitalTwin


def _paper_cost() -> CostConfig:
    return CostConfig(trade_cost=0.001, slippage=0.0, loan_rate_annual=0.0, borrow_fee_annual=0.0)


class DualAscentCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.c_dd_buf = []
        self.c_mg_buf = []
        self.lam_dd = 0.0
        self.lam_mg = 0.0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "c_dd" in info:
                self.c_dd_buf.append(float(info["c_dd"]))
                self.c_mg_buf.append(float(info["c_mg"]))
        return True

    def _on_rollout_end(self) -> None:
        if self.c_dd_buf:
            m_dd = float(np.mean(self.c_dd_buf))
            m_mg = float(np.mean(self.c_mg_buf))
            self.lam_dd = float(np.clip(self.lam_dd + 0.05 * (m_dd - 0.05), 0.0, 5.0))
            self.lam_mg = float(np.clip(self.lam_mg + 0.05 * (m_mg - 0.01), 0.0, 5.0))
            for env in self.training_env.venv.envs:
                env.lam_dd = self.lam_dd
                env.lam_mg = self.lam_mg
            self.c_dd_buf.clear()
            self.c_mg_buf.clear()


def run_policy_full(env: MarginTradingEnv, pol, decision_freq: int = 5) -> pd.DataFrame:
    obs, _ = env.reset(options={"full": True})
    done = False
    step_idx = 0
    last_act = None
    rows = []
    while not done:
        if step_idx % decision_freq == 0 or last_act is None:
            last_act = pol(obs, env)
        obs, _, term, trunc, info = env.step_weights(last_act[1])
        rows.append(dict(info))
        done = term or trunc
        step_idx += 1
    return pd.DataFrame(rows)


def fmt_m(df: pd.DataFrame) -> dict[str, float]:
    m = compute_metrics(df)
    return {
        "AccRet%": round(m["acc_return"] * 100, 2),
        "AnnRet%": round(m["ann_return"] * 100, 2),
        "Vol%": round(m["ann_vol"] * 100, 2),
        "MDD%": round(m["max_drawdown"] * 100, 2),
        "Sharpe": round(m["sharpe"], 3),
        "Calmar": round(m["calmar"], 3),
        "Turn": round(float(df["turnover"].mean()), 5) if "turnover" in df.columns else 0.0,
        "MC": int(df["margin_call"].sum()) if "margin_call" in df.columns else 0,
    }


def main():
    p1 = load_panel(str(ROOT / "data/full_data.csv"))
    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    lo1, hi1 = p1.split_range("train")
    lo2, hi2 = p2.split_range("train")
    twins1 = [DigitalTwin(p1, (lo1, hi1), p1.close * 1.005, p1.close * 0.995).generate(T=900, seed=100 + i, stress=(i == 0)) for i in range(4)]
    twins2 = [DigitalTwin(p2, (lo2, hi2), p2.close * 1.005, p2.close * 0.995).generate(T=900, seed=200 + i, stress=(i == 0)) for i in range(4)]
    datasets = [(p1, (lo1, hi1), twins1), (p2, (lo2, hi2), twins2)]

    os.makedirs(ROOT / "models/v2_task3", exist_ok=True)
    gh = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    reg_rows = []
    val_rows = []

    for op in ["aggressive", "conservative"]:
        for kappa in [0.01, 0.03, 0.1]:
            fcfg = FusionConfig(
                v2_mode=True, decision_every=5, core_mode="ew", use_alpha=False,
                hard_overrides=False, operating_point=op, reward_mode="mv_utility",
                kappa_mv=kappa, sub_episode_len=756,
            )
            models = []
            for seed in [0, 1, 2]:
                ckpt = ROOT / f"models/v2_task3/{op}_k{kappa}_s{seed}.zip"
                if ckpt.exists():
                    models.append(PPO.load(str(ckpt), device="cpu"))
                    continue
                def make_env(s=seed):
                    return MarsMetaEnv(datasets, cost=CostConfig(), fcfg=fcfg, twin_prob=0.35, seed=s)
                venv = VecNormalize(DummyVecEnv([make_env for _ in range(4)]), norm_obs=False, norm_reward=True, gamma=0.95)
                model = PPO(
                    "MlpPolicy", venv, learning_rate=3e-4, n_steps=512, batch_size=128, n_epochs=10,
                    gamma=0.95, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[64, 64]), seed=seed, verbose=0, device="cpu",
                )
                cb = DualAscentCallback()
                model.learn(total_timesteps=500_000, callback=cb)
                model.save(str(ckpt))
                models.append(model)
                print(f"Trained {op} kappa={kappa} seed={seed} | final lam_dd={cb.lam_dd:.3f} lam_mg={cb.lam_mg:.3f}", flush=True)

            # Evaluate on D1-Val and D2-Val ONLY (paper and realistic)
            for dname, pan in [("D1-Val", p1), ("D2-Val", p2)]:
                lo_v, hi_v = pan.split_range("val")
                for cmode, ccfg in [("realistic", CostConfig()), ("paper", _paper_cost())]:
                    env_e = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo_v, hi_v))
                    df_e = run_policy_full(env_e, make_fusion_policy(models, pan, fcfg), decision_freq=5)
                    val_rows.append({"Op": op, "Kappa": kappa, "Split": dname, "Cost": cmode, "Policy": "v2-RL_Ens", **fmt_m(df_e)})
                    if cmode == "realistic":
                        for s in [0, 1, 2]:
                            env_s = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo_v, hi_v))
                            df_s = run_policy_full(env_s, make_fusion_policy(models[s], pan, fcfg), decision_freq=5)
                            val_rows.append({"Op": op, "Kappa": kappa, "Split": dname, "Cost": cmode, "Policy": f"v2-RL_s{s}", **fmt_m(df_s)})

            reg_rows.append({
                "run_id": f"v2_{op}_k{kappa}",
                "date": "2026-12-10",
                "git_hash": gh,
                "config_dict": f"v2_mode=True,op={op},kappa={kappa},decision_every=5",
                "seeds": "0,1,2",
                "val_metrics": "see_task3_val_table",
                "test_metrics": "LOCKED",
            })

    # Baselines on D1-Val and D2-Val
    for dname, pan in [("D1-Val", p1), ("D2-Val", p2)]:
        lo_v, hi_v = pan.split_range("val")
        eq_w = np.full(pan.N, 1.0 / pan.N)
        for cmode, ccfg in [("realistic", CostConfig()), ("paper", _paper_cost())]:
            for bname, g in [("CONST-lev1", 1.0), ("EW-1x", 1.0), ("EW-2x", 2.0)]:
                env_b = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo_v, hi_v))
                df_b = run_policy_full(env_b, lambda _o, _e, w=eq_w*g: ("w", w), decision_freq=5)
                val_rows.append({"Op": "-", "Kappa": "-", "Split": dname, "Cost": cmode, "Policy": bname, **fmt_m(df_b)})

    pd.DataFrame(reg_rows).to_csv(ROOT / "experiments/registry.csv", mode="a", header=False, index=False)
    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(ROOT / "results/task3_val_report.csv", index=False)
    print("\n" + "=" * 80)
    print("TASK 3 PART 7: VAL REPORT (D1-Val & D2-Val)")
    print("=" * 80)
    print(df_val.to_string(index=False))


if __name__ == "__main__":
    main()
