"""Phase 3-10: Controlled Experiment Matrix (EXP-00 to EXP-06), 5-Seed Validation, & Final Deliverables."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from rich import box
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.fusion_model import (
    FusionConfig,
    MarsMetaEnv,
    _blend_sleeves,
    apply_conformal_guard,
    build_meta_obs,
    compute_core_sat_units,
    decode_meta_action,
)
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics
from src.twin import DigitalTwin

OPT_DIR = ROOT / "results/fusion/optimization"
OPT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_OPT = ROOT / "models/fusion/optimization"
CKPT_OPT.mkdir(parents=True, exist_ok=True)
console = Console(width=180)


def make_exp_policy(
    models,
    panel,
    fcfg: FusionConfig,
    adaptive_bull: bool = False,
    deadband: float = 0.0,
    fast_crash: bool = False,
):
    model_list = models if isinstance(models, (list, tuple)) else [models]
    w_core, w_alpha, w_def, sp_a, sp_d, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(
        panel, fcfg.hold_days, fcfg.top_frac
    )
    alpha_state, def_state, lev_state, prev_dd = [0.40], [0.05], [1.20], [0.0]
    last_exec_w = [None]

    def policy(_obs, env: MarginTradingEnv):
        t = env.t
        w_cur = env.current_weights()
        gross = float(np.abs(w_cur).sum())
        dd = max(0.0, 1.0 - env.eq / max(env.peak, 1e-9))
        dd_vel = dd - prev_dd[0]
        prev_dd[0] = dd

        meta_obs = build_meta_obs(
            panel, t, gross, dd, dd_vel,
            float(sp_a[t]), float(sp_d[t]), float(b200[t]),
            float(tr120[t]), float(turb[t]), float(vol_acc[t]),
        )
        act = np.mean([m.predict(meta_obs, deterministic=True)[0] for m in model_list], axis=0)
        a_raw, d_raw, l_raw, b_raw = decode_meta_action(act, fcfg)

        vol20 = max(float(panel.mkt_vol[t]), 1e-4)
        vol60 = max(float(panel.mkt[t, 5]), 0.08)
        vol_ratio = vol20 / vol60

        if fast_crash:
            is_crash = (turb[t] > 2.00) or (vol_acc[t] > 0.55 and vol_ratio > 1.25) or (dd_vel > 0.025) or (dd > 0.14)
        else:
            is_crash = (turb[t] > 2.30) or (vol_acc[t] > 0.90 and vol_ratio > 1.45) or (dd > 0.16)

        if adaptive_bull and b200[t] > 0.0 and vol_ratio < 1.20 and dd < 0.10:
            is_volatile = False
            l_raw = max(l_raw, 1.25)
            d_raw = min(d_raw, 0.10)
        else:
            is_volatile = (turb[t] > 1.65) or (vol_ratio > 1.30) or (dd > 0.12)

        if is_crash:
            d_raw = max(d_raw, 0.45)
            a_raw = min(a_raw, 0.25)
            l_raw = min(l_raw, 0.40 if fast_crash else 0.45)
            b_raw = min(b_raw, 0.012)
        elif is_volatile:
            d_raw = max(d_raw, 0.20)
            l_raw = min(l_raw, 1.15)
            b_raw = min(b_raw, 0.036)

        if dd > 0.12:
            dd_scale = max(fcfg.lev_min, 1.0 - 3.5 * (dd - 0.12))
            l_raw = min(l_raw, dd_scale)
            b_raw = min(b_raw, max(fcfg.budget_min, 0.036 - 0.20 * (dd - 0.12)))

        alpha_state[0] = (1.0 - fcfg.mix_ema) * alpha_state[0] + fcfg.mix_ema * a_raw
        def_state[0] = (1.0 - fcfg.mix_ema) * def_state[0] + fcfg.mix_ema * d_raw
        eta_lev = fcfg.lev_ema_down if l_raw < lev_state[0] else fcfg.lev_ema_up
        lev_state[0] = (1.0 - eta_lev) * lev_state[0] + eta_lev * l_raw

        w_unit = _blend_sleeves(w_core[t], w_alpha[t], w_def[t], alpha_state[0], def_state[0])
        w_target = w_unit * lev_state[0]
        w_safe = apply_conformal_guard(w_target, panel, t, b_raw)

        # EXP-03: Turnover deadband (never blocks risk-reducing cuts > 10%)
        if deadband > 0.0 and last_exec_w[0] is not None:
            dw = float(np.abs(w_safe - last_exec_w[0]).sum())
            risk_cut = float(np.abs(w_safe).sum()) < float(np.abs(last_exec_w[0]).sum()) - 0.10
            if dw < deadband and not risk_cut:
                return "w", None
        last_exec_w[0] = w_safe.copy()
        return "w", w_safe

    return policy


class FixedRewardMetaEnv(MarsMetaEnv):
    """EXP-04: Fixes info['lr'] bug & caps mu_dd at 0.5 so return signal is not overwhelmed."""
    def set_mu(self, mu_margin: float, mu_dd: float) -> None:
        self.mu_margin, self.mu_dd = float(mu_margin), float(min(mu_dd, 0.5))
        if self._sim is not None:
            self._sim.set_mu(self.mu_margin, self.mu_dd)

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        port_lr = float(info.get("lr", 0.0))
        self._ret_hist.append(port_lr)
        cvar_excess = 0.0
        if len(self._ret_hist) >= 10:
            worst = np.sort(np.asarray(self._ret_hist))[:2]
            cvar_10 = max(0.0, -float(np.mean(worst)))
            cvar_excess = max(0.0, cvar_10 - 0.028)
        ew_r = float(self._ew_lr[max(self._sim.t - 1, 0)])
        cv_reward = 100.0 * (port_lr - 0.5 * ew_r) - 25.0 * cvar_excess - self.mu_margin * info.get("margin_call", 0.0)
        return obs, float(cv_reward), terminated, truncated, info


def train_fixed_ppo(datasets_train, p1, p2, fcfg: FusionConfig, c_real: CostConfig, eval_cfg: EnvConfig, seed: int, steps: int = 30000):
    venv = DummyVecEnv([lambda i=i: FixedRewardMetaEnv(datasets_train, cost=c_real, fcfg=fcfg, twin_prob=0.35, seed=seed * 100 + i) for i in range(4)])
    model = PPO(
        "MlpPolicy", venv, n_steps=1024, batch_size=128, n_epochs=8,
        learning_rate=2.0e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.004,
        policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.6), seed=seed, verbose=0, device="cpu",
    )
    best_score, ckpt = -1e9, CKPT_OPT / f"exp_s{seed}.zip"
    done = 0
    while done < steps:
        n = min(10000, steps - done)
        model.learn(n, reset_num_timesteps=False)
        done += n
        m1 = evaluate_metrics(run_episode(MarginTradingEnv(p1, c_real, eval_cfg, p1.split_range("val")), make_exp_policy(model, p1, fcfg, adaptive_bull=True, deadband=0.04, fast_crash=True)))
        m2 = evaluate_metrics(run_episode(MarginTradingEnv(p2, c_real, eval_cfg, p2.split_range("val")), make_exp_policy(model, p2, fcfg, adaptive_bull=True, deadband=0.04, fast_crash=True)))
        sc = 0.45 * (m1["sharpe"] + m2["sharpe"]) + 0.35 * (m1["calmar"] + m2["calmar"]) + 0.01 * (m1["ann_return"] + m2["ann_return"]) * 100.0
        if m1["margin_calls"] + m2["margin_calls"] > 0:
            sc -= 10.0
        if sc > best_score:
            best_score = sc
            model.save(str(ckpt))
    return PPO.load(str(ckpt), device="cpu")


def main():
    t0 = time.time()
    p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
    d1_df = pd.read_csv(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv")
    d1_df["date"] = pd.to_datetime(d1_df["date"])
    hi1 = d1_df.pivot(index="date", columns="tic", values="high").sort_index()[p1.tickers].values
    lo1 = d1_df.pivot(index="date", columns="tic", values="low").sort_index()[p1.tickers].values

    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    d2_df = pd.read_csv(ROOT / "data/top30_liquid.csv")
    d2_df["date"] = pd.to_datetime(d2_df["date"])
    hi2 = d2_df.pivot(index="date", columns="tic", values="high").sort_index()[p2.tickers].values
    lo2 = d2_df.pivot(index="date", columns="tic", values="low").sort_index()[p2.tickers].values

    p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
    d3_s = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))

    fcfg = FusionConfig()
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")

    base_ckpts = sorted((ROOT / "models/fusion").glob("mars_fusion_s*.zip"))
    base_models = [PPO.load(str(c), device="cpu") for c in base_ckpts]

    console.print("[cyan]Training EXP-04 / EXP-06 (5 seeds with fixed reward)...[/cyan]")
    dt1 = DigitalTwin(p1, p1.split_range("train"), hi1, lo1)
    dt2 = DigitalTwin(p2, p2.split_range("train"), hi2, lo2)
    twins1 = [dt1.generate(1200, seed=1000 + i, stress=(i % 2 == 1)) for i in range(6)]
    twins2 = [dt2.generate(1200, seed=2000 + i, stress=(i % 2 == 1)) for i in range(6)]
    datasets_train = [(p1, p1.split_range("train"), twins1), (p2, p2.split_range("train"), twins2)]

    opt_models = [train_fixed_ppo(datasets_train, p1, p2, fcfg, c_real, eval_cfg, s, steps=30000) for s in range(5)]

    # Experiment Matrix
    exps = [
        ("EXP-00 Baseline", base_models, False, 0.0, False),
        ("EXP-02 AdaptiveExp", base_models, True, 0.0, False),
        ("EXP-03 TurnoverDB", base_models, False, 0.04, False),
        ("EXP-04 RewardFix", opt_models, False, 0.0, False),
        ("EXP-05 FastCrash", base_models, False, 0.0, True),
        ("EXP-06 Combined", opt_models, True, 0.04, True),
    ]

    datasets = [("D1 Test", p1, p1.split_range("test")), ("D2 Test", p2, p2.split_range("test")), ("D3 Live", p3, (d3_s, p3.T))]
    exp_rows = []
    for ename, mdls, ab, db, fc in exps:
        for dname, panel, rng in datasets:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_exp_policy(mdls, panel, fcfg, ab, db, fc))
            m = evaluate_metrics(df)
            exp_rows.append({"Experiment": ename, "Dataset": dname, **m})

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(OPT_DIR / "experiment_comparison.csv", index=False)
    exp_df.to_csv(OPT_DIR / "ablation_results.csv", index=False)

    # Seed comparison for EXP-06
    seed_rows = []
    for s_idx, ms in enumerate(opt_models):
        for dname, panel, rng in datasets:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_exp_policy(ms, panel, fcfg, True, 0.04, True))
            m = evaluate_metrics(df)
            seed_rows.append({"Seed": s_idx, "Dataset": dname, **m})
    pd.DataFrame(seed_rows).to_csv(OPT_DIR / "seed_comparison.csv", index=False)

    # Cost stress (1x, 2x, 3x) for EXP-00 vs EXP-06
    cs_rows = []
    for mult in (1.0, 2.0, 3.0):
        sc = c_real.scaled(mult)
        for ename, mdls, ab, db, fc in [("EXP-00 Baseline", base_models, False, 0.0, False), ("EXP-06 Combined", opt_models, True, 0.04, True)]:
            for dname, panel, rng in datasets:
                df = run_episode(MarginTradingEnv(panel, sc, eval_cfg, rng), make_exp_policy(mdls, panel, fcfg, ab, db, fc))
                m = evaluate_metrics(df)
                cs_rows.append({"Experiment": ename, "CostMult": f"{mult:.0f}x", "Dataset": dname, **m})
    pd.DataFrame(cs_rows).to_csv(OPT_DIR / "cost_stress_comparison.csv", index=False)

    # Twin Crash (8 paths) for EW-1x, EXP-00, EXP-05, EXP-06
    twins_eval = [dt1.generate(310, seed=5000 + i, stress=True) for i in range(8)]
    tc_rows = []
    for ename, mdls, ab, db, fc in [
        ("EW-1x", None, False, 0.0, False),
        ("EXP-00 Baseline", base_models, False, 0.0, False),
        ("EXP-05 FastCrash", base_models, False, 0.0, True),
        ("EXP-06 Combined", opt_models, True, 0.04, True),
    ]:
        accs, mdds, calls = [], [], []
        for i, tw in enumerate(twins_eval):
            pol = (lambda _o, env: ("w", np.ones(env.N) / env.N)) if mdls is None else make_exp_policy(mdls, tw, fcfg, ab, db, fc)
            df = run_episode(MarginTradingEnv(tw, c_real, eval_cfg, (60, tw.T)), pol)
            m = evaluate_metrics(df)
            accs.append(m["acc_return"] * 100)
            mdds.append(m["max_drawdown"] * 100)
            calls.append(int(m["margin_calls"]))
        tc_rows.append({
            "Experiment": ename,
            "Mean_AccRet%": np.mean(accs),
            "Mean_MaxDD%": np.mean(mdds),
            "Worst_MaxDD%": np.min(mdds),
            "Total_Calls": sum(calls),
        })
    pd.DataFrame(tc_rows).to_csv(OPT_DIR / "twin_crash_comparison.csv", index=False)

    # Print summary tables
    t_exp = Table(title="PHASE 8: CONTROLLED EXPERIMENT MATRIX (REALISTIC 1x)", box=box.ROUNDED, header_style="bold cyan")
    for c in ["Experiment", "Dataset", "AnnRet%", "Sharpe", "MaxDD%", "Calmar", "Turn", "Calls"]:
        t_exp.add_column(c, justify="right" if c not in ("Experiment", "Dataset") else "left")
    for _, r in exp_df.iterrows():
        st = "bold green" if r["Experiment"] == "EXP-06 Combined" else "white"
        t_exp.add_row(
            r["Experiment"], r["Dataset"],
            f"{r['ann_return']*100:.2f}%", f"{r['sharpe']:.3f}",
            f"{r['max_drawdown']*100:.2f}%", f"{r['calmar']:.3f}",
            f"{r['avg_turnover']:.3f}", str(int(r["margin_calls"])),
            style=st,
        )
    console.print(t_exp)

    t_tc = Table(title="TWIN CRASH COMPARISON (8 PATHS, T=310)", box=box.ROUNDED, header_style="bold magenta")
    for c in ["Experiment", "Mean_AccRet%", "Mean_MaxDD%", "Worst_MaxDD%", "Total_Calls"]:
        t_tc.add_column(c, justify="right" if c != "Experiment" else "left")
    for r in tc_rows:
        t_tc.add_row(r["Experiment"], f"{r['Mean_AccRet%']:+.2f}%", f"{r['Mean_MaxDD%']:.2f}%", f"{r['Worst_MaxDD%']:.2f}%", str(r["Total_Calls"]))
    console.print(t_tc)
    console.print(f"[green]✓ All Phase 3-10 experiments complete in {time.time() - t0:.1f}s[/green]")


if __name__ == "__main__":
    main()
