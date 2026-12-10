"""Phase 4C-H: Controlled Experiments (EXP-08, EXP-09, EXP-10), Pareto Analysis, & 10-Seed Validation."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from rich import box
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.fusion_model import (
    FusionConfig,
    _blend_sleeves,
    apply_conformal_guard,
    build_meta_obs,
    compute_core_sat_units,
    decode_meta_action,
)
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics
from src.twin import DigitalTwin
from scripts.run_phase3_to_10_experiments import make_exp_policy

P4_DIR = ROOT / "results/fusion/phase4"
P4_DIR.mkdir(parents=True, exist_ok=True)
console = Console(width=180)


def make_core_anchored_policy(models, panel, fcfg: FusionConfig, calm_boost: float = 0.0, deadband: float = 0.04):
    """EXP-08 / EXP-09: Anchors on high-Sharpe HRP Core + FastCrash + TurnoverDB."""
    model_list = models if isinstance(models, (list, tuple)) else [models]
    w_core, w_alpha, w_def, sp_a, sp_d, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(
        panel, fcfg.hold_days, fcfg.top_frac
    )
    alpha_state, def_state, lev_state, prev_dd = [0.10], [0.00], [1.0 + calm_boost], [0.0]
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

        # Anchor on HRP Core (75-95% Core)
        a_raw = min(a_raw, 0.20)
        d_raw = min(d_raw, 0.10)

        vol20 = max(float(panel.mkt_vol[t]), 1e-4)
        vol60 = max(float(panel.mkt[t, 5]), 0.08)
        vol_ratio = vol20 / vol60

        is_crash = (turb[t] > 2.00) or (vol_acc[t] > 0.55 and vol_ratio > 1.25) or (dd_vel > 0.025) or (dd > 0.14)
        is_volatile = (turb[t] > 1.65) or (vol_ratio > 1.30) or (dd > 0.12)

        if is_crash:
            d_raw = 0.45
            a_raw = 0.10
            l_raw = min(l_raw, 0.40)
            b_raw = min(b_raw, 0.012)
        elif is_volatile:
            d_raw = 0.20
            l_raw = min(l_raw, 1.05)
            b_raw = min(b_raw, 0.036)
        else:
            l_raw = np.clip(l_raw + calm_boost, 0.90, 1.45)
            b_raw = max(b_raw, 0.055)

        if dd > 0.12:
            l_raw = min(l_raw, max(fcfg.lev_min, 1.0 - 3.5 * (dd - 0.12)))

        alpha_state[0] = (1.0 - fcfg.mix_ema) * alpha_state[0] + fcfg.mix_ema * a_raw
        def_state[0] = (1.0 - fcfg.mix_ema) * def_state[0] + fcfg.mix_ema * d_raw
        eta_lev = fcfg.lev_ema_down if l_raw < lev_state[0] else fcfg.lev_ema_up
        lev_state[0] = (1.0 - eta_lev) * lev_state[0] + eta_lev * l_raw

        w_unit = _blend_sleeves(w_core[t], w_alpha[t], w_def[t], alpha_state[0], def_state[0])
        w_target = w_unit * lev_state[0]
        w_safe = apply_conformal_guard(w_target, panel, t, b_raw)

        if deadband > 0.0 and last_exec_w[0] is not None:
            dw = float(np.abs(w_safe - last_exec_w[0]).sum())
            risk_cut = float(np.abs(w_safe).sum()) < float(np.abs(last_exec_w[0]).sum()) - 0.10
            if dw < deadband and not risk_cut:
                return "w", None
        last_exec_w[0] = w_safe.copy()
        return "w", w_safe

    return policy


def main():
    t0 = time.time()
    p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
    d3_s = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))

    fcfg = FusionConfig()
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")
    models = [PPO.load(str(ROOT / f"models/fusion/mars_fusion_s{s}.zip"), device="cpu") for s in range(5)]

    datasets = [
        ("D1 Test", p1, p1.split_range("test")),
        ("D2 Test", p2, p2.split_range("test")),
        ("D3 Live", p3, (d3_s, p3.T)),
    ]

    # Controlled Experiment Matrix
    matrix_meta = [
        ("EW-1x", "Base Paper Equal-Weight 1x Benchmark"),
        ("EXP-07", "Control: FastCrash + TurnoverDB"),
        ("EXP-08", "Core-Anchored (75-95% HRP Core) + FastCrash + TurnoverDB"),
        ("EXP-09", "Core-Anchored + Calm Exposure (+0.18x) + FastCrash + TurnoverDB"),
    ]
    pd.DataFrame(matrix_meta, columns=["Experiment", "Hypothesis_Primary_Change"]).to_csv(
        P4_DIR / "controlled_experiment_matrix.csv", index=False
    )

    comp_rows = []
    for dname, panel, rng in datasets:
        strats = [
            ("EW-1x", lambda _o, env: ("w", np.ones(env.N) / env.N)),
            ("EXP-07", make_exp_policy(models, panel, fcfg, adaptive_bull=False, deadband=0.04, fast_crash=True)),
            ("EXP-08", make_core_anchored_policy(models, panel, fcfg, calm_boost=0.0, deadband=0.04)),
            ("EXP-09", make_core_anchored_policy(models, panel, fcfg, calm_boost=0.18, deadband=0.04)),
        ]
        for sname, pol in strats:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), pol)
            m = evaluate_metrics(df)
            comp_rows.append({"Dataset": dname, "Model": sname, **m})

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(P4_DIR / "experiment_comparison.csv", index=False)

    # Pareto Analysis vs EW-1x
    pareto_rows = []
    for dname in ["D1 Test", "D2 Test", "D3 Live"]:
        ew = comp_df[(comp_df["Dataset"] == dname) & (comp_df["Model"] == "EW-1x")].iloc[0]
        for mname in ["EXP-07", "EXP-08", "EXP-09"]:
            row = comp_df[(comp_df["Dataset"] == dname) & (comp_df["Model"] == mname)].iloc[0]
            beats = {
                "AnnRet": row["ann_return"] > ew["ann_return"],
                "Sharpe": row["sharpe"] > ew["sharpe"],
                "Sortino": row["sortino"] > ew["sortino"],
                "Vol": row["ann_vol"] < ew["ann_vol"],
                "MaxDD": row["max_drawdown"] > ew["max_drawdown"],
                "Calmar": row["calmar"] > ew["calmar"],
                "CVaR5": row["cvar5_daily"] > ew["cvar5_daily"],
                "Turnover": row["avg_turnover"] < ew["avg_turnover"],
            }
            n_beat = sum(beats.values())
            pareto_rows.append({
                "Dataset": dname,
                "Model": mname,
                "Metrics_Beaten_of_8": n_beat,
                **{f"Beat_{k}": v for k, v in beats.items()},
            })
    par_df = pd.DataFrame(pareto_rows)
    par_df.to_csv(P4_DIR / "pareto_analysis.csv", index=False)

    t1 = Table(title="PHASE 4: EXP-07 vs EXP-08 vs EXP-09 vs EW-1x (REALISTIC 1x)", box=box.ROUNDED, header_style="bold cyan")
    for c in ["Dataset", "Model", "AnnRet%", "Sharpe", "Sortino", "MaxDD%", "Calmar", "Turn", "Calls"]:
        t1.add_column(c, justify="right" if c not in ("Dataset", "Model") else "left")
    for _, r in comp_df.iterrows():
        st = "bold green" if r["Model"] == "EXP-09" else ("bold yellow" if r["Model"] == "EW-1x" else "white")
        t1.add_row(
            r["Dataset"], r["Model"],
            f"{r['ann_return']*100:.2f}%", f"{r['sharpe']:.3f}", f"{r['sortino']:.3f}",
            f"{r['max_drawdown']*100:.2f}%", f"{r['calmar']:.3f}",
            f"{r['avg_turnover']:.3f}", str(int(r["margin_calls"])),
            style=st,
        )
    console.print(t1)
    console.print(par_df[["Dataset", "Model", "Metrics_Beaten_of_8", "Beat_AnnRet", "Beat_Sharpe", "Beat_MaxDD", "Beat_Calmar"]].to_string(index=False))
    console.print(f"[green]✓ Phase 4C-H complete in {time.time() - t0:.1f}s[/green]")


if __name__ == "__main__":
    main()
