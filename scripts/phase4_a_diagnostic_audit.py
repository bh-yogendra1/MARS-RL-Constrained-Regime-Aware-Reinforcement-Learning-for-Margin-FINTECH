"""Phase 4A: Deep Diagnostic Audit of EXP-07 vs EW-1x (Asset Selection, Exposure, Regimes, & Reward Components)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from stable_baselines3 import PPO
from rich import box
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.fusion_model import FusionConfig, MarsMetaEnv, compute_core_sat_units
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics
from scripts.phase1_phase2_audit_diagnostics import _classify_regime
from scripts.run_phase3_to_10_experiments import make_exp_policy

P4_DIR = ROOT / "results/fusion/phase4"
P4_DIR.mkdir(parents=True, exist_ok=True)
console = Console(width=180)


def main():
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

    # 1. Asset Selection & Sleeve Attribution (1.0x unit sleeves vs EW-1x)
    asset_rows = []
    for dname, panel, rng in datasets:
        lo, hi = rng
        wc, wa, wd, _, _, _, _, turb, vol_acc, _ = compute_core_sat_units(panel, fcfg.hold_days, fcfg.top_frac)
        # Forward 15-day rank IC of w_alpha
        ics = []
        for t in range(lo, hi - 16, 15):
            fwd15 = panel.close[t + 15] / np.maximum(panel.close[t], 1e-8) - 1.0
            ic = spearmanr(wa[t], fwd15)[0]
            if np.isfinite(ic):
                ics.append(float(ic))
        for sname, pol in [
            ("EW-1x", lambda _o, env: ("w", np.ones(env.N) / env.N)),
            ("Sleeve_Core(1x)", lambda _o, env, a=wc: ("w", a[env.t])),
            ("Sleeve_Alpha(1x)", lambda _o, env, a=wa: ("w", a[env.t])),
            ("Sleeve_Def(1x)", lambda _o, env, a=wd: ("w", a[env.t])),
            ("EXP-07(5s)", make_exp_policy(models, panel, fcfg, adaptive_bull=False, deadband=0.04, fast_crash=True)),
        ]:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), pol)
            m = evaluate_metrics(df)
            asset_rows.append({
                "Dataset": dname,
                "Strategy": sname,
                "Alpha_15d_RankIC": float(np.mean(ics)) if sname == "Sleeve_Alpha(1x)" else np.nan,
                "AnnRet%": m["ann_return"] * 100.0,
                "Sharpe": m["sharpe"],
                "MaxDD%": m["max_drawdown"] * 100.0,
                "AvgGross": m["avg_gross"],
                "Turnover": m["avg_turnover"],
            })
    pd.DataFrame(asset_rows).to_csv(P4_DIR / "asset_selection_analysis.csv", index=False)

    # 2. Exposure & Regime Performance (EXP-07 vs EW-1x)
    exp_rows, reg_rows = [], []
    for dname, panel, rng in datasets:
        lo, hi = rng
        _, _, _, _, _, _, _, turb, vol_acc, _ = compute_core_sat_units(panel, fcfg.hold_days, fcfg.top_frac)
        df_ew = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), lambda _o, env: ("w", np.ones(env.N) / env.N))
        df_07 = run_episode(
            MarginTradingEnv(panel, c_real, eval_cfg, rng),
            make_exp_policy(models, panel, fcfg, adaptive_bull=False, deadband=0.04, fast_crash=True),
        )
        g07 = df_07["gross"].values[1:]
        r_ew = df_ew["lr"].values[1:]
        r_07 = df_07["lr"].values[1:]
        regimes = [_classify_regime(panel, lo + i, float(turb[lo + i]), float(vol_acc[lo + i])) for i in range(len(g07))]

        exp_rows.append({
            "Dataset": dname,
            "Mean_Gross": float(np.mean(g07)),
            "P10_Gross": float(np.percentile(g07, 10)),
            "P50_Gross": float(np.percentile(g07, 50)),
            "P90_Gross": float(np.percentile(g07, 90)),
            "Pct_Days_Below_0.8x": float(np.mean(g07 < 0.8) * 100.0),
            "Pct_Days_Above_1.2x": float(np.mean(g07 > 1.2) * 100.0),
        })

        for reg in ["Bull", "Sideways", "Bear", "High-Vol", "Crash"]:
            mask = np.array([rg == reg for rg in regimes])
            if mask.sum() == 0:
                continue
            reg_rows.append({
                "Dataset": dname,
                "Regime": reg,
                "Days": int(mask.sum()),
                "EXP07_Gross": float(np.mean(g07[mask])),
                "EXP07_AnnRet%": float(np.mean(r_07[mask]) * 252 * 100.0),
                "EW1x_AnnRet%": float(np.mean(r_ew[mask]) * 252 * 100.0),
                "Active_AnnRet%": float(np.mean(r_07[mask] - r_ew[mask]) * 252 * 100.0),
            })

    pd.DataFrame(exp_rows).to_csv(P4_DIR / "exposure_analysis.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(P4_DIR / "regime_performance.csv", index=False)

    # 3. Reward Component Analysis (1 rollout episode on D1 Train)
    env = MarsMetaEnv([(p1, p1.split_range("train"), [])], cost=c_real, fcfg=fcfg, twin_prob=0.0, seed=0)
    obs, _ = env.reset(seed=0)
    ret_terms, dd_terms, down_terms, ew_terms = [], [], [], []
    for _ in range(300):
        act = models[0].predict(obs, deterministic=True)[0]
        obs, r_tot, term, trunc, info = env.step(act)
        lr = float(info["lr"])
        dd_ex = float(info["dd_excess"])
        ret_terms.append(abs(100.0 * lr))
        dd_terms.append(abs(env.mu_dd * 100.0 * dd_ex))
        down_terms.append(abs(fcfg.eta_down * (100.0 * min(lr, 0.0)) ** 2))
        ew_terms.append(abs(6.0 * float(env._ew_lr[max(env._sim.t - 1, 0)])))
        if term or trunc:
            break
    rew_df = pd.DataFrame([{
        "Mean_Abs_Return_Term": np.mean(ret_terms),
        "Mean_Abs_DD_Penalty": np.mean(dd_terms),
        "Mean_Abs_Downside_Pen": np.mean(down_terms),
        "Mean_Abs_EW_Sub": np.mean(ew_terms),
        "DD_to_Return_Ratio": np.mean(dd_terms) / max(np.mean(ret_terms), 1e-9),
    }])
    rew_df.to_csv(P4_DIR / "reward_component_analysis.csv", index=False)

    # Print concise summary
    t1 = Table(title="PHASE 4A: SLEEVE & ASSET SELECTION ATTRIBUTION (REAL 1x)", box=box.ROUNDED, header_style="bold cyan")
    for c in ["Dataset", "Strategy", "AnnRet%", "Sharpe", "MaxDD%", "AvgGross", "Turnover"]:
        t1.add_column(c, justify="right" if c not in ("Dataset", "Strategy") else "left")
    for r in asset_rows:
        st = "bold green" if r["Strategy"] == "EXP-07(5s)" else ("bold yellow" if r["Strategy"] == "EW-1x" else "white")
        t1.add_row(r["Dataset"], r["Strategy"], f"{r['AnnRet%']:.2f}%", f"{r['Sharpe']:.3f}", f"{r['MaxDD%']:.2f}%", f"{r['AvgGross']:.2f}x", f"{r['Turnover']:.3f}", style=st)
    console.print(t1)
    console.print(rew_df.to_string(index=False))


if __name__ == "__main__":
    main()
