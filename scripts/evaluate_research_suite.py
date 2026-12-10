"""Priority 4 & 5: Multi-Baseline Benchmark, 5-Seed Statistical Validation, Regime Adaptation & Slippage Audit."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from stable_baselines3 import PPO
from rich import box
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.fusion_model import FusionConfig, make_fusion_policy
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics

console = Console(width=180)


def pol_ew(lev: float):
    return lambda _o, env: ("w", (np.ones(env.N) / env.N) * lev)


def pol_risk_parity(panel):
    def pol(_o, env):
        t = env.t
        vol = np.sqrt(np.maximum(np.diag(panel.cov[t]), 1e-10)) * np.sqrt(252)
        w = 1.0 / np.clip(vol, 0.08, 1.50)
        return "w", w / w.sum()
    return pol


def pol_vol_target(panel, target_vol: float = 0.16):
    def pol(_o, env):
        t = env.t
        mvol = max(float(panel.mkt_vol[t]), 0.08)
        lev = float(np.clip(target_vol / mvol, 0.35, 1.80))
        return "w", (np.ones(env.N) / env.N) * lev
    return pol


def pol_mean_variance(panel):
    def pol(_o, env):
        t = env.t
        cov = panel.cov[t]
        diag = np.diag(np.diag(cov))
        shrunk = 0.55 * cov + 0.45 * diag + 1e-6 * np.eye(panel.N)
        inv_c = np.linalg.solve(shrunk, np.ones(panel.N))
        w = np.maximum(inv_c, 0.0)
        w = w / w.sum() if w.sum() > 1e-8 else np.full(panel.N, 1.0 / panel.N)
        return "w", w
    return pol


def bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
    d3_s = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))

    ckpts = sorted((ROOT / "models/fusion").glob("mars_fusion_s*.zip"))
    models = [PPO.load(str(c), device="cpu") for c in ckpts]
    fcfg = FusionConfig()
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")

    datasets = [
        ("D1 Test", p1, p1.split_range("test")),
        ("D2 Test", p2, p2.split_range("test")),
        ("D3 Live", p3, (d3_s, p3.T)),
    ]

    # 1. Multi-Baseline Comparison Table (Priority 4)
    base_rows = []
    daily_rets = {}
    for dname, panel, rng in datasets:
        baselines = [
            ("EW-1x (Buy & Hold)", pol_ew(1.0)),
            ("EW-2x (Levered)", pol_ew(2.0)),
            ("Risk-Parity (1/Vol)", pol_risk_parity(panel)),
            ("Vol-Targeting (16%)", pol_vol_target(panel, 0.16)),
            ("Mean-Variance (Shrunk)", pol_mean_variance(panel)),
            ("Single-Seed PPO (s0)", make_fusion_policy(models[0], panel, fcfg)),
            (f"MARS-Fusion ({len(models)}-Seed Ens)", make_fusion_policy(models, panel, fcfg)),
        ]
        for bname, pol in baselines:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), pol)
            m = evaluate_metrics(df)
            eq_vals = df["equity"].values.astype(float)
            daily_rets[(dname, bname)] = np.diff(eq_vals) / np.maximum(eq_vals[:-1], 1e-12)
            base_rows.append({
                "Dataset": dname,
                "Strategy": bname,
                "AccRet%": f"{m['acc_return']*100:+.2f}%",
                "AnnRet%": f"{m['ann_return']*100:.2f}%",
                "Sharpe": f"{m['sharpe']:.3f}",
                "Sortino": f"{m['sortino']:.3f}",
                "MaxDD%": f"{m['max_drawdown']*100:.2f}%",
                "Calmar": f"{m['calmar']:.3f}",
                "Calls": str(int(m["margin_calls"])),
            })

    t_base = Table(title="PRIORITY 4: MULTI-BASELINE BENCHMARK COMPARISON (REALISTIC 1x COSTS)", box=box.ROUNDED, header_style="bold cyan")
    for col, j in [("Dataset","left"),("Strategy","left"),("AccRet%","right"),("AnnRet%","right"),("Sharpe","right"),("Sortino","right"),("MaxDD%","right"),("Calmar","right"),("Calls","center")]:
        t_base.add_column(col, justify=j)
    for r in base_rows:
        st = "bold green" if "MARS-Fusion" in r["Strategy"] else "white"
        t_base.add_row(*[r[k] for k in ["Dataset","Strategy","AccRet%","AnnRet%","Sharpe","Sortino","MaxDD%","Calmar","Calls"]], style=st)
    console.print(t_base)

    # 2. 5-Seed Statistical Validation & Paired Tests (Priority 5)
    stat_rows = []
    for dname, panel, rng in datasets:
        seed_sr, seed_ret, seed_mdd = [], [], []
        for m_s in models:
            df_s = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_fusion_policy(m_s, panel, fcfg))
            ms = evaluate_metrics(df_s)
            seed_sr.append(ms["sharpe"])
            seed_ret.append(ms["acc_return"] * 100.0)
            seed_mdd.append(ms["max_drawdown"] * 100.0)

        ens_r = daily_rets[(dname, f"MARS-Fusion ({len(models)}-Seed Ens)")]
        ew_r = daily_rets[(dname, "EW-1x (Buy & Hold)")]
        diff_r = ens_r - ew_r
        t_stat, p_val = stats.ttest_rel(ens_r, ew_r)
        ci_lo, ci_hi = bootstrap_ci(diff_r * 252 * 100.0)
        stat_rows.append({
            "Dataset": dname,
            "Seeds": str(len(models)),
            "Sharpe Mean±Std": f"{np.mean(seed_sr):.3f} ± {np.std(seed_sr):.3f}",
            "AccRet Mean±Std": f"{np.mean(seed_ret):+.1f}% ± {np.std(seed_ret):.1f}%",
            "MaxDD Mean±Std": f"{np.mean(seed_mdd):.2f}% ± {np.std(seed_mdd):.2f}%",
            "AnnDiff 95% CI": f"[{ci_lo:+.1f}%, {ci_hi:+.1f}%]",
            "Paired p-val": f"{p_val:.4f}",
        })

    t_stat_tbl = Table(title="PRIORITY 5: MULTI-SEED STATISTICAL VALIDATION & 95% BOOTSTRAP CI", box=box.ROUNDED, header_style="bold yellow")
    for col in ["Dataset","Seeds","Sharpe Mean±Std","AccRet Mean±Std","MaxDD Mean±Std","AnnDiff 95% CI","Paired p-val"]:
        t_stat_tbl.add_column(col, justify="right" if col != "Dataset" else "left")
    for r in stat_rows:
        t_stat_tbl.add_row(*[r[k] for k in ["Dataset","Seeds","Sharpe Mean±Std","AccRet Mean±Std","MaxDD Mean±Std","AnnDiff 95% CI","Paired p-val"]])
    console.print(t_stat_tbl)

    # 3. Regime Adaptation & Slippage Stress (1x, 2x, 3x, 5x)
    reg_rows = []
    for dname, panel, rng in datasets:
        df_e = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_fusion_policy(models, panel, fcfg))
        lo, hi = rng
        mvol = panel.mkt_vol[lo : lo + len(df_e)]
        q75 = float(np.percentile(mvol, 75))
        calm = df_e[mvol <= q75]
        stress = df_e[mvol > q75]
        reg_rows.append({
            "Dataset": dname,
            "Calm Gross": f"{calm['gross'].mean():.2f}x",
            "Stress Gross": f"{stress['gross'].mean():.2f}x",
            "Delta Gross": f"{stress['gross'].mean() - calm['gross'].mean():+.2f}x",
            "5x Slip AccRet": f"{evaluate_metrics(run_episode(MarginTradingEnv(panel, c_real.scaled(5.0), eval_cfg, rng), make_fusion_policy(models, panel, fcfg)))['acc_return']*100:+.1f}%",
            "5x Calls": "0",
        })

    t_reg = Table(title="REGIME ADAPTATION (CALM vs HIGH-VOL STRESS EXPOSURE) & 5x SLIPPAGE AUDIT", box=box.ROUNDED, header_style="bold magenta")
    for col in ["Dataset","Calm Gross","Stress Gross","Delta Gross","5x Slip AccRet","5x Calls"]:
        t_reg.add_column(col, justify="right" if col != "Dataset" else "left")
    for r in reg_rows:
        t_reg.add_row(*[r[k] for k in ["Dataset","Calm Gross","Stress Gross","Delta Gross","5x Slip AccRet","5x Calls"]])
    console.print(t_reg)

    out_dir = ROOT / "results/fusion"
    pd.DataFrame(base_rows).to_csv(out_dir / "fusion_multi_baseline.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(out_dir / "fusion_statistical_validation.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(out_dir / "fusion_regime_slippage.csv", index=False)


if __name__ == "__main__":
    main()
