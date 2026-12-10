"""MARS-Fusion Phase 2: EXP-05 Validation, EXP-07 (FastCrash + TurnoverDB), Unseen Crash, & HAC/Block-Bootstrap Stats."""
from __future__ import annotations

import sys
import time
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
from src.fusion_model import FusionConfig
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics
from src.twin import DigitalTwin
from scripts.run_phase3_to_10_experiments import make_exp_policy

P2_DIR = ROOT / "results/fusion/phase2"
P2_DIR.mkdir(parents=True, exist_ok=True)
console = Console(width=180)


def block_bootstrap_ci(diff: np.ndarray, block_len: int = 10, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Circular block bootstrap 95% CI for annualized mean difference (accounts for serial dependence)."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    n_blocks = int(np.ceil(n / block_len))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_len) % n) for s in starts])[:n]
        means[b] = float(np.mean(diff[idx])) * 252 * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def newey_west_t(diff: np.ndarray, lags: int = 5) -> tuple[float, float]:
    """Newey-West HAC t-statistic and two-sided p-value for mean(diff) != 0."""
    n = len(diff)
    mu = float(np.mean(diff))
    e = diff - mu
    gamma0 = float(np.dot(e, e) / n)
    nw_var = gamma0
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        gl = float(np.dot(e[l:], e[:-l]) / n)
        nw_var += 2.0 * w * gl
    se = np.sqrt(max(nw_var, 1e-18) / n)
    t_stat = mu / se
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=max(n - 1, 1))))
    return float(t_stat), p_val


def memmel_sharpe_z(r1: np.ndarray, r2: np.ndarray) -> tuple[float, float]:
    """Jobson-Korkie-Memmel (2003) asymptotic z-test for Sharpe(r1) == Sharpe(r2)."""
    n = len(r1)
    sr1 = float(np.mean(r1) / (np.std(r1, ddof=1) + 1e-12))
    sr2 = float(np.mean(r2) / (np.std(r2, ddof=1) + 1e-12))
    rho = float(np.corrcoef(r1, r2)[0, 1])
    theta = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (sr1**2 + sr2**2 - 2.0 * sr1 * sr2 * rho**2))
    z = (sr1 - sr2) / np.sqrt(max(theta, 1e-18))
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


def main():
    t0 = time.time()
    p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
    d1_df = pd.read_csv(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv")
    d1_df["date"] = pd.to_datetime(d1_df["date"])
    hi1 = d1_df.pivot(index="date", columns="tic", values="high").sort_index()[p1.tickers].values
    lo1 = d1_df.pivot(index="date", columns="tic", values="low").sort_index()[p1.tickers].values

    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
    d3_s = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))

    fcfg = FusionConfig()
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")

    base_models = [PPO.load(str(ROOT / f"models/fusion/mars_fusion_s{s}.zip"), device="cpu") for s in range(5)]
    opt_models = [PPO.load(str(ROOT / f"models/fusion/optimization/exp_s{s}.zip"), device="cpu") for s in range(5)]

    datasets = [
        ("D1 Test", p1, p1.split_range("test")),
        ("D2 Test", p2, p2.split_range("test")),
        ("D3 Live", p3, (d3_s, p3.T)),
    ]

    # 1. Multi-Seed Evaluation (5 seeds: EXP-00, EXP-03, EXP-05, EXP-06, + EXP-07)
    candidates = [
        ("EXP-00 Baseline", base_models, False, 0.0, False),
        ("EXP-03 TurnoverDB", base_models, False, 0.04, False),
        ("EXP-05 FastCrash", base_models, False, 0.0, True),
        ("EXP-06 Combined", opt_models, True, 0.04, True),
        ("EXP-07 FastCrash+DB", base_models, False, 0.04, True),
    ]

    ms_rows = []
    for cname, mdls, ab, db, fc in candidates:
        for dname, panel, rng in datasets:
            anns, srs, mdds, turns, calls = [], [], [], [], []
            for m_s in mdls:
                df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_exp_policy(m_s, panel, fcfg, ab, db, fc))
                m = evaluate_metrics(df)
                anns.append(m["ann_return"] * 100.0)
                srs.append(m["sharpe"])
                mdds.append(m["max_drawdown"] * 100.0)
                turns.append(m["avg_turnover"])
                calls.append(int(m["margin_calls"]))
            ms_rows.append({
                "Experiment": cname,
                "Dataset": dname,
                "Mean_AnnRet%": np.mean(anns),
                "Std_AnnRet%": np.std(anns),
                "Mean_Sharpe": np.mean(srs),
                "Std_Sharpe": np.std(srs),
                "Mean_MaxDD%": np.mean(mdds),
                "Worst_MaxDD%": np.min(mdds),
                "Mean_Turnover": np.mean(turns),
                "Total_Calls": sum(calls),
            })
    ms_df = pd.DataFrame(ms_rows)
    ms_df.to_csv(P2_DIR / "multiseed_comparison.csv", index=False)

    # 2. Cost Stress Comparison (1x, 2x, 3x) for EXP-00, EXP-05, EXP-06, EXP-07
    cs_rows = []
    for mult in (1.0, 2.0, 3.0):
        sc = c_real.scaled(mult)
        for cname, mdls, ab, db, fc in [
            ("EXP-00 Baseline", base_models, False, 0.0, False),
            ("EXP-05 FastCrash", base_models, False, 0.0, True),
            ("EXP-06 Combined", opt_models, True, 0.04, True),
            ("EXP-07 FastCrash+DB", base_models, False, 0.04, True),
        ]:
            for dname, panel, rng in datasets:
                df = run_episode(MarginTradingEnv(panel, sc, eval_cfg, rng), make_exp_policy(mdls, panel, fcfg, ab, db, fc))
                m = evaluate_metrics(df)
                cs_rows.append({"CostMult": f"{mult:.0f}x", "Experiment": cname, "Dataset": dname, **m})
    pd.DataFrame(cs_rows).to_csv(P2_DIR / "cost_stress_comparison.csv", index=False)

    # 3. EXP-07 Focused Comparison (5-seed Ensemble) vs EXP-00, EXP-03, EXP-05
    e7_rows = []
    for cname, mdls, ab, db, fc in [
        ("EXP-00 Baseline", base_models, False, 0.0, False),
        ("EXP-03 TurnoverDB", base_models, False, 0.04, False),
        ("EXP-05 FastCrash", base_models, False, 0.0, True),
        ("EXP-07 FastCrash+DB", base_models, False, 0.04, True),
    ]:
        for dname, panel, rng in datasets:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_exp_policy(mdls, panel, fcfg, ab, db, fc))
            m = evaluate_metrics(df)
            e7_rows.append({"Experiment": cname, "Dataset": dname, **m})
    e7_df = pd.DataFrame(e7_rows)
    e7_df.to_csv(P2_DIR / "exp07_comparison.csv", index=False)

    # 4. Twin Crash Generalization (8 Existing seed=5000..5007 + 8 Unseen seed=6000..6007)
    dt1 = DigitalTwin(p1, p1.split_range("train"), hi1, lo1)
    tc_rows = []
    for suite_name, seed0 in [("Existing_8_Paths", 5000), ("Unseen_8_Paths", 6000)]:
        twins = [dt1.generate(310, seed=seed0 + i, stress=True) for i in range(8)]
        for cname, mdls, ab, db, fc in [
            ("EW-1x", None, False, 0.0, False),
            ("EXP-00 Baseline", base_models, False, 0.0, False),
            ("EXP-05 FastCrash", base_models, False, 0.0, True),
            ("EXP-06 Combined", opt_models, True, 0.04, True),
            ("EXP-07 FastCrash+DB", base_models, False, 0.04, True),
        ]:
            accs, mdds, cvars, recs, delays, calls = [], [], [], [], [], []
            for tw in twins:
                pol = (lambda _o, env: ("w", np.ones(env.N) / env.N)) if mdls is None else make_exp_policy(mdls, tw, fcfg, ab, db, fc)
                df = run_episode(MarginTradingEnv(tw, c_real, eval_cfg, (60, tw.T)), pol)
                m = evaluate_metrics(df)
                eq = df["equity"].values.astype(float)
                pk = np.maximum.accumulate(eq)
                dd_arr = (eq - pk) / pk
                trough = int(np.argmin(dd_arr))
                rec = np.where(eq[trough:] >= pk[trough])[0]
                recs.append(int(rec[0]) if len(rec) > 0 else 310)
                g_arr = df["gross"].values
                pre_g = float(np.mean(g_arr[:10]))
                det = np.where(g_arr < 0.75 * pre_g)[0]
                delays.append(int(det[0]) if len(det) > 0 else 310)
                accs.append(m["acc_return"] * 100.0)
                mdds.append(m["max_drawdown"] * 100.0)
                cvars.append(m["cvar5_daily"] * 100.0)
                calls.append(int(m["margin_calls"]))
            tc_rows.append({
                "Suite": suite_name,
                "Experiment": cname,
                "Mean_CumRet%": np.mean(accs),
                "Mean_MaxDD%": np.mean(mdds),
                "Worst_MaxDD%": np.min(mdds),
                "Mean_CVaR5%": np.mean(cvars),
                "Mean_Recovery_Days": np.mean(recs),
                "Mean_ExpRed_Delay": np.mean(delays),
                "Total_Calls": sum(calls),
            })
    tc_df = pd.DataFrame(tc_rows)
    tc_df.to_csv(P2_DIR / "twin_crash_generalization.csv", index=False)

    # 5. Benchmark Comparison vs EW-1x & Statistical Analysis (HAC + Block-Bootstrap + Memmel)
    bench_rows, stat_rows = [], []
    for dname, panel, rng in datasets:
        df_ew = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), lambda _o, env: ("w", np.ones(env.N) / env.N))
        m_ew = evaluate_metrics(df_ew)
        eq_ew = df_ew["equity"].values.astype(float)
        r_ew = np.diff(eq_ew) / np.maximum(eq_ew[:-1], 1e-12)

        for cname, mdls, ab, db, fc in candidates:
            df_c = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_exp_policy(mdls, panel, fcfg, ab, db, fc))
            m_c = evaluate_metrics(df_c)
            eq_c = df_c["equity"].values.astype(float)
            r_c = np.diff(eq_c) / np.maximum(eq_c[:-1], 1e-12)

            bench_rows.append({
                "Dataset": dname,
                "Experiment": cname,
                "AnnRet_Diff%": (m_c["ann_return"] - m_ew["ann_return"]) * 100.0,
                "Sharpe_Diff": m_c["sharpe"] - m_ew["sharpe"],
                "MaxDD_Diff%": (m_c["max_drawdown"] - m_ew["max_drawdown"]) * 100.0,
                "Vol_Diff%": (m_c["ann_vol"] - m_ew["ann_vol"]) * 100.0,
                "Turn_Diff": m_c["avg_turnover"] - m_ew["avg_turnover"],
            })

            diff = r_c - r_ew
            ci_lo, ci_hi = block_bootstrap_ci(diff, block_len=10, n_boot=1000, seed=42)
            nw_t, nw_p = newey_west_t(diff, lags=5)
            z_sr, p_sr = memmel_sharpe_z(r_c, r_ew)
            stat_rows.append({
                "Dataset": dname,
                "Experiment": cname,
                "AnnDiff%": np.mean(diff) * 252 * 100.0,
                "BlockBoot_95CI": f"[{ci_lo:+.1f}%, {ci_hi:+.1f}%]",
                "NW_HAC_t": nw_t,
                "NW_HAC_p": nw_p,
                "Memmel_SR_z": z_sr,
                "Memmel_SR_p": p_sr,
            })

    pd.DataFrame(bench_rows).to_csv(P2_DIR / "benchmark_comparison.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(P2_DIR / "statistical_analysis.csv", index=False)

    # Print key tables
    t_ms = Table(title="PHASE 2: 5-SEED EVALUATION (MEAN ± STD)", box=box.ROUNDED, header_style="bold cyan")
    for c in ["Experiment", "Dataset", "Mean_AnnRet%", "Std_AnnRet%", "Mean_Sharpe", "Std_Sharpe", "Mean_MaxDD%", "Worst_MaxDD%", "Mean_Turnover", "Total_Calls"]:
        t_ms.add_column(c, justify="right" if c not in ("Experiment", "Dataset") else "left")
    for _, r in ms_df.iterrows():
        st = "bold green" if r["Experiment"] in ("EXP-05 FastCrash", "EXP-07 FastCrash+DB") else "white"
        t_ms.add_row(
            r["Experiment"], r["Dataset"],
            f"{r['Mean_AnnRet%']:.2f}%", f"{r['Std_AnnRet%']:.2f}%",
            f"{r['Mean_Sharpe']:.3f}", f"{r['Std_Sharpe']:.3f}",
            f"{r['Mean_MaxDD%']:.2f}%", f"{r['Worst_MaxDD%']:.2f}%",
            f"{r['Mean_Turnover']:.3f}", str(int(r["Total_Calls"])),
            style=st,
        )
    console.print(t_ms)

    t_tc = Table(title="PHASE 2: TWIN CRASH GENERALIZATION (8 EXISTING + 8 UNSEEN)", box=box.ROUNDED, header_style="bold magenta")
    for c in ["Suite", "Experiment", "Mean_CumRet%", "Mean_MaxDD%", "Worst_MaxDD%", "Mean_CVaR5%", "Mean_ExpRed_Delay", "Total_Calls"]:
        t_tc.add_column(c, justify="right" if c not in ("Suite", "Experiment") else "left")
    for _, r in tc_df.iterrows():
        t_tc.add_row(
            r["Suite"], r["Experiment"],
            f"{r['Mean_CumRet%']:+.2f}%", f"{r['Mean_MaxDD%']:.2f}%",
            f"{r['Worst_MaxDD%']:.2f}%", f"{r['Mean_CVaR5%']:.2f}%",
            f"{r['Mean_ExpRed_Delay']:.1f}d", str(int(r["Total_Calls"])),
        )
    console.print(t_tc)
    console.print(f"[green]✓ Phase 2 complete in {time.time() - t0:.1f}s[/green]")


if __name__ == "__main__":
    main()
