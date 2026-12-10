"""Phase 6: Asset-Level Attribution, Alpha Signal Rank-IC Audit, & Controlled EXP-11A/B/C/D Experiments."""
from __future__ import annotations

import sys
import time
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
from src.fusion_model import FusionConfig, apply_conformal_guard, compute_core_sat_units
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics
from scripts.phase5_exp10 import make_exp10_policy
from scripts.run_phase2_validation import block_bootstrap_ci, newey_west_t

P6_DIR = ROOT / "results/fusion/phase6"
P6_DIR.mkdir(parents=True, exist_ok=True)
console = Console(width=180)


def make_exp11_policy(models, panel, fcfg: FusionConfig, mode: str = "11A", deadband: float = 0.05):
    """Controlled EXP-11A/B/C/D variants on top of EXP-10C."""
    w_core, w_alpha, w_def, _, _, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(
        panel, fcfg.hold_days, fcfg.top_frac
    )
    c = panel.close
    T, N = panel.T, panel.N
    w_sig = np.full((T, N), 1.0 / N, dtype=np.float64)
    last_w = np.full(N, 1.0 / N, dtype=np.float64)
    last_t = -15
    for t in range(65, T):
        if (t - last_t) >= 15 or t == 65:
            lr20 = np.diff(np.log(c[t - 20 : t + 1]), axis=0)
            vol20 = np.std(lr20, axis=0) * np.sqrt(252) + 1e-4
            r60 = c[t - 3] / c[t - 60] - 1.0
            r20 = c[t - 1] / c[t - 20] - 1.0
            r5 = c[t] / c[t - 5] - 1.0
            if mode == "11A":
                sc = r60
            elif mode == "11B":
                sc = r60 / vol20
            elif mode == "11D":
                sc = 0.55 * (r60 / vol20) + 0.30 * (r20 / vol20) - 0.15 * (r5 / vol20)
            else:
                sc = np.zeros(N)
            if mode in ("11A", "11B", "11D"):
                ranks = np.argsort(np.argsort(sc)) / max(N - 1.0, 1.0)
                raw = np.maximum(ranks - 0.35, 0.0) / vol20
                raw = raw / raw.sum() if raw.sum() > 1e-8 else w_core[t]
                last_w = 0.50 * w_core[t] + 0.50 * raw
                last_w /= last_w.sum()
            else:
                last_w = w_core[t]
            last_t = t
        w_sig[t] = last_w

    base_pol = make_exp10_policy(models, panel, fcfg, trend_confirmed_boost=True, deadband=deadband)
    last_exec_w = [None]

    def pol(_obs, env: MarginTradingEnv):
        t = env.t
        _, w_b = base_pol(_obs, env)
        if w_b is None:
            return "w", None
        gross_b = float(np.abs(w_b).sum())
        w_u = w_sig[t] if mode in ("11A", "11B", "11D") else w_core[t]
        if mode == "11C":
            vol20 = max(float(panel.mkt_vol[t]), 1e-4)
            vol60 = max(float(panel.mkt[t, 5]), 0.08)
            if b200[t] > 0.0 and (vol20 / vol60) < 1.15:
                gross_b = max(gross_b, 1.12)
        w_t = w_u * gross_b
        w_safe = apply_conformal_guard(w_t, panel, t, 0.055 if b200[t] > 0 else 0.036)
        if deadband > 0 and last_exec_w[0] is not None:
            if float(np.abs(w_safe - last_exec_w[0]).sum()) < deadband:
                return "w", None
        last_exec_w[0] = w_safe.copy()
        return "w", w_safe

    return pol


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

    # Phase A: Asset Attribution (EXP-10C vs EW-1x)
    attr_rows = []
    for dname, panel, rng in datasets:
        lo, _ = rng
        df_10c = run_episode(
            MarginTradingEnv(panel, c_real, eval_cfg, rng),
            make_exp10_policy(models, panel, fcfg, trend_confirmed_boost=True, deadband=0.06),
        )
        W = df_10c.attrs["weights"]
        r_a = panel.close[lo + 1 : lo + 1 + len(W)] / np.maximum(panel.close[lo : lo + len(W)], 1e-8) - 1.0
        c10 = np.sum(W * r_a, axis=0) * 100.0
        cew = np.sum((1.0 / panel.N) * r_a, axis=0) * 100.0
        for i, tic in enumerate(panel.tickers):
            attr_rows.append({
                "Dataset": dname, "Ticker": tic,
                "Mean_Weight%": float(np.mean(W[:, i]) * 100.0),
                "EXP10C_Contrib%": float(c10[i]),
                "EW1x_Contrib%": float(cew[i]),
                "Diff%": float(c10[i] - cew[i]),
            })
    pd.DataFrame(attr_rows).to_csv(P6_DIR / "asset_attribution.csv", index=False)

    # Phase B: Alpha Signal Rank-IC Audit (15-day forward horizon)
    sig_rows = []
    for dname, panel, rng in datasets:
        lo, hi = rng
        c = panel.close
        sigs = {k: [] for k in ["mom_20d", "mom_60d", "mom_120d", "risk_adj_mom_60d", "rev_5d", "inv_vol_20d"]}
        for t in range(max(lo, 125), hi - 16, 15):
            fwd = c[t + 15] / np.maximum(c[t], 1e-8) - 1.0
            vol20 = np.std(np.diff(np.log(c[t - 20 : t + 1]), axis=0), axis=0) + 1e-4
            cand = {
                "mom_20d": c[t] / c[t - 20] - 1.0,
                "mom_60d": c[t] / c[t - 60] - 1.0,
                "mom_120d": c[t] / c[t - 120] - 1.0,
                "risk_adj_mom_60d": (c[t] / c[t - 60] - 1.0) / vol20,
                "rev_5d": -(c[t] / c[t - 5] - 1.0),
                "inv_vol_20d": 1.0 / vol20,
            }
            for k, v in cand.items():
                ic = spearmanr(v, fwd)[0]
                if np.isfinite(ic):
                    sigs[k].append(float(ic))
        for k, vals in sigs.items():
            mu = float(np.mean(vals))
            t_st = mu / (float(np.std(vals, ddof=1)) / np.sqrt(max(len(vals), 1)) + 1e-9)
            sig_rows.append({"Dataset": dname, "Signal": k, "Mean_15d_RankIC": mu, "t_stat": t_st, "N_periods": len(vals)})
    pd.DataFrame(sig_rows).to_csv(P6_DIR / "alpha_signal_analysis.csv", index=False)

    # Phase C-G: EXP-11A/B/C/D vs EW-1x
    comp_rows, dom_rows = [], []
    for dname, panel, rng in datasets:
        df_ew = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), lambda _o, env: ("w", np.ones(env.N) / env.N))
        m_ew = evaluate_metrics(df_ew)
        eq_ew = df_ew["equity"].values.astype(float)
        r_ew = np.diff(eq_ew) / np.maximum(eq_ew[:-1], 1e-12)
        comp_rows.append({"Dataset": dname, "Model": "EW-1x", **m_ew})

        for mname, mode in [("EXP-11A", "11A"), ("EXP-11B", "11B"), ("EXP-11C", "11C"), ("EXP-11D", "11D")]:
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), make_exp11_policy(models, panel, fcfg, mode=mode))
            m = evaluate_metrics(df)
            eq = df["equity"].values.astype(float)
            r = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
            ci_lo, ci_hi = block_bootstrap_ci(r - r_ew, block_len=10, n_boot=500, seed=42)
            _, p_nw = newey_west_t(r - r_ew, lags=5)
            comp_rows.append({"Dataset": dname, "Model": mname, **m, "Boot95CI": f"[{ci_lo:+.1f}%, {ci_hi:+.1f}%]", "NW_p": p_nw})
            beats = [
                m["ann_return"] > m_ew["ann_return"], m["sharpe"] > m_ew["sharpe"],
                m["sortino"] > m_ew["sortino"], m["ann_vol"] < m_ew["ann_vol"],
                m["max_drawdown"] > m_ew["max_drawdown"], m["calmar"] > m_ew["calmar"],
                m["cvar5_daily"] > m_ew["cvar5_daily"], m["avg_turnover"] < m_ew["avg_turnover"],
            ]
            dom_rows.append({"Dataset": dname, "Model": mname, "Beaten_of_8": sum(beats)})

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(P6_DIR / "exp11_comparison.csv", index=False)
    dom_df = pd.DataFrame(dom_rows)
    dom_df.to_csv(P6_DIR / "benchmark_dominance.csv", index=False)

    t1 = Table(title="PHASE 6: EXP-11A/B/C/D vs EW-1x (REALISTIC 1x)", box=box.ROUNDED, header_style="bold cyan")
    for c in ["Dataset", "Model", "AnnRet%", "Sharpe", "MaxDD%", "Calmar", "Turn", "Calls"]:
        t1.add_column(c, justify="right" if c not in ("Dataset", "Model") else "left")
    for _, r in comp_df.iterrows():
        st = "bold green" if r["Model"] == "EXP-11C" else ("bold yellow" if r["Model"] == "EW-1x" else "white")
        t1.add_row(r["Dataset"], r["Model"], f"{r['ann_return']*100:.2f}%", f"{r['sharpe']:.3f}", f"{r['max_drawdown']*100:.2f}%", f"{r['calmar']:.3f}", f"{r['avg_turnover']:.3f}", str(int(r["margin_calls"])), style=st)
    console.print(t1)
    console.print(dom_df.to_string(index=False))
    console.print(f"[green]✓ Phase 6 complete in {time.time() - t0:.1f}s[/green]")


if __name__ == "__main__":
    main()
