"""Phase A: Factor & EW Attribution Regression + Fair Non-RL Baselines + Twin Crash Comparison."""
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
from src.twin import DigitalTwin

console = Console(width=180)


def pol_ew(lev: float):
    return lambda _o, env: ("w", (np.ones(env.N) / env.N) * lev)


def pol_risk_parity(panel):
    def pol(_o, env):
        vol = np.sqrt(np.maximum(np.diag(panel.cov[env.t]), 1e-10)) * np.sqrt(252)
        w = 1.0 / np.clip(vol, 0.08, 1.50)
        return "w", w / w.sum()
    return pol


def pol_vol_managed(panel, sigma_star: float = 0.18, lmax: float = 2.0):
    def pol(_o, env):
        mvol = max(float(panel.mkt_vol[env.t]), 0.06)
        lev = float(np.clip(sigma_star / mvol, 0.0, lmax))
        return "w", (np.ones(env.N) / env.N) * lev
    return pol


def _ew_above_ma200(panel) -> np.ndarray:
    c = panel.close
    ew_ret = np.mean(c[1:] / np.maximum(c[:-1], 1e-8) - 1.0, axis=1)
    idx = np.ones(panel.T, dtype=np.float64)
    idx[1:] = np.cumprod(1.0 + ew_ret)
    ma200 = pd.Series(idx).rolling(200, min_periods=50).mean().values
    return idx >= ma200


def pol_trend_200(panel):
    above = _ew_above_ma200(panel)
    def pol(_o, env):
        lev = 1.0 if above[env.t] else 0.0
        return "w", (np.ones(env.N) / env.N) * lev
    return pol


def pol_vol_trend(panel, sigma_star: float = 0.18, lmax: float = 2.0):
    above = _ew_above_ma200(panel)
    def pol(_o, env):
        if not above[env.t]:
            return "w", np.zeros(env.N)
        mvol = max(float(panel.mkt_vol[env.t]), 0.06)
        lev = float(np.clip(sigma_star / mvol, 0.0, lmax))
        return "w", (np.ones(env.N) / env.N) * lev
    return pol


def main():
    p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
    d1_df = pd.read_csv(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv")
    d1_df["date"] = pd.to_datetime(d1_df["date"])
    hi1 = d1_df.pivot(index="date", columns="tic", values="high").sort_index()[p1.tickers].values
    lo1 = d1_df.pivot(index="date", columns="tic", values="low").sort_index()[p1.tickers].values

    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
    d3_s = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))

    ff = pd.read_csv(ROOT / "data/mega/raw/fama_french_5f_mom_daily.csv")
    ff["date"] = pd.to_datetime(ff.iloc[:, 0])
    ff = ff.set_index("date")
    for col in ff.columns:
        if ff[col].abs().max() > 0.5:
            ff[col] = ff[col] / 100.0

    ckpts = sorted((ROOT / "models/fusion").glob("mars_fusion_s*.zip"))
    models = [PPO.load(str(c), device="cpu") for c in ckpts]
    fcfg = FusionConfig()
    c_paper = CostConfig(slippage=0.0, borrow_fee_annual=0.0, loan_rate_annual=0.0)
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")

    datasets = [
        ("D1 Test", p1, p1.split_range("test")),
        ("D2 Test", p2, p2.split_range("test")),
        ("D3 Live", p3, (d3_s, p3.T)),
    ]

    # 1. Baselines vs MARS-Fusion (Real 1x & Paper 0.1%)
    rows = []
    daily_series = {}
    for cname, cost in [("Real1x", c_real), ("Paper0.1%", c_paper)]:
        for dname, panel, rng in datasets:
            strats = [
                ("EW-1x", pol_ew(1.0)),
                ("EW-2x", pol_ew(2.0)),
                ("VolManaged(16%)", pol_vol_managed(panel, 0.16)),
                ("VolManaged(18%)", pol_vol_managed(panel, 0.18)),
                ("Trend-200d", pol_trend_200(panel)),
                ("Vol(18%)+Trend200", pol_vol_trend(panel, 0.18)),
                ("RiskParity(1/Vol)", pol_risk_parity(panel)),
                ("MARS-Fusion(5s)", make_fusion_policy(models, panel, fcfg)),
            ]
            for sname, pol in strats:
                df = run_episode(MarginTradingEnv(panel, cost, eval_cfg, rng), pol)
                m = evaluate_metrics(df)
                eq = df["equity"].values.astype(float)
                r = np.diff(eq) / np.maximum(eq[:-1], 1e-12)
                dts = pd.to_datetime(panel.dates[rng[0] + 1 : rng[0] + 1 + len(r)])
                daily_series[(cname, dname, sname)] = pd.Series(r, index=dts)
                rows.append({
                    "Cost": cname, "Dataset": dname, "Model": sname,
                    "AnnRet%": f"{m['ann_return']*100:.2f}%",
                    "Vol%": f"{m['ann_vol']*100:.2f}%",
                    "Sharpe": f"{m['sharpe']:.3f}",
                    "Sortino": f"{m['sortino']:.3f}",
                    "MaxDD%": f"{m['max_drawdown']*100:.2f}%",
                    "Calmar": f"{m['calmar']:.3f}",
                    "CVaR5%": f"{m['cvar5_daily']*100:.2f}%",
                    "Turn": f"{m['avg_turnover']:.3f}",
                    "Calls": str(int(m["margin_calls"])),
                })

    t_b = Table(title="PHASE A: FAIR NON-RL BASELINES vs MARS-FUSION (REALISTIC 1x)", box=box.ROUNDED, header_style="bold cyan")
    for c in ["Dataset","Model","AnnRet%","Vol%","Sharpe","Sortino","MaxDD%","Calmar","CVaR5%","Turn","Calls"]:
        t_b.add_column(c, justify="right" if c not in ("Dataset","Model") else "left")
    for r in rows:
        if r["Cost"] != "Real1x":
            continue
        st = "bold green" if "MARS-Fusion" in r["Model"] else ("bold yellow" if "Vol(18%)+Trend200" in r["Model"] else "white")
        t_b.add_row(*[r[k] for k in ["Dataset","Model","AnnRet%","Vol%","Sharpe","Sortino","MaxDD%","Calmar","CVaR5%","Turn","Calls"]], style=st)
    console.print(t_b)

    def _ols(y_vec: np.ndarray, X_mat: np.ndarray):
        X_c = np.column_stack([np.ones(len(y_vec)), X_mat])
        beta, *_ = np.linalg.lstsq(X_c, y_vec, rcond=None)
        resid = y_vec - X_c @ beta
        n, k = X_c.shape
        s2 = float(resid @ resid) / max(n - k, 1)
        cov_b = s2 * np.linalg.pinv(X_c.T @ X_c)
        se = np.sqrt(np.maximum(np.diag(cov_b), 1e-18))
        t_vals = beta / se
        r2 = 1.0 - float(resid @ resid) / max(float(np.sum((y_vec - y_vec.mean()) ** 2)), 1e-18)
        return beta, t_vals, r2

    # 2. Attribution Regression (EW & Fama-French 5F + Mom)
    attr_rows = []
    for dname, _, _ in datasets:
        r_fus = daily_series[("Real1x", dname, "MARS-Fusion(5s)")]
        r_ew = daily_series[("Real1x", dname, "EW-1x")]
        params_ew, t_ew, r2_ew = _ols(r_fus.values, r_ew.values[:, None])
        alpha_ann = params_ew[0] * 252 * 100
        beta_ew = params_ew[1]
        ir_ew = (r_fus - r_ew).mean() / ((r_fus - r_ew).std() + 1e-12) * np.sqrt(252)

        # FF5 + Mom overlap
        common = r_fus.index.intersection(ff.index)
        if len(common) > 60:
            y_ff = r_fus.loc[common] - ff.loc[common, "RF"] if "RF" in ff.columns else r_fus.loc[common]
            fcols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"] if c in ff.columns]
            params_ff, t_ff_v, ff_r2 = _ols(y_ff.values, ff.loc[common, fcols].values)
            ff_alpha = params_ff[0] * 252 * 100
            ff_t = t_ff_v[0]
            ff_mkt_b = params_ff[1]
        else:
            ff_alpha, ff_t, ff_mkt_b, ff_r2 = np.nan, np.nan, np.nan, np.nan

        attr_rows.append({
            "Dataset": dname,
            "EW Beta": f"{beta_ew:.3f}",
            "EW Alpha/yr": f"{alpha_ann:+.2f}% (t={t_ew[0]:.2f})",
            "EW R2": f"{r2_ew:.3f}",
            "InfoRatio": f"{ir_ew:+.3f}",
            "FF6 MktBeta": f"{ff_mkt_b:.3f}" if not np.isnan(ff_mkt_b) else "N/A",
            "FF6 Alpha/yr": f"{ff_alpha:+.2f}% (t={ff_t:.2f})" if not np.isnan(ff_alpha) else "N/A",
            "FF6 R2": f"{ff_r2:.3f}" if not np.isnan(ff_r2) else "N/A",
        })

    t_a = Table(title="PHASE A: RETURN ATTRIBUTION REGRESSION (EW & FAMA-FRENCH 5F + MOM)", box=box.ROUNDED, header_style="bold yellow")
    for c in ["Dataset","EW Beta","EW Alpha/yr","EW R2","InfoRatio","FF6 MktBeta","FF6 Alpha/yr","FF6 R2"]:
        t_a.add_column(c, justify="right" if c != "Dataset" else "left")
    for r in attr_rows:
        t_a.add_row(*[r[k] for k in ["Dataset","EW Beta","EW Alpha/yr","EW R2","InfoRatio","FF6 MktBeta","FF6 Alpha/yr","FF6 R2"]])
    console.print(t_a)

    # 3. Twin Crash Comparison (All Baselines + MARS-Fusion across 8 paths)
    dt1 = DigitalTwin(p1, p1.split_range("train"), hi1, lo1)
    twins = [dt1.generate(310, seed=5000 + i, stress=True) for i in range(8)]
    crash_summary = []
    for mname, make_pol in [
        ("EW-1x", lambda tw: pol_ew(1.0)),
        ("EW-2x", lambda tw: pol_ew(2.0)),
        ("VolManaged(18%)", lambda tw: pol_vol_managed(tw, 0.18)),
        ("Trend-200d", lambda tw: pol_trend_200(tw)),
        ("Vol(18%)+Trend200", lambda tw: pol_vol_trend(tw, 0.18)),
        ("RiskParity(1/Vol)", lambda tw: pol_risk_parity(tw)),
        ("MARS-Fusion(5s)", lambda tw: make_fusion_policy(models, tw, fcfg)),
    ]:
        accs, mdds, calls = [], [], []
        for tw in twins:
            df = run_episode(MarginTradingEnv(tw, c_real, eval_cfg, (60, tw.T)), make_pol(tw))
            m = evaluate_metrics(df)
            accs.append(m["acc_return"] * 100)
            mdds.append(m["max_drawdown"] * 100)
            calls.append(int(m["margin_calls"]))
        crash_summary.append({
            "Model": mname,
            "Mean AccRet%": f"{np.mean(accs):+.2f}%",
            "Mean MaxDD%": f"{np.mean(mdds):.2f}%",
            "Worst MaxDD%": f"{np.min(mdds):.2f}%",
            "Total Calls": str(sum(calls)),
        })

    t_c = Table(title="PHASE A: TWIN CRASH STRESS COMPARISON (8 ADVERSARIAL CRASH PATHS, T=310)", box=box.ROUNDED, header_style="bold magenta")
    for c in ["Model","Mean AccRet%","Mean MaxDD%","Worst MaxDD%","Total Calls"]:
        t_c.add_column(c, justify="right" if c != "Model" else "left")
    for r in crash_summary:
        st = "bold green" if "MARS-Fusion" in r["Model"] else "white"
        t_c.add_row(*[r[k] for k in ["Model","Mean AccRet%","Mean MaxDD%","Worst MaxDD%","Total Calls"]], style=st)
    console.print(t_c)

    out_dir = ROOT / "results/fusion"
    pd.DataFrame(rows).to_csv(out_dir / "phase_a_baselines.csv", index=False)
    pd.DataFrame(attr_rows).to_csv(out_dir / "phase_a_attribution.csv", index=False)
    pd.DataFrame(crash_summary).to_csv(out_dir / "phase_a_twin_crash.csv", index=False)


if __name__ == "__main__":
    main()
