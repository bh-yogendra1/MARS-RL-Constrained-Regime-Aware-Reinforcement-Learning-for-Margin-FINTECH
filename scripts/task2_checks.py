#!/usr/bin/env python3
"""Task 2C, 2D, 2E: Data checks, Policy-learning checks, and Reward decomposition."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO
from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.eval.metrics import compute_metrics
from src.fusion_model import (
    FusionConfig,
    MarsMetaEnv,
    _apply_regime_risk_controls,
    _blend_sleeves,
    apply_conformal_guard,
    build_meta_obs,
    compute_core_sat_units,
    decode_meta_action,
    make_fusion_policy,
)
from src.margin_env import MarginTradingEnv
from src.twin import DigitalTwin


def _paper_cost_cfg() -> CostConfig:
    return CostConfig(trade_cost=0.001, slippage=0.0, loan_rate_annual=0.0, borrow_fee_annual=0.0)


def run_policy_full(env: MarginTradingEnv, pol, decision_freq: int = 1) -> pd.DataFrame:
    obs, _ = env.reset(options={"full": True})
    done = False
    step_idx = 0
    last_act = None
    rows = []
    while not done:
        d_str = str(env.p.dates[env.t])[:10]
        if step_idx % decision_freq == 0 or last_act is None:
            last_act = pol(obs, env)
        if isinstance(last_act, tuple) and last_act[0] == "w":
            obs, _, term, trunc, info = env.step_weights(last_act[1])
        else:
            obs, _, term, trunc, info = env.step(last_act)
        info = dict(info)
        info["date"] = d_str
        rows.append(info)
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
    }


def run_2c(panel):
    print("\n" + "=" * 80)
    print("TASK 2C: DATA CHECKS")
    print("=" * 80)
    rets = panel.close[1:] / np.maximum(panel.close[:-1], 1e-12) - 1.0
    worst_rows = []
    for j, tkr in enumerate(panel.tickers):
        idx = int(np.argmin(rets[:, j]))
        w_ret = float(rets[idx, j])
        worst_rows.append({
            "Ticker": tkr,
            "WorstDate": str(panel.dates[idx + 1])[:10],
            "WorstRet%": round(w_ret * 100, 2),
            "Flag<-30%": w_ret < -0.30,
        })
    df_w = pd.DataFrame(worst_rows)
    print("1. Worst single-day return per ticker (flags <-30%):")
    print(df_w.to_string(index=False))

    # 2. ^DJI price-only vs DIA adjusted close vs EW-1x B&H (no rebal) on D1 test
    lo, hi = panel.split_range("test", split_mode="paper_exact")
    d0 = str(panel.dates[lo])[:10]
    d1 = str(panel.dates[hi - 1])[:10]
    import yfinance as yf
    rows = []
    for name, sym in [("^DJI_price_only", "^DJI"), ("DIA_adj_total_ret", "DIA")]:
        df_y = yf.download(sym, start=d0, end="2023-06-05", progress=False, auto_adjust=True)
        close = df_y["Close"].squeeze().loc[d0:d1]
        r = close.pct_change().fillna(0.0).to_numpy(dtype=float)
        eq = 1_000_000.0 * np.cumprod(1.0 + r)
        m = fmt_m(pd.DataFrame({"date": close.index, "equity": eq}))
        rows.append({"Series": name, **m})

    # EW-1x B&H (no rebalancing)
    c_test = panel.close[lo:hi]
    rel = c_test / np.maximum(c_test[0:1], 1e-12)
    eq_bh = 1_000_000.0 * rel.mean(axis=1)
    m_bh = fmt_m(pd.DataFrame({"date": panel.dates[lo:hi], "equity": eq_bh}))
    rows.append({"Series": "EW-1x_BH_no_rebal", **m_bh})
    print("\n2. D1 Test (2020-05-01..2023-05-31) Total-Return vs Price-Only Check:")
    print(pd.DataFrame(rows).to_string(index=False))


def run_2d(panel):
    print("\n" + "=" * 80)
    print("TASK 2D: DID THE POLICY LEARN? (EXP-07, D1-Val, full period)")
    print("=" * 80)
    fcfg = FusionConfig()
    lo, hi = panel.split_range("val", split_mode="default")
    models = [PPO.load(str(ROOT / f"models/fusion/mars_fusion_s{s}.zip"), device="cpu") for s in range(5)]

    # 1. Raw PPO action stats & 2. log_std & 3. correlations
    w_core, w_alpha, w_def, sp_a, sp_d, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(
        panel, fcfg.hold_days, fcfg.top_frac
    )
    stat_rows = []
    corr_rows = []
    seed_metrics = []
    for s, m in enumerate(models):
        dlog = []
        env_s = MarginTradingEnv(panel, CostConfig(), EnvConfig(), (lo, hi))
        df_s = run_policy_full(env_s, make_fusion_policy(m, panel, fcfg, debug_log=dlog), decision_freq=fcfg.hold_days)
        seed_metrics.append({"Policy": f"EXP07_seed{s}", **fmt_m(df_s)})
        acts = np.array([r["seed_acts"][0] for r in dlog])  # (T_dec, 4)
        for d in range(4):
            a_d = acts[:, d]
            stat_rows.append({
                "Seed": s, "Dim": d,
                "Mean": round(float(a_d.mean()), 4),
                "Std": round(float(a_d.std()), 4),
                "Min": round(float(a_d.min()), 4),
                "Max": round(float(a_d.max()), 4),
                "|a|<0.1": round(float((np.abs(a_d) < 0.1).mean()), 3),
            })
        ts = np.array([r["t"] for r in dlog])
        a2 = acts[:, 2]
        vr = panel.mkt[ts, 0] / np.maximum(panel.mkt[ts, 1], 1e-6)
        corr_rows.append({
            "Seed": s,
            "corr(a2,b200)": round(float(np.corrcoef(a2, b200[ts])[0, 1]), 3) if a2.std() > 1e-9 else 0.0,
            "corr(a2,vol_ratio)": round(float(np.corrcoef(a2, vr)[0, 1]), 3) if a2.std() > 1e-9 else 0.0,
            "corr(a2,turb)": round(float(np.corrcoef(a2, turb[ts])[0, 1]), 3) if a2.std() > 1e-9 else 0.0,
            "corr(a2,tr120)": round(float(np.corrcoef(a2, tr120[ts])[0, 1]), 3) if a2.std() > 1e-9 else 0.0,
        })
        log_std = m.policy.log_std.detach().cpu().numpy().round(4).tolist()
        print(f"Seed {s} log_std: {log_std}")

    print("\n1. Raw PPO action stats per seed & dim (D1-Val):")
    print(pd.DataFrame(stat_rows).to_string(index=False))
    print("\n3. Correlation of action dim 2 (leverage) with market features:")
    print(pd.DataFrame(corr_rows).to_string(index=False))

    # Ensemble
    env_ens = MarginTradingEnv(panel, CostConfig(), EnvConfig(), (lo, hi))
    df_ens = run_policy_full(env_ens, make_fusion_policy(models, panel, fcfg), decision_freq=fcfg.hold_days)
    seed_metrics.append({"Policy": "EXP07_Ensemble", **fmt_m(df_ens)})

    # 4. ZERO and ZERO-noguard-nooverride
    def make_zero_policy(use_controls: bool):
        alpha_state, def_state, lev_state, prev_dd = [0.40], [0.05], [1.20], [0.0]
        def pol(_obs, env):
            t = env.t
            dd = max(0.0, 1.0 - env.eq / max(env.peak, 1e-9))
            prev_dd[0] = dd
            act = np.zeros(4, dtype=np.float32)
            alpha_raw, def_raw, lev_raw, guard_budget = decode_meta_action(act, fcfg)
            if use_controls:
                alpha_raw, def_raw, lev_raw, guard_budget = _apply_regime_risk_controls(
                    alpha_raw, def_raw, lev_raw, guard_budget, panel, t, dd, float(turb[t]), float(vol_acc[t]), fcfg
                )
            alpha_state[0] = (1.0 - fcfg.mix_ema) * alpha_state[0] + fcfg.mix_ema * alpha_raw
            def_state[0] = (1.0 - fcfg.mix_ema) * def_state[0] + fcfg.mix_ema * def_raw
            eta_lev = fcfg.lev_ema_down if lev_raw < lev_state[0] else fcfg.lev_ema_up
            lev_state[0] = (1.0 - eta_lev) * lev_state[0] + eta_lev * lev_raw
            w_unit = _blend_sleeves(w_core[t], w_alpha[t], w_def[t], alpha_state[0], def_state[0])
            w_target = w_unit * lev_state[0]
            w_final = apply_conformal_guard(w_target, panel, t, guard_budget) if use_controls else w_target
            return "w", w_final
        return pol

    for zname, uctrl in [("ZERO", True), ("ZERO-noguard-nooverride", False)]:
        env_z = MarginTradingEnv(panel, CostConfig(), EnvConfig(), (lo, hi))
        df_z = run_policy_full(env_z, make_zero_policy(uctrl), decision_freq=fcfg.hold_days)
        seed_metrics.append({"Policy": zname, **fmt_m(df_z)})

    print("\n4. D1-Val Comparison: EXP-07 Seeds & Ensemble vs ZERO Policies:")
    print(pd.DataFrame(seed_metrics).to_string(index=False))


def run_2e(panel):
    print("\n" + "=" * 80)
    print("TASK 2E: REWARD DECOMPOSITION (3 Training Episodes)")
    print("=" * 80)
    fcfg = FusionConfig()
    # Find indices for 2013-2014 and 2015-2016
    i13 = int(np.searchsorted(panel.dates, np.datetime64("2013-01-02"), side="left"))
    i14 = int(np.searchsorted(panel.dates, np.datetime64("2014-12-31"), side="right"))
    i15 = int(np.searchsorted(panel.dates, np.datetime64("2015-01-02"), side="left"))
    i16 = int(np.searchsorted(panel.dates, np.datetime64("2016-12-30"), side="right"))
    lo_tr, hi_tr = panel.split_range("train", split_mode="default")
    twin_p = DigitalTwin(panel, (lo_tr, hi_tr), panel.close * 1.005, panel.close * 0.995).generate(T=564, seed=0, stress=True)

    episodes = [
        ("Bull_2013_2014", panel, (i13, i14)),
        ("Sideways_2015_2016", panel, (i15, i16)),
        ("Twin_Crash_0", twin_p, (60, min(twin_p.T, 564))),
    ]
    rows = []
    for ename, p_ep, (lo, hi) in episodes:
        env = MarsMetaEnv([(p_ep, (lo, hi), [])], cost=CostConfig(), fcfg=fcfg)
        obs, _ = env.reset()
        done = False
        tot_rews = []
        while not done:
            obs, r, term, trunc, _ = env.step(np.zeros(4, dtype=np.float32))
            tot_rews.append(float(r))
            done = term or trunc
        arr = np.array(tot_rews)
        rows.append({
            "Episode": ename,
            "Steps": len(arr),
            "MeanRew": round(float(arr.mean()), 4),
            "StdRew": round(float(arr.std()), 4),
            "NegSteps%": round(float((arr < 0).mean() * 100), 1),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("Note: MarsMetaEnv returns total scalar reward per step; mu_margin=0.0, mu_dd=0.0 at init (dual ascent state not saved in checkpoint).")


def main():
    panel = load_panel(str(ROOT / "data/full_data.csv"))
    run_2c(panel)
    run_2d(panel)
    run_2e(panel)


if __name__ == "__main__":
    main()
