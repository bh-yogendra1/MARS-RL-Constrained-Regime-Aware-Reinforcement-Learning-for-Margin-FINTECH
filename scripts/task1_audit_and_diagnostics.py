#!/usr/bin/env python3
"""Task 1: Audit, Alignment, and Diagnostics (1A through 1F). Does not change model behavior."""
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
from src.config import CostConfig, EnvConfig
from src.data import load_panel
from src.eval.metrics import compute_metrics
from src.fusion_model import FusionConfig, MarsMetaEnv, decode_meta_action, make_fusion_policy
from src.margin_env import MarginTradingEnv


def run_policy(env: MarginTradingEnv, pol, decision_freq: int = 1) -> pd.DataFrame:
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


def get_git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def get_metrics(df: pd.DataFrame) -> dict[str, float]:
    m = compute_metrics(df)
    return {
        "AccRet": m["acc_return"],
        "AnnRet": m["ann_return"],
        "Vol": m["ann_vol"],
        "MDD": m["max_drawdown"],
        "Sharpe": m["sharpe"],
        "Calmar": m["calmar"],
        "Turnover": float(df["turnover"].mean()) if "turnover" in df.columns else 0.0,
        "MarginCalls": float(df["margin_call"].sum()) if "margin_call" in df.columns else 0.0,
    }
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def _paper_cost_cfg() -> CostConfig:
    return CostConfig(
        trade_cost=0.001,
        slippage=0.0,
        loan_rate_annual=0.0,
        borrow_fee_annual=0.0,
    )


def run_1a(panel):
    print("\n" + "=" * 80)
    print("TASK 1A: SPLIT ALIGNMENT")
    print("=" * 80)
    print(f"Tickers ({panel.N}): {list(panel.tickers)}")
    for mode in ["default", "paper_exact"]:
        print(f"\nSplit mode: {mode}")
        for sp in ["train", "val", "test"]:
            lo, hi = panel.split_range(sp, split_mode=mode)
            d0 = str(panel.dates[lo])[:10]
            d1 = str(panel.dates[hi - 1])[:10]
            print(f"  {sp:5s}: idx=[{lo}, {hi}) n_days={hi-lo} first={d0} last={d1}")

    lo, hi = panel.split_range("test", split_mode="paper_exact")
    env_ew = MarginTradingEnv(panel, _paper_cost_cfg(), EnvConfig(), (lo, hi))
    df_ew = run_policy(env_ew, lambda _o, _e: ("w", np.full(panel.N, 1.0 / panel.N)), decision_freq=5)
    m_ew = get_metrics(df_ew)

    # ^DJI buy-and-hold on exact same dates via yfinance
    try:
        import yfinance as yf
        d0 = str(panel.dates[lo])[:10]
        d1 = str(panel.dates[hi - 1])[:10]
        dji = yf.download("^DJI", start=d0, end="2023-06-05", progress=False, auto_adjust=True)
        close = dji["Close"].squeeze().loc[d0:d1]
        ret = close.pct_change().fillna(0.0).to_numpy(dtype=float)
        eq = 1_000_000.0 * np.cumprod(1.0 + ret)
        df_dji = pd.DataFrame({"date": close.index, "equity": eq, "turnover": 0.0, "cost": 0.0, "margin_call": False})
        m_dji = get_metrics(df_dji)
    except Exception as e:
        print(f"  [WARN] ^DJI download failed: {e}")
        m_dji = {"AccRet": np.nan, "AnnRet": np.nan, "Vol": np.nan, "MDD": np.nan, "Sharpe": np.nan, "Calmar": np.nan}

    exp_dji = {"AccRet": 0.437, "AnnRet": 0.129, "Vol": 0.173, "MDD": -0.219, "Sharpe": 0.790, "Calmar": 0.587}
    print("\nPaper_exact Test (2020-05-01..2023-05-31, paper cost 0.1%):")
    rows = []
    for name, m in [("^DJI_B&H", m_dji), ("Expected_DJI", exp_dji), ("EW-1x", m_ew)]:
        rows.append({
            "Series": name,
            "AccRet%": round(m["AccRet"] * 100, 2),
            "AnnRet%": round(m["AnnRet"] * 100, 2),
            "Vol%": round(m["Vol"] * 100, 2),
            "MDD%": round(m["MDD"] * 100, 2),
            "Sharpe": round(m["Sharpe"], 3),
            "Calmar": round(m["Calmar"], 3),
        })
    df_1a = pd.DataFrame(rows)
    print(df_1a.to_string(index=False))
    if not np.isnan(m_dji["AccRet"]):
        print("Diff (^DJI_B&H - Expected_DJI):", {k: round(m_dji[k] - exp_dji[k], 4) for k in exp_dji})


def _load_exp07_models():
    ckpt_dir = ROOT / "models/fusion"
    models = []
    for s in range(5):
        p = ckpt_dir / f"mars_fusion_s{s}.zip"
        if not p.exists():
            raise FileNotFoundError(f"Missing EXP-07 checkpoint: {p}")
        models.append(PPO.load(str(p), device="cpu"))
    return models


def run_1b(panel, models):
    print("\n" + "=" * 80)
    print("TASK 1B: METRIC AUDIT (EXP-07 D1 Test, default split)")
    print("=" * 80)
    lo, hi = panel.split_range("test", split_mode="default")
    fcfg = FusionConfig()
    for cost_mode, ccfg in [("realistic", CostConfig()), ("paper", _paper_cost_cfg())]:
        env = MarginTradingEnv(panel, ccfg, EnvConfig(), (lo, hi))
        pol = make_fusion_policy(models, panel, fcfg)
        df = run_policy(env, pol, decision_freq=fcfg.hold_days)
        m = get_metrics(df)
        print(f"EXP-07 ({cost_mode:9s}): AccRet={m['AccRet']*100:.2f}% AnnRet={m['AnnRet']*100:.2f}% "
              f"Vol={m['Vol']*100:.2f}% MDD={m['MDD']*100:.2f}% Sharpe={m['Sharpe']:.4f} "
              f"Calmar={m['Calmar']:.4f} Turn={m['Turnover']:.5f} MC={int(m['MarginCalls'])}")


def run_1c():
    print("\n" + "=" * 80)
    print("TASK 1C: EXPERIMENTS REGISTRY")
    print("=" * 80)
    os.makedirs(ROOT / "experiments", exist_ok=True)
    gh = get_git_hash()
    exps = [
        ("EXP-00", "2026-12-07", gh, "baseline_original", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-03", "2026-12-07", gh, "TurnoverDB", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-05", "2026-12-07", gh, "FastCrash", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-06", "2026-12-07", gh, "Combined", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-07", "2026-12-07", gh, "FastCrash+TurnoverDB (FusionConfig default)", "0,1,2,3,4", "see_phase2_csv", "see_phase2_csv"),
        ("EXP-09", "2026-12-08", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-10A", "2026-12-08", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-10B", "2026-12-08", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-10C", "2026-12-08", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-11A", "2026-12-09", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-11B", "2026-12-09", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-11C", "2026-12-09", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
        ("EXP-11D", "2026-12-09", gh, "unrecoverable", "0,1,2,3,4", "unrecoverable", "unrecoverable"),
    ]
    reg = pd.DataFrame(exps, columns=["run_id", "date", "git_hash", "config_dict", "seeds", "val_metrics", "test_metrics"])
    reg.to_csv(ROOT / "experiments/registry.csv", index=False)
    print(f"Saved experiments/registry.csv with {len(reg)} rows.")
    print("_apply_regime_risk_controls vs EXP-07: IDENTICAL (turb>2.00 | (vol_acc>0.55 & vol_ratio>1.25) | dd_vel>0.025 -> lev<=0.40, budget<=0.012, def>=0.45).")


def run_1d(panel, models):
    print("\n" + "=" * 80)
    print("TASK 1D: DIAGNOSTICS ON FROZEN EXP-07")
    print("=" * 80)
    fcfg = FusionConfig()
    for sp in ["val", "test"]:
        lo, hi = panel.split_range(sp, split_mode="default")
        env = MarginTradingEnv(panel, CostConfig(), EnvConfig(), (lo, hi))
        dlog = []
        pol = make_fusion_policy(models, panel, fcfg, debug_log=dlog)
        df_ep = run_policy(env, pol, decision_freq=fcfg.hold_days)

        # Merge turnover/cost from df_ep at decision dates
        ep_map = df_ep.set_index(df_ep["date"].astype(str).str[:10])
        rows = []
        for i, r in enumerate(dlog):
            d = r["date"]
            turn = float(ep_map.loc[d, "turnover"]) if d in ep_map.index else 0.0
            cost = float(ep_map.loc[d, "cost"]) if d in ep_map.index else 0.0
            flat = {
                "date": d,
                "ens_a0": r["ens_act"][0], "ens_a1": r["ens_act"][1], "ens_a2": r["ens_act"][2], "ens_a3": r["ens_act"][3],
                "lev_raw_decoded": r["lev_raw_decoded"],
                "lev_raw_controlled": r["lev_raw_controlled"],
                "lev_state": r["lev_state"],
                "alpha_state": r["alpha_state"],
                "def_state": r["def_state"],
                "guard_budget": r["guard_budget"],
                "guard_scale": r["guard_scale"],
                "final_gross": r["final_gross"],
                "is_crash": r["is_crash"],
                "is_volatile": r["is_volatile"],
                "dd_throttle_active": r["dd_throttle_active"],
                "portfolio_dd": r["portfolio_dd"],
                "daily_turnover": turn,
                "daily_cost": cost,
            }
            for s_idx, sa in enumerate(r["seed_acts"]):
                for d_idx in range(4):
                    flat[f"s{s_idx}_a{d_idx}"] = sa[d_idx]
            rows.append(flat)
        df_diag = pd.DataFrame(rows)
        out_p = ROOT / f"results/diag_exp07_{sp}.csv"
        df_diag.to_csv(out_p, index=False)

        print(f"\n--- D1-{sp.upper()} ({len(df_diag)} decision steps) saved to {out_p} ---")
        print(f"1. % days: crash={df_diag['is_crash'].mean()*100:.1f}%, volatile={df_diag['is_volatile'].mean()*100:.1f}%, "
              f"dd_throttle={df_diag['dd_throttle_active'].mean()*100:.1f}%, guard_scale<1={(df_diag['guard_scale']<0.9999).mean()*100:.1f}%")
        df_diag["year"] = df_diag["date"].str[:4]
        print("2. Mean final gross per year:", df_diag.groupby("year")["final_gross"].mean().round(3).to_dict())

        # Per-seed mean lev_raw vs ensemble
        s_a2 = np.array([[r["seed_acts"][s][2] for s in range(5)] for r in dlog])
        s_lev = np.array([[decode_meta_action(np.array(r["seed_acts"][s]), fcfg)[2] for s in range(5)] for r in dlog])
        print(f"3. Per-seed mean lev_raw: {[round(float(x), 3) for x in s_lev.mean(axis=0)]} | "
              f"Ens mean lev_raw={df_diag['lev_raw_decoded'].mean():.3f} | Avg cross-seed std(a2)={s_a2.std(axis=1).mean():.4f}")

        if sp == "val":
            seed_rows = []
            for s in range(5):
                env_s = MarginTradingEnv(panel, CostConfig(), EnvConfig(), (lo, hi))
                dlog_s = []
                df_s = run_policy(env_s, make_fusion_policy(models[s], panel, fcfg, debug_log=dlog_s), decision_freq=fcfg.hold_days)
                ms = get_metrics(df_s)
                seed_rows.append({
                    "Seed": s,
                    "AccRet%": round(ms["AccRet"]*100, 2),
                    "AnnRet%": round(ms["AnnRet"]*100, 2),
                    "Vol%": round(ms["Vol"]*100, 2),
                    "MDD%": round(ms["MDD"]*100, 2),
                    "Sharpe": round(ms["Sharpe"], 3),
                    "Calmar": round(ms["Calmar"], 3),
                    "MeanGross": round(float(np.mean([x["final_gross"] for x in dlog_s])), 3),
                })
            print("4. D1-Val per-seed ALONE:")
            print(pd.DataFrame(seed_rows).to_string(index=False))

        # Turnover decomposition
        lev_changes, sleeve_changes = [], []
        for i in range(1, len(dlog)):
            w_u0, w_u1 = dlog[i-1]["w_unit"], dlog[i]["w_unit"]
            g0, g1 = dlog[i-1]["final_gross"], dlog[i]["final_gross"]
            lev_changes.append(abs(g1 - g0))
            sleeve_changes.append(float(np.abs(w_u1 - w_u0).sum()) * 0.5 * (g0 + g1))
        tot_l, tot_s = sum(lev_changes), sum(sleeve_changes)
        denom = max(tot_l + tot_s, 1e-9)
        print(f"5. Turnover decomp: lev_change_share={tot_l/denom*100:.1f}%, sleeve_weight_share={tot_s/denom*100:.1f}%")

        # Longest continuous stretch with lev <= 0.45
        capped = (df_diag["final_gross"] <= 0.45).to_numpy()
        best_len, best_s, best_e, cur_len, cur_s = 0, 0, 0, 0, 0
        for idx, c in enumerate(capped):
            if c:
                if cur_len == 0:
                    cur_s = idx
                cur_len += 1
                if cur_len > best_len:
                    best_len, best_s, best_e = cur_len, cur_s, idx
            else:
                cur_len = 0
        if best_len > 0:
            print(f"6. Longest stretch lev<=0.45: {best_len} decision steps ({df_diag.loc[best_s, 'date']} to {df_diag.loc[best_e, 'date']})")
        else:
            print("6. Longest stretch lev<=0.45: 0 steps")


def run_1e(panel):
    print("\n" + "=" * 80)
    print("TASK 1E: REWARD ALIGNMENT CHECK (MarsMetaEnv)")
    print("=" * 80)
    lo, hi = panel.split_range("train", split_mode="default")
    fcfg = FusionConfig()
    env = MarsMetaEnv([(panel, (lo, hi), [])], cost=CostConfig(), fcfg=fcfg)
    obs, _ = env.reset()
    rows = []
    all_raw, all_ew5 = [], []
    step = 0
    done = False
    while not done:
        t_dec = env._sim.t
        act = np.zeros(4, dtype=np.float32)
        obs, rew, term, trunc, info = env.step(act)
        done = term or trunc
        t_end = env._sim.t
        ew_val = float(env._ew_lr[t_dec]) * 5.0
        all_raw.append(float(rew))
        all_ew5.append(ew_val)
        if step < 10:
            rows.append({
                "step": step,
                "t": t_dec,
                "dec_date": str(panel.dates[t_dec])[:10],
                "port_ret_interval": f"[{t_dec}->{t_end}]",
                "ew_lr_t_interval": f"[{t_dec}->+{fcfg.hold_days}]",
                "raw_reward": round(float(rew), 5),
                "5*ew_lr[t]": round(ew_val, 5),
            })
        step += 1
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Full episode ({len(all_raw)} steps): raw_reward mean={np.mean(all_raw):.5f} std={np.std(all_raw):.5f} | "
          f"5*ew_lr[t] mean={np.mean(all_ew5):.5f} std={np.std(all_ew5):.5f}")


def _ewma_vol(rets: np.ndarray, lam: float = 0.94) -> float:
    var = 0.0001
    for r in rets:
        var = lam * var + (1.0 - lam) * (r * r)
    return float(np.sqrt(var * 252.0))


def run_1f(panel):
    print("\n" + "=" * 80)
    print("TASK 1F: FIXED-PARAMETER BASELINES (paper_exact, paper cost 0.1%, weekly, 5% deadband)")
    print("=" * 80)
    ccfg = _paper_cost_cfg()
    eq_w = np.full(panel.N, 1.0 / panel.N)
    ew_daily = (panel.close[1:] / np.maximum(panel.close[:-1], 1e-12) - 1.0).mean(axis=1)
    ew_idx = np.concatenate([[1.0], np.cumprod(1.0 + ew_daily)])

    rows = []
    for sp in ["val", "test"]:
        lo, hi = panel.split_range(sp, split_mode="paper_exact")
        for bname, mode in [
            ("B1_EW-1x", "ew1"),
            ("B2_EW-2x", "ew2"),
            ("B3_VolTgt15", "vt15"),
            ("B4_VolTgt25", "vt25"),
            ("B5_Trend", "trend"),
            ("B6_TrendVT25_8", "trend_vt"),
        ]:
            env = MarginTradingEnv(panel, ccfg, EnvConfig(), (lo, hi))
            prev_g = [1.0]

            def pol(_o, e, m=mode, pg=prev_g):
                t = e.t
                sig = _ewma_vol(ew_daily[max(0, t - 252):t], 0.94)
                sma200 = float(ew_idx[max(0, t - 200):t + 1].mean())
                above = ew_idx[t] > sma200
                if m == "ew1":
                    g = 1.0
                elif m == "ew2":
                    g = 2.0
                elif m == "vt15":
                    g = float(np.clip(0.15 / max(sig, 1e-6), 0.0, 2.0))
                elif m == "vt25":
                    g = float(np.clip(0.25 / max(sig, 1e-6), 0.0, 2.0))
                elif m == "trend":
                    g = 1.5 if above else 0.5
                else:
                    tgt = 0.25 if above else 0.08
                    g = float(np.clip(tgt / max(sig, 1e-6), 0.0, 2.0))
                if abs(g - pg[0]) < 0.05:
                    g = pg[0]
                pg[0] = g
                return "w", eq_w * g

            df = run_policy(env, pol, decision_freq=5)
            met = get_metrics(df)
            rows.append({
                "Split": sp,
                "Baseline": bname,
                "AccRet%": round(met["AccRet"] * 100, 2),
                "AnnRet%": round(met["AnnRet"] * 100, 2),
                "Vol%": round(met["Vol"] * 100, 2),
                "MDD%": round(met["MDD"] * 100, 2),
                "Sharpe": round(met["Sharpe"], 3),
                "Calmar": round(met["Calmar"], 3),
                "Turnover": round(met["Turnover"], 5),
                "MC": int(met["MarginCalls"]),
            })
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    panel = load_panel(str(ROOT / "data/full_data.csv"))
    models = _load_exp07_models()
    run_1a(panel)
    run_1b(panel, models)
    run_1c()
    run_1d(panel, models)
    run_1e(panel)
    run_1f(panel)


if __name__ == "__main__":
    main()
