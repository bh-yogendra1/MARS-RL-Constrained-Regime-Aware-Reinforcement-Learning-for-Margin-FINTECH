#!/usr/bin/env python3
"""Task 4 Part A: Missing Task 3 checks (v2, kappa=0.1, both operating points, D1-Val & D2-Val)."""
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
    apply_conformal_guard,
    compute_core_sat_units,
    make_fusion_policy,
    v2_build_obs,
    v2_decode_action,
    v2_operating_params,
    v2_target_weights,
)
from src.margin_env import MarginTradingEnv
from src.twin import DigitalTwin


def _paper_cost() -> CostConfig:
    return CostConfig(trade_cost=0.001, slippage=0.0, loan_rate_annual=0.0, borrow_fee_annual=0.0)


def run_policy_full(env: MarginTradingEnv, pol, decision_freq: int = 5) -> pd.DataFrame:
    obs, _ = env.reset(options={"full": True})
    done = False
    step_idx = 0
    last_act = None
    rows = []
    while not done:
        d_str = str(env.p.dates[env.t])[:10]
        if step_idx % decision_freq == 0 or last_act is None:
            last_act = pol(obs, env)
        obs, _, term, trunc, info = env.step_weights(last_act[1])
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
        "Turn": round(float(df["turnover"].mean()), 5) if "turnover" in df.columns else 0.0,
        "MC": int(df["margin_call"].sum()) if "margin_call" in df.columns else 0,
    }


def make_const_v2_policy(panel, fcfg: FusionConfig, lev_val: float, def_val: float):
    w_core, w_alpha, w_def, *_ = compute_core_sat_units(panel, fcfg.hold_days, fcfg.top_frac)
    guard_budget, _ = v2_operating_params(fcfg)
    w_ew = np.full(panel.N, 1.0 / panel.N, dtype=np.float64)

    def pol(_obs, env):
        t = env.t
        w_target = v2_target_weights(w_ew, w_def[t], lev_val, def_val)
        w_final = apply_conformal_guard(w_target, panel, t, guard_budget)
        return "w", w_final

    return pol


def main():
    p1 = load_panel(str(ROOT / "data/full_data.csv"))
    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))

    rows = []
    health_rows = []
    monthly_rows = []

    for op in ["aggressive", "conservative"]:
        fcfg = FusionConfig(
            v2_mode=True, decision_every=5, core_mode="ew", use_alpha=False,
            hard_overrides=False, operating_point=op, reward_mode="mv_utility", kappa_mv=0.1,
        )
        guard_budget, lev_cap = v2_operating_params(fcfg)
        models = [PPO.load(str(ROOT / f"models/v2_task3/{op}_k0.1_s{s}.zip"), device="cpu") for s in range(3)]

        for dname, pan in [("D1-Val", p1), ("D2-Val", p2)]:
            lo, hi = pan.split_range("val")
            eq_w = np.full(pan.N, 1.0 / pan.N)
            ew_daily = (pan.close[1:] / np.maximum(pan.close[:-1], 1e-12) - 1.0).mean(axis=1)
            ew_idx = np.concatenate([[1.0], np.cumprod(1.0 + ew_daily)])

            for cmode, ccfg in [("realistic", CostConfig()), ("paper", _paper_cost())]:
                # 1. RL Ensemble & seeds
                env_e = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo, hi))
                df_e = run_policy_full(env_e, make_fusion_policy(models, pan, fcfg), decision_freq=5)
                rows.append({"Op": op, "Split": dname, "Cost": cmode, "Policy": "v2-RL_Ens", **fmt_m(df_e)})
                for s in range(3):
                    env_s = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo, hi))
                    df_s = run_policy_full(env_s, make_fusion_policy(models[s], pan, fcfg), decision_freq=5)
                    rows.append({"Op": op, "Split": dname, "Cost": cmode, "Policy": f"v2-RL_s{s}", **fmt_m(df_s)})

                # 2. ZERO-v2, CONST-lev1-def0, CONST-levcap-def0
                for cname, lv, dv in [
                    ("ZERO-v2", lev_cap / 2.0, 0.3),
                    ("CONST-lev1-def0", 1.0, 0.0),
                    ("CONST-levcap-def0", lev_cap, 0.0),
                ]:
                    env_c = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo, hi))
                    df_c = run_policy_full(env_c, make_const_v2_policy(pan, fcfg, lv, dv), decision_freq=5)
                    rows.append({"Op": op, "Split": dname, "Cost": cmode, "Policy": cname, **fmt_m(df_c)})

                # 3. EW-1x, EW-2x, B5_Trend
                for bname, g in [("EW-1x", 1.0), ("EW-2x", 2.0)]:
                    env_b = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo, hi))
                    df_b = run_policy_full(env_b, lambda _o, _e, w=eq_w * g: ("w", w), decision_freq=5)
                    rows.append({"Op": op, "Split": dname, "Cost": cmode, "Policy": bname, **fmt_m(df_b)})

                env_t = MarginTradingEnv(pan, ccfg, EnvConfig(), (lo, hi))
                def pol_trend(_o, e, idx=ew_idx, w=eq_w):
                    t = e.t
                    sma200 = float(idx[max(0, t - 200):t + 1].mean())
                    return "w", w * (1.5 if idx[t] > sma200 else 0.5)
                df_t = run_policy_full(env_t, pol_trend, decision_freq=5)
                rows.append({"Op": op, "Split": dname, "Cost": cmode, "Policy": "B5_Trend", **fmt_m(df_t)})

            # Action health on D1-Val / D2-Val
            _, _, w_def, sp_a, sp_d, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(pan, fcfg.hold_days, fcfg.top_frac)
            for s, m in enumerate(models):
                ts = list(range(lo, hi, 5))
                acts, levs, defs, dts = [], [], [], []
                cur_l, cur_d = 1.0, 0.3
                for t in ts:
                    obs = v2_build_obs(pan, t, cur_l, 0.0, 0.0, float(sp_a[t]), float(sp_d[t]), float(b200[t]), float(tr120[t]), float(turb[t]), float(vol_acc[t]), cur_l, cur_d)
                    act, _ = m.predict(obs, deterministic=True)
                    lv, dv = v2_decode_action(act, fcfg)
                    acts.append(act)
                    levs.append(lv)
                    defs.append(dv)
                    dts.append(str(pan.dates[t])[:7])
                    cur_l, cur_d = lv, dv
                acts = np.asarray(acts)
                levs = np.asarray(levs)
                defs = np.asarray(defs)
                ts_arr = np.asarray(ts)
                vr = pan.mkt[ts_arr, 0] / np.maximum(pan.mkt[ts_arr, 1], 1e-6)
                health_rows.append({
                    "Op": op, "Split": dname, "Seed": s,
                    "lev_mean": round(float(levs.mean()), 3), "lev_std": round(float(levs.std()), 3),
                    "lev_min": round(float(levs.min()), 3), "lev_max": round(float(levs.max()), 3),
                    "def_mean": round(float(defs.mean()), 3), "def_std": round(float(defs.std()), 3),
                    "|a0|<0.1": round(float((np.abs(acts[:, 0]) < 0.1).mean()), 3),
                    "|a1|<0.1": round(float((np.abs(acts[:, 1]) < 0.1).mean()), 3),
                    "corr_b200": round(float(np.corrcoef(levs, b200[ts_arr])[0, 1]), 3) if levs.std() > 1e-9 else 0.0,
                    "corr_vr": round(float(np.corrcoef(levs, vr)[0, 1]), 3) if levs.std() > 1e-9 else 0.0,
                    "corr_turb": round(float(np.corrcoef(levs, turb[ts_arr])[0, 1]), 3) if levs.std() > 1e-9 else 0.0,
                    "corr_tr120": round(float(np.corrcoef(levs, tr120[ts_arr])[0, 1]), 3) if levs.std() > 1e-9 else 0.0,
                })
                df_m = pd.DataFrame({"month": dts, "lev": levs}).groupby("month")["lev"].mean().reset_index()
                df_m["Op"] = op
                df_m["Split"] = dname
                df_m["Seed"] = s
                monthly_rows.append(df_m)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(ROOT / "results/task4_partA_val.csv", index=False)
    df_h = pd.DataFrame(health_rows)
    df_h.to_csv(ROOT / "results/task4_partA_health.csv", index=False)
    pd.concat(monthly_rows, ignore_index=True).to_csv(ROOT / "results/task4_partA_monthly_lev.csv", index=False)

    print("=" * 80)
    print("TASK 4 PART A.1: VAL COMPARISON (kappa=0.1)")
    print("=" * 80)
    print(df_res[df_res["Cost"] == "realistic"].to_string(index=False))

    print("\n" + "=" * 80)
    print("TASK 4 PART A.2: ACTION HEALTH")
    print("=" * 80)
    print(df_h.to_string(index=False))

    # 3. Reward decomposition (historical + twin crash)
    lo_tr, hi_tr = p1.split_range("train")
    twin_p = DigitalTwin(p1, (lo_tr, hi_tr), p1.close * 1.005, p1.close * 0.995).generate(T=564, seed=0, stress=True)
    fcfg_ag = FusionConfig(v2_mode=True, decision_every=5, core_mode="ew", use_alpha=False, hard_overrides=False, operating_point="aggressive", reward_mode="mv_utility", kappa_mv=0.1)
    m0 = PPO.load(str(ROOT / "models/v2_task3/aggressive_k0.1_s0.zip"), device="cpu")
    rew_rows = []
    for ename, pan_e, rng_e in [("Hist_Train", p1, (lo_tr, hi_tr)), ("Twin_Crash_0", twin_p, (60, 564))]:
        env_r = MarsMetaEnv([(pan_e, rng_e, [])], cost=CostConfig(), fcfg=fcfg_ag, twin_prob=0.0, seed=0)
        env_r.lam_dd = 0.5
        obs, _ = env_r.reset()
        done = False
        uks, dds, mgs = [], [], []
        while not done:
            act, _ = m0.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env_r.step(act)
            uks.append(float(info["u_k"]))
            dds.append(float(env_r.lam_dd * info["c_dd"]))
            mgs.append(float(env_r.lam_mg * info["c_mg"]))
            done = term or trunc
        for tname, arr in [("u_k", np.array(uks)), ("lam_dd*c_dd", np.array(dds)), ("lam_mg*c_mg", np.array(mgs))]:
            rew_rows.append({
                "Episode": ename, "Term": tname,
                "Mean": round(float(arr.mean()), 4),
                "Std": round(float(arr.std()), 4),
                "Neg%": round(float((arr < 0).mean() * 100), 1),
            })
    print("\n" + "=" * 80)
    print("TASK 4 PART A.3: REWARD DECOMPOSITION")
    print("=" * 80)
    print(pd.DataFrame(rew_rows).to_string(index=False))

    # 4. Gate check
    print("\n" + "=" * 80)
    print("TASK 4 PART A.4: GATE (RL Ens vs ZERO-v2 & best CONST on Val Sharpe)")
    print("=" * 80)
    for op in ["aggressive", "conservative"]:
        ok = True
        for sp in ["D1-Val", "D2-Val"]:
            sub = df_res[(df_res["Op"] == op) & (df_res["Split"] == sp) & (df_res["Cost"] == "realistic")]
            sh_rl = float(sub[sub["Policy"] == "v2-RL_Ens"]["Sharpe"].iloc[0])
            sh_z = float(sub[sub["Policy"] == "ZERO-v2"]["Sharpe"].iloc[0])
            sh_c = float(sub[sub["Policy"].str.startswith("CONST-")]["Sharpe"].max())
            beat = (sh_rl > sh_z) and (sh_rl > sh_c)
            ok = ok and beat
            print(f"  {op:12s} {sp}: RL_Ens={sh_rl:.3f} vs ZERO-v2={sh_z:.3f}, best_CONST={sh_c:.3f} -> {'PASS' if beat else 'FAIL'}")
        print(f"  OVERALL {op}: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
