"""Phase 1 & Phase 2: Save Immutable Baseline Snapshot + Run Exposure, Turnover, Regime & Crash Diagnostics."""
from __future__ import annotations

import json
import sys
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
    _apply_regime_risk_controls,
    _blend_sleeves,
    apply_conformal_guard,
    build_meta_obs,
    compute_core_sat_units,
    decode_meta_action,
    make_fusion_policy,
)
from src.margin_env import MarginTradingEnv, run_episode
from src.metrics import evaluate_metrics
from src.twin import DigitalTwin

OPT_DIR = ROOT / "results/fusion/optimization"
OPT_DIR.mkdir(parents=True, exist_ok=True)
console = Console(width=180)


def _classify_regime(panel, t: int, turb: float, vol_acc: float) -> str:
    vol20 = max(float(panel.mkt_vol[t]), 1e-4)
    vol60 = max(float(panel.mkt[t, 5]), 0.08)
    vol_ratio = vol20 / vol60
    m_ret20 = float(panel.mkt[t, 2])
    m_ret60 = float(panel.mkt[t, 3])
    if turb > 2.30 or (vol_acc > 0.90 and vol_ratio > 1.45):
        return "Crash"
    if vol20 > 0.25 or vol_ratio > 1.30 or turb > 1.65:
        return "High-Vol"
    if m_ret60 > 0.05 and m_ret20 > 0.0:
        return "Bull"
    if m_ret60 < -0.05 and m_ret20 < 0.0:
        return "Bear"
    return "Sideways"


def trace_diagnostics(models, panel, rng, cost: CostConfig, fcfg: FusionConfig, dataset_name: str):
    """Step-by-step instrumentation of target vs actual exposure, guard intervention, turnover, & regimes."""
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")
    env = MarginTradingEnv(panel, cost, eval_cfg, rng)
    obs, _ = env.reset(options={"full": True})

    w_core, w_alpha, w_def, sp_a, sp_d, b200, tr120, turb, vol_acc, _ = compute_core_sat_units(
        panel, fcfg.hold_days, fcfg.top_frac
    )
    alpha_state, def_state, lev_state, prev_dd = 0.40, 0.05, 1.20, 0.0
    prev_exec_w = np.zeros(panel.N)
    rows = []

    done = False
    while not done:
        t = env.t
        w_cur = env.current_weights()
        gross_cur = float(np.abs(w_cur).sum())
        dd = max(0.0, 1.0 - env.eq / max(env.peak, 1e-9))
        dd_vel = dd - prev_dd
        prev_dd = dd

        meta_obs = build_meta_obs(
            panel, t, gross_cur, dd, dd_vel,
            float(sp_a[t]), float(sp_d[t]), float(b200[t]),
            float(tr120[t]), float(turb[t]), float(vol_acc[t]),
        )
        act = np.mean([m.predict(meta_obs, deterministic=True)[0] for m in models], axis=0)
        a_raw, d_raw, l_raw, b_raw = decode_meta_action(act, fcfg)
        a_adj, d_adj, l_adj, b_adj = _apply_regime_risk_controls(
            a_raw, d_raw, l_raw, b_raw, panel, t, dd, float(turb[t]), float(vol_acc[t]), fcfg
        )

        alpha_state = (1.0 - fcfg.mix_ema) * alpha_state + fcfg.mix_ema * a_adj
        def_state = (1.0 - fcfg.mix_ema) * def_state + fcfg.mix_ema * d_adj
        eta_lev = fcfg.lev_ema_down if l_adj < lev_state else fcfg.lev_ema_up
        lev_state = (1.0 - eta_lev) * lev_state + eta_lev * l_adj

        w_unit = _blend_sleeves(w_core[t], w_alpha[t], w_def[t], alpha_state, def_state)
        w_target = w_unit * lev_state
        w_safe = apply_conformal_guard(w_target, panel, t, b_adj)

        tgt_gross = float(np.abs(w_target).sum())
        safe_gross = float(np.abs(w_safe).sum())
        guard_intervened = int(safe_gross < tgt_gross - 1e-6)
        ctrl_intervened = int(abs(l_adj - l_raw) > 1e-6 or abs(b_adj - b_raw) > 1e-6)

        _, _, term, trunc, info = env.step_weights(w_safe)
        w_exec = info["w_exec"] if info["w_exec"] is not None else np.zeros(panel.N)
        dw = w_exec - prev_exec_w
        buy_turn = float(np.maximum(dw, 0.0).sum())
        sell_turn = float(np.maximum(-dw, 0.0).sum())
        prev_exec_w = w_exec.copy()

        regime = _classify_regime(panel, t, float(turb[t]), float(vol_acc[t]))
        rows.append({
            "dataset": dataset_name,
            "date": str(panel.dates[t]),
            "regime": regime,
            "ppo_raw_lev": l_raw,
            "ctrl_adj_lev": l_adj,
            "target_gross": tgt_gross,
            "safe_gross": safe_gross,
            "actual_gross": float(info["gross"]),
            "actual_net": float(info["net"]),
            "cash_alloc": max(0.0, 1.0 - float(info["gross"])),
            "dd": float(info["dd"]),
            "lr": float(info["lr"]),
            "turnover": float(info["turnover"]),
            "buy_turn": buy_turn,
            "sell_turn": sell_turn,
            "tx_cost": float(info["cost"]),
            "carry_cost": float(info["carry"]),
            "guard_intervened": guard_intervened,
            "ctrl_intervened": ctrl_intervened,
            "margin_call": int(info["margin_call"]),
            "turb": float(turb[t]),
        })
        done = term or trunc

    return pd.DataFrame(rows)


def main():
    p1 = load_panel(str(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"))
    d1_df = pd.read_csv(ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv")
    d1_df["date"] = pd.to_datetime(d1_df["date"])
    hi1 = d1_df.pivot(index="date", columns="tic", values="high").sort_index()[p1.tickers].values
    lo1 = d1_df.pivot(index="date", columns="tic", values="low").sort_index()[p1.tickers].values

    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))
    p3 = load_panel(str(ROOT / "data/top30_realtime_extended.csv"))
    d3_s = int(np.searchsorted(p3.dates, np.datetime64("2023-05-31"), side="left"))

    ckpts = sorted((ROOT / "models/fusion").glob("mars_fusion_s*.zip"))
    models = [PPO.load(str(c), device="cpu") for c in ckpts]
    fcfg = FusionConfig()
    c_real = CostConfig()
    eval_cfg = EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none")

    # Save Phase 1 Baseline Snapshot
    snap = {
        "checkpoints": [c.name for c in ckpts],
        "fusion_config": fcfg.__dict__,
        "cost_config": c_real.__dict__,
    }
    (OPT_DIR / "baseline_snapshot.json").write_text(json.dumps(snap, indent=2))

    # Copy/record baseline_metrics.csv
    base_rows = []
    for dtag, panel, rng, spl in [
        ("D1", p1, p1.split_range("val"), "Val"),
        ("D1", p1, p1.split_range("test"), "Test"),
        ("D2", p2, p2.split_range("train"), "Train"),
        ("D2", p2, p2.split_range("val"), "Val"),
        ("D2", p2, p2.split_range("test"), "Test"),
        ("D3", p3, (d3_s, p3.T), "Live"),
    ]:
        for mtag, pol in [
            ("EW-1x", lambda _o, env: ("w", np.ones(env.N) / env.N)),
            ("MARS-Fusion(5s)", make_fusion_policy(models, panel, fcfg)),
        ]:
            if mtag == "EW-1x" and spl in ("Train", "Val"):
                continue
            df = run_episode(MarginTradingEnv(panel, c_real, eval_cfg, rng), pol)
            m = evaluate_metrics(df)
            base_rows.append({"dataset": dtag, "split": spl, "model": mtag, **m})
    pd.DataFrame(base_rows).to_csv(OPT_DIR / "baseline_metrics.csv", index=False)

    # Phase 2 Diagnostics across D1 Test, D2 Test, D3 Live
    exp_rows, turn_rows, reg_rows = [], [], []
    for dname, panel, rng in [
        ("D1 Test", p1, p1.split_range("test")),
        ("D2 Test", p2, p2.split_range("test")),
        ("D3 Live", p3, (d3_s, p3.T)),
    ]:
        diag = trace_diagnostics(models, panel, rng, c_real, fcfg, dname)

        # Exposure & Regime Diagnostics
        for reg_name in ["Bull", "Sideways", "Bear", "High-Vol", "Crash", "ALL"]:
            sub = diag if reg_name == "ALL" else diag[diag["regime"] == reg_name]
            if len(sub) == 0:
                continue
            eq_sub = np.cumprod(1.0 + sub["lr"].values)
            pk = np.maximum.accumulate(eq_sub)
            mdd_sub = float(np.min((eq_sub - pk) / pk))
            exp_rows.append({
                "dataset": dname,
                "regime": reg_name,
                "days": len(sub),
                "pct_days": len(sub) / len(diag) * 100.0,
                "ppo_raw_lev": sub["ppo_raw_lev"].mean(),
                "target_gross": sub["target_gross"].mean(),
                "actual_gross": sub["actual_gross"].mean(),
                "cash_alloc": sub["cash_alloc"].mean(),
                "guard_int_pct": sub["guard_intervened"].mean() * 100.0,
                "ctrl_int_pct": sub["ctrl_intervened"].mean() * 100.0,
                "ann_ret_pct": sub["lr"].mean() * 252 * 100.0,
                "regime_dd_pct": mdd_sub * 100.0,
            })

        # Regime transitions
        trans = int((diag["regime"] != diag["regime"].shift(1)).sum() - 1)
        reg_rows.append({
            "dataset": dname,
            "total_days": len(diag),
            "regime_transitions": trans,
            "avg_regime_duration": len(diag) / max(trans + 1, 1),
            "bull_days": int((diag["regime"] == "Bull").sum()),
            "sideways_days": int((diag["regime"] == "Sideways").sum()),
            "bear_days": int((diag["regime"] == "Bear").sum()),
            "highvol_days": int((diag["regime"] == "High-Vol").sum()),
            "crash_days": int((diag["regime"] == "Crash").sum()),
        })

        # Turnover Diagnostics
        rebal_days = int((diag["turnover"] > 0.005).sum())
        turn_rows.append({
            "dataset": dname,
            "rebalance_days": rebal_days,
            "avg_daily_turnover": diag["turnover"].mean(),
            "avg_buy_turn": diag["buy_turn"].mean(),
            "avg_sell_turn": diag["sell_turn"].mean(),
            "total_tx_cost_$": diag["tx_cost"].sum(),
            "total_carry_cost_$": diag["carry_cost"].sum(),
            "mean_ret_on_rebal_bps": diag[diag["turnover"] > 0.005]["lr"].mean() * 10000.0 if rebal_days > 0 else 0.0,
            "mean_ret_on_hold_bps": diag[diag["turnover"] <= 0.005]["lr"].mean() * 10000.0,
        })

    pd.DataFrame(exp_rows).to_csv(OPT_DIR / "exposure_diagnostics.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(OPT_DIR / "regime_metrics.csv", index=False)
    pd.DataFrame(turn_rows).to_csv(OPT_DIR / "turnover_diagnostics.csv", index=False)

    # Crash Diagnostics across 8 Twin Crash paths
    dt1 = DigitalTwin(p1, p1.split_range("train"), hi1, lo1)
    twins = [dt1.generate(310, seed=5000 + i, stress=True) for i in range(8)]
    crash_rows = []
    for i, tw in enumerate(twins):
        diag_c = trace_diagnostics(models, tw, (60, tw.T), c_real, fcfg, f"Twin-{i}")
        eq_c = np.cumprod(1.0 + diag_c["lr"].values)
        pk = np.maximum.accumulate(eq_c)
        dd_arr = (eq_c - pk) / pk
        trough_idx = int(np.argmin(dd_arr))
        # Recovery time: days after trough to reach prior peak (or NaN if not recovered)
        rec = np.where(eq_c[trough_idx:] >= pk[trough_idx])[0]
        rec_days = int(rec[0]) if len(rec) > 0 else -1
        det_idx = diag_c.index[(diag_c["ctrl_intervened"] == 1) | (diag_c["guard_intervened"] == 1)].tolist()
        crash_rows.append({
            "path": i,
            "pre_crash_gross": diag_c["actual_gross"].iloc[:10].mean(),
            "post_detect_gross": diag_c.loc[det_idx[0]:, "actual_gross"].mean() if det_idx else diag_c["actual_gross"].mean(),
            "detect_delay_days": int(det_idx[0]) if det_idx else -1,
            "max_drawdown_pct": float(dd_arr.min() * 100.0),
            "cum_return_pct": float((eq_c[-1] - 1.0) * 100.0),
            "recovery_days": rec_days,
            "guard_int_freq_pct": diag_c["guard_intervened"].mean() * 100.0,
            "ctrl_int_freq_pct": diag_c["ctrl_intervened"].mean() * 100.0,
        })
    pd.DataFrame(crash_rows).to_csv(OPT_DIR / "crash_diagnostics.csv", index=False)

    # Print concise summary tables
    t1 = Table(title="PHASE 2: EXPOSURE & INTERVENTION DIAGNOSTICS BY REGIME", box=box.ROUNDED, header_style="bold cyan")
    for c in ["dataset","regime","days","ppo_raw_lev","target_gross","actual_gross","guard_int_pct","ctrl_int_pct","ann_ret_pct","regime_dd_pct"]:
        t1.add_column(c, justify="right" if c not in ("dataset","regime") else "left")
    for r in exp_rows:
        t1.add_row(
            r["dataset"], r["regime"], str(r["days"]),
            f"{r['ppo_raw_lev']:.2f}x", f"{r['target_gross']:.2f}x", f"{r['actual_gross']:.2f}x",
            f"{r['guard_int_pct']:.1f}%", f"{r['ctrl_int_pct']:.1f}%",
            f"{r['ann_ret_pct']:+.1f}%", f"{r['regime_dd_pct']:.1f}%",
        )
    console.print(t1)

    t2 = Table(title="PHASE 2: TURNOVER & COST DIAGNOSTICS", box=box.ROUNDED, header_style="bold yellow")
    for c in ["dataset","rebalance_days","avg_daily_turnover","total_tx_cost_$","total_carry_cost_$","mean_ret_on_rebal_bps","mean_ret_on_hold_bps"]:
        t2.add_column(c, justify="right" if c != "dataset" else "left")
    for r in turn_rows:
        t2.add_row(
            r["dataset"], str(r["rebalance_days"]), f"{r['avg_daily_turnover']:.4f}",
            f"${r['total_tx_cost_$']:,.0f}", f"${r['total_carry_cost_$']:,.0f}",
            f"{r['mean_ret_on_rebal_bps']:+.1f}", f"{r['mean_ret_on_hold_bps']:+.1f}",
        )
    console.print(t2)

    t3 = Table(title="PHASE 2: TWIN CRASH PATH DIAGNOSTICS (8 PATHS)", box=box.ROUNDED, header_style="bold magenta")
    for c in ["path","pre_crash_gross","post_detect_gross","detect_delay_days","max_drawdown_pct","cum_return_pct","guard_int_freq_pct","ctrl_int_freq_pct"]:
        t3.add_column(c, justify="right")
    for r in crash_rows:
        t3.add_row(
            str(r["path"]), f"{r['pre_crash_gross']:.2f}x", f"{r['post_detect_gross']:.2f}x",
            str(r["detect_delay_days"]), f"{r['max_drawdown_pct']:.2f}%", f"{r['cum_return_pct']:+.2f}%",
            f"{r['guard_int_freq_pct']:.1f}%", f"{r['ctrl_int_freq_pct']:.1f}%",
        )
    console.print(t3)


if __name__ == "__main__":
    main()
