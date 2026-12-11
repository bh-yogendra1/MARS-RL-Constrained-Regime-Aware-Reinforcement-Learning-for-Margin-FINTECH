#!/usr/bin/env python3
"""Task 4 Part C: Cross-Asset Ranker (LightGBM LambdaRank + ListNet MLP) & Gate C."""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import lightgbm as lgb
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Panel, load_panel


def _cs_z(x: np.ndarray) -> np.ndarray:
    m = np.nanmean(x, axis=1, keepdims=True)
    s = np.nanstd(x, axis=1, keepdims=True) + 1e-8
    return np.nan_to_num((x - m) / s, nan=0.0, posinf=0.0, neginf=0.0)


def build_ranker_features(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Return (X: (T, N, F), mom_12_1: (T, N)) using only data up to close t."""
    c = panel.close
    o = panel.open
    T, N = c.shape
    lr = np.zeros_like(c)
    lr[1:] = np.log(np.maximum(c[1:], 1e-12) / np.maximum(c[:-1], 1e-12))

    def ret_k(k):
        out = np.zeros_like(c)
        out[k:] = c[k:] / np.maximum(c[:-k], 1e-12) - 1.0
        return out

    r5, r10, r20, r60, r120 = ret_k(5), ret_k(10), ret_k(20), ret_k(60), ret_k(120)
    mom_12_1 = np.zeros_like(c)
    mom_12_1[252:] = c[252 - 21 : T - 21] / np.maximum(c[: T - 252], 1e-12) - 1.0

    s_lr = pd.DataFrame(lr)
    vol20 = s_lr.rolling(20, min_periods=5).std().to_numpy() * np.sqrt(252.0)
    vol60 = s_lr.rolling(60, min_periods=10).std().to_numpy() * np.sqrt(252.0)
    d_lr = np.minimum(lr, 0.0)
    dvol60 = pd.DataFrame(d_lr).rolling(60, min_periods=10).std().to_numpy() * np.sqrt(252.0)

    ew_lr = lr.mean(axis=1, keepdims=True)
    # 60d beta & residual momentum
    ew_var60 = pd.Series(ew_lr[:, 0]).rolling(60, min_periods=20).var().to_numpy()[:, None] + 1e-10
    beta60 = (pd.DataFrame(lr * ew_lr).rolling(60, min_periods=20).mean().to_numpy() -
              pd.DataFrame(lr).rolling(60, min_periods=20).mean().to_numpy() *
              pd.Series(ew_lr[:, 0]).rolling(60, min_periods=20).mean().to_numpy()[:, None]) / ew_var60
    beta60 = np.nan_to_num(beta60, nan=1.0)
    ew_r60 = r60.mean(axis=1, keepdims=True)
    ew_r120 = r120.mean(axis=1, keepdims=True)
    res_mom60 = r60 - beta60 * ew_r60
    res_mom120 = r120 - beta60 * ew_r120

    hi252 = pd.DataFrame(c).rolling(252, min_periods=20).max().to_numpy()
    dist_hi252 = c / np.maximum(hi252, 1e-12) - 1.0

    # MACD, RSI, CCI, ADX from panel.feats (indices 6,7,8,9 in STOCK_FEATURES)
    macd = panel.feats[:, :, 6]
    rsi = panel.feats[:, :, 7]
    cci = panel.feats[:, :, 8]
    adx = panel.feats[:, :, 9]

    v = panel.volume
    v_m20 = pd.DataFrame(v).rolling(20, min_periods=5).mean().to_numpy()
    v_s20 = pd.DataFrame(v).rolling(20, min_periods=5).std().to_numpy() + 1e-8
    vol_z20 = (v - v_m20) / v_s20

    raw_list = [
        r5, r10, r20, r60, r120, mom_12_1,
        vol20, vol60, dvol60, beta60, res_mom60, res_mom120,
        dist_hi252, macd, rsi, cci, adx, vol_z20,
    ]
    z_list = [_cs_z(arr) for arr in raw_list]
    X = np.stack(z_list, axis=-1).astype(np.float32)  # (T, N, 18)
    return X, _cs_z(mom_12_1)


def build_labels(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Forward excess return vs EW from open[t+1] to open[t+21], and CS rank in [0,1]."""
    o = panel.open
    T, N = o.shape
    fwd_ret = np.full((T, N), np.nan, dtype=np.float64)
    fwd_ret[:-21] = o[21:] / np.maximum(o[1:-20], 1e-12) - 1.0
    excess = fwd_ret - np.nanmean(fwd_ret, axis=1, keepdims=True)
    ranks = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T - 21):
        ranks[t] = pd.Series(excess[t]).rank(pct=True).to_numpy(dtype=np.float32)
    return ranks, excess


def newey_west_tstat(x: np.ndarray, lags: int = 20) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 5:
        return 0.0
    mu = x.mean()
    d = x - mu
    gamma0 = np.dot(d, d) / n
    var = gamma0
    for L in range(1, min(lags, n - 1) + 1):
        w = 1.0 - L / (lags + 1.0)
        cov = np.dot(d[L:], d[:-L]) / n
        var += 2.0 * w * cov
    se = np.sqrt(max(var / n, 1e-12))
    return float(mu / se)


class ListNetMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_listnet(tr_list: list[tuple[np.ndarray, np.ndarray]], iv_list: list[tuple[np.ndarray, np.ndarray]], seed: int = 0) -> ListNetMLP:
    torch.manual_seed(seed)
    in_dim = tr_list[0][0].shape[-1]
    model = ListNetMLP(in_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state = 1e9, None
    patience = 0
    tr_tensors = [(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)) for X, y in tr_list]
    iv_tensors = [(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)) for X, y in iv_list]

    for epoch in range(60):
        model.train()
        for X_t, y_t in tr_tensors:
            perm = torch.randperm(len(X_t))
            for i in range(0, len(X_t), 64):
                idx = perm[i : i + 64]
                pred = model(X_t[idx])
                p_pred = torch.log_softmax(pred, dim=-1)
                p_true = torch.softmax(y_t[idx] * 5.0, dim=-1)
                loss = -(p_true * p_pred).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        model.eval()
        vloss = 0.0
        with torch.no_grad():
            for X_v, y_v in iv_tensors:
                pv = torch.log_softmax(model(X_v), dim=-1)
                tv = torch.softmax(y_v * 5.0, dim=-1)
                vloss += float((-(tv * pv).sum(dim=-1).mean()).item())
        vloss /= len(iv_tensors)
        if vloss < best_loss:
            best_loss = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 10:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def eval_ranker(scores_list: list[np.ndarray], excess_list: list[np.ndarray], name: str, split_name: str) -> dict:
    ics, spreads = [], []
    for sc, ex in zip(scores_list, excess_list):
        for t in range(len(sc)):
            if np.isnan(ex[t]).any():
                continue
            ic, _ = spearmanr(sc[t], ex[t])
            if not np.isnan(ic):
                ics.append(float(ic))
            q_lo, q_hi = np.quantile(sc[t], [1/3, 2/3])
            top = ex[t][sc[t] >= q_hi].mean()
            bot = ex[t][sc[t] <= q_lo].mean()
            spreads.append(float(top - bot) * (252.0 / 20.0))
    ics_arr = np.asarray(ics)
    return {
        "Split": split_name,
        "Model": name,
        "MeanIC": round(float(ics_arr.mean()), 4),
        "NW_tstat": round(newey_west_tstat(ics_arr, lags=20), 2),
        "PosIC%": round(float((ics_arr > 0).mean() * 100), 1),
        "TB_Spread_Ann%": round(float(np.mean(spreads) * 100), 2),
    }


def main():
    p1 = load_panel(str(ROOT / "data/full_data.csv"))
    p2 = load_panel(str(ROOT / "data/top30_liquid.csv"))

    X1, mom1 = build_ranker_features(p1)
    y1, ex1 = build_labels(p1)
    X2, mom2 = build_ranker_features(p2)
    y2, ex2 = build_labels(p2)

    lo1, hi1 = p1.split_range("train")
    lo2, hi2 = p2.split_range("train")
    # Purge 21 days at end of train; last 252 days (purged 21d) as inner val
    tr1_end = hi1 - 252 - 21
    iv1_lo, iv1_hi = hi1 - 252, hi1 - 21
    tr2_end = hi2 - 252 - 21
    iv2_lo, iv2_hi = hi2 - 252, hi2 - 21

    # Pool train & inner val (use 252+ days warmup)
    s1 = max(lo1, 252)
    s2 = max(lo2, 252)
    X1_tr, y1_tr = X1[s1:tr1_end], y1[s1:tr1_end]
    X2_tr, y2_tr = X2[s2:tr2_end], y2[s2:tr2_end]
    X1_iv, y1_iv = X1[iv1_lo:iv1_hi], y1[iv1_lo:iv1_hi]
    X2_iv, y2_iv = X2[iv2_lo:iv2_hi], y2[iv2_lo:iv2_hi]

    F_a = X1_tr.shape[-1]
    X_tr_flat = np.concatenate([X1_tr.reshape(-1, F_a), X2_tr.reshape(-1, F_a)], axis=0)
    y_tr_flat = np.concatenate([np.floor(y1_tr * 4.999).astype(int).reshape(-1), np.floor(y2_tr * 4.999).astype(int).reshape(-1)], axis=0)
    grp_tr = [X1_tr.shape[1]] * len(X1_tr) + [X2_tr.shape[1]] * len(X2_tr)

    X_iv_flat = np.concatenate([X1_iv.reshape(-1, F_a), X2_iv.reshape(-1, F_a)], axis=0)
    y_iv_flat = np.concatenate([np.floor(y1_iv * 4.999).astype(int).reshape(-1), np.floor(y2_iv * 4.999).astype(int).reshape(-1)], axis=0)
    grp_iv = [X1_iv.shape[1]] * len(X1_iv) + [X2_iv.shape[1]] * len(X2_iv)

    gbm = lgb.LGBMRanker(
        objective="lambdarank",
        num_leaves=15,
        learning_rate=0.03,
        min_child_samples=200,
        subsample=0.8,
        colsample_bytree=0.7,
        n_estimators=1000,
        random_state=0,
        verbose=-1,
    )
    gbm.fit(
        X_tr_flat, y_tr_flat,
        group=grp_tr,
        eval_set=[(X_iv_flat, y_iv_flat)],
        eval_group=[grp_iv],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    # (b) ListNet MLP
    mlp = train_listnet([(X1_tr, y1_tr), (X2_tr, y2_tr)], [(X1_iv, y1_iv), (X2_iv, y2_iv)], seed=0)

    os.makedirs(ROOT / "models/ranker", exist_ok=True)
    gbm.booster_.save_model(str(ROOT / "models/ranker/lgbm_ranker.txt"))
    torch.save(mlp.state_dict(), str(ROOT / "models/ranker/listnet_mlp.pt"))

    # Evaluate on D1-Val and D2-Val
    vlo1, vhi1 = p1.split_range("val")
    vlo2, vhi2 = p2.split_range("val")

    def pred_both(X_sl):
        n_s = X_sl.shape[1]
        p_lgb = gbm.predict(X_sl.reshape(-1, F_a)).reshape(len(X_sl), n_s)
        with torch.no_grad():
            p_mlp = mlp(torch.tensor(X_sl, dtype=torch.float32)).numpy()
        p_avg = 0.5 * _cs_z(p_lgb) + 0.5 * _cs_z(p_mlp)
        return p_lgb, p_mlp, p_avg

    lg1, ml1, av1 = pred_both(X1[vlo1:vhi1])
    lg2, ml2, av2 = pred_both(X2[vlo2:vhi2])

    rows = []
    for sp, sc_tup, mom_sl, ex_sl in [
        ("D1-Val", ([lg1], [ml1], [av1]), [mom1[vlo1:vhi1]], [ex1[vlo1:vhi1]]),
        ("D2-Val", ([lg2], [ml2], [av2]), [mom2[vlo2:vhi2]], [ex2[vlo2:vhi2]]),
        ("Pooled-Val", ([lg1, lg2], [ml1, ml2], [av1, av2]), [mom1[vlo1:vhi1], mom2[vlo2:vhi2]], [ex1[vlo1:vhi1], ex2[vlo2:vhi2]]),
    ]:
        rows.append(eval_ranker(sc_tup[0], ex_sl, "LGBM_Ranker", sp))
        rows.append(eval_ranker(sc_tup[1], ex_sl, "ListNet_MLP", sp))
        rows.append(eval_ranker(sc_tup[2], ex_sl, "Avg_Ranker(c)", sp))
        rows.append(eval_ranker(mom_sl, ex_sl, "Mom_12_1", sp))

    df_c = pd.DataFrame(rows)
    df_c.to_csv(ROOT / "results/task4_partC_ranker.csv", index=False)
    print("=" * 80)
    print("TASK 4 PART C: CROSS-ASSET RANKER VAL RESULTS")
    print("=" * 80)
    print(df_c.to_string(index=False))

    p_c = df_c[(df_c["Split"] == "Pooled-Val") & (df_c["Model"] == "Avg_Ranker(c)")].iloc[0]
    p_m = df_c[(df_c["Split"] == "Pooled-Val") & (df_c["Model"] == "Mom_12_1")].iloc[0]
    gate = (p_c["MeanIC"] > 0.02) and (p_c["NW_tstat"] > 2.0) and (p_c["MeanIC"] > p_m["MeanIC"])
    print(f"\nGATE C: Avg_Ranker(c) Pooled IC={p_c['MeanIC']} (>0.02), NW_t={p_c['NW_tstat']} (>2.0), Mom={p_m['MeanIC']} => {'PASS' if gate else 'FAIL'}")


if __name__ == "__main__":
    main()
