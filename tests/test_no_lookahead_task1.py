"""Task 1G: No-lookahead test for Panel, compute_core_sat_units, and build_meta_obs."""
import numpy as np
import pandas as pd
import pytest

from src.data import build_panel
from src.fusion_model import build_meta_obs, compute_core_sat_units


def _make_synthetic_panel(T: int = 400, N: int = 10, seed: int = 42, perturb_after: int | None = None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=T).to_numpy()
    tickers = [f"T{i}" for i in range(N)]
    rets = rng.normal(0.0004, 0.015, size=(T, N))
    if perturb_after is not None:
        mult = rng.uniform(0.7, 1.3, size=(T - perturb_after - 1, N))
        close = 100.0 * np.cumprod(1.0 + rets, axis=0)
        close[perturb_after + 1 :] *= mult
    else:
        close = 100.0 * np.cumprod(1.0 + rets, axis=0)
    open_ = close * 0.999
    high_ = close * 1.005
    low_ = close * 0.995
    vol_ = np.full((T, N), 1_000_000.0)
    return build_panel(dates, tickers, open_, high_, low_, close, vol_)


@pytest.mark.parametrize("t_cut", [120, 160, 210, 270, 330])
def test_no_lookahead_panel_and_fusion(t_cut: int):
    p_base = _make_synthetic_panel(T=400, N=10, seed=7, perturb_after=None)
    p_pert = _make_synthetic_panel(T=400, N=10, seed=7, perturb_after=t_cut)

    # 1. Explicit Panel causality checks up to t_cut
    np.testing.assert_allclose(p_base.cov[: t_cut + 1], p_pert.cov[: t_cut + 1], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(p_base.conf_q[: t_cut + 1], p_pert.conf_q[: t_cut + 1], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(p_base.mkt[: t_cut + 1], p_pert.mkt[: t_cut + 1], rtol=1e-10, atol=1e-12)

    # 2. compute_core_sat_units causality up to t_cut (first 9 outputs are causal; [9] is forward ew_lr for training reward)
    out_base = compute_core_sat_units(p_base, hold_days=15, top_frac=0.35)
    out_pert = compute_core_sat_units(p_pert, hold_days=15, top_frac=0.35)
    for arr_b, arr_p in zip(out_base[:9], out_pert[:9]):
        np.testing.assert_allclose(arr_b[: t_cut + 1], arr_p[: t_cut + 1], rtol=1e-10, atol=1e-12)

    # 3. build_meta_obs causality at t_cut
    _, _, _, sp_a_b, sp_d_b, b200_b, tr120_b, turb_b, va_b, _ = out_base
    _, _, _, sp_a_p, sp_d_p, b200_p, tr120_p, turb_p, va_p, _ = out_pert
    obs_b = build_meta_obs(
        p_base, t_cut, 1.0, 0.05, 0.01,
        float(sp_a_b[t_cut]), float(sp_d_b[t_cut]), float(b200_b[t_cut]),
        float(tr120_b[t_cut]), float(turb_b[t_cut]), float(va_b[t_cut]),
    )
    obs_p = build_meta_obs(
        p_pert, t_cut, 1.0, 0.05, 0.01,
        float(sp_a_p[t_cut]), float(sp_d_p[t_cut]), float(b200_p[t_cut]),
        float(tr120_p[t_cut]), float(turb_p[t_cut]), float(va_p[t_cut]),
    )
    np.testing.assert_allclose(obs_b, obs_p, rtol=1e-10, atol=1e-12)
