"""Unit tests for MARS-Fusion RL: causal non-lookahead, guard monotonicity, MetaEnv API, and ensemble inference."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CostConfig, EnvConfig
from src.data import build_panel, load_panel
from src.fusion_model import (
    FusionConfig,
    MarsMetaEnv,
    apply_conformal_guard,
    compute_core_sat_units,
    decode_meta_action,
    make_fusion_policy,
)
from src.margin_env import MarginTradingEnv, run_episode

CSV = ROOT / "data/raw/ohlcv_yahoo_adjusted_28tickers.csv"


@pytest.fixture(scope="module")
def P():
    return load_panel(str(CSV))


def test_fusion_no_lookahead(P):
    """Precomputed Core/Satellite unit weights at t0 must not change if future prices > t0 are scrambled."""
    import pandas as pd

    t0 = 1500
    df = pd.read_csv(CSV)
    df["date"] = df["date"].astype("datetime64[ns]")
    piv = {
        c: df.pivot(index="date", columns="tic", values=c).sort_index()[P.tickers].values.copy()
        for c in ["open", "high", "low", "close", "volume"]
    }
    rs = np.random.default_rng(7)
    for k in piv:
        piv[k][t0 + 1 :] = piv[k][t0 + 1 :][rs.permutation(len(piv[k]) - t0 - 1)] * rs.uniform(0.5, 2.0)
    Q = build_panel(P.dates, P.tickers, piv["open"], piv["high"], piv["low"], piv["close"], piv["volume"])

    c1, a1, d1, spa1, spd1, *_ = compute_core_sat_units(P, hold_days=15, top_frac=0.65)
    c2, a2, d2, spa2, spd2, *_ = compute_core_sat_units(Q, hold_days=15, top_frac=0.65)
    assert np.allclose(c1[: t0 + 1], c2[: t0 + 1], atol=1e-9)
    assert np.allclose(a1[: t0 + 1], a2[: t0 + 1], atol=1e-9)
    assert np.allclose(d1[: t0 + 1], d2[: t0 + 1], atol=1e-9)
    assert np.allclose(spa1[: t0 + 1], spa2[: t0 + 1], atol=1e-9)
    assert np.allclose(spd1[: t0 + 1], spd2[: t0 + 1], atol=1e-9)


def test_conformal_guard_never_increases_exposure(P):
    rs = np.random.default_rng(3)
    for _ in range(100):
        t = int(rs.integers(100, P.T - 2))
        w = rs.uniform(0.0, 1.0, P.N)
        w = w / w.sum() * rs.uniform(0.5, 2.0)
        w_g = apply_conformal_guard(w, P, t, budget=0.045)
        assert w_g.sum() <= w.sum() + 1e-12
        assert (w_g >= -1e-12).all()


def test_meta_env_step_and_reset(P):
    fcfg = FusionConfig(sub_episode_len=120)
    env = MarsMetaEnv([(P, P.split_range("train"), [])], cost=CostConfig(), fcfg=fcfg, twin_prob=0.0, seed=0)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (22,)
    assert np.isfinite(obs).all()
    for _ in range(10):
        obs, r, te, tr, info = env.step(np.zeros(4, dtype=np.float32))
        assert np.isfinite(r)
        assert np.isfinite(obs).all()
        assert info["margin_call"] == 0
        if te or tr:
            break


def test_fusion_ensemble_checkpoints_exist_and_run(P):
    from stable_baselines3 import PPO

    ckpts = [ROOT / f"models/fusion/mars_fusion_s{s}.zip" for s in (0, 1, 2)]
    for c in ckpts:
        assert c.exists(), f"Missing trained checkpoint: {c}"
    models = [PPO.load(str(c), device="cpu") for c in ckpts]
    pol = make_fusion_policy(models, P, FusionConfig())
    env = MarginTradingEnv(P, CostConfig(), EnvConfig(mode="long", lmax=2.0, reward="mars", risk_guard="none"), P.split_range("val"))
    df = run_episode(env, pol)
    assert len(df) > 100
    assert df["margin_call"].sum() == 0
