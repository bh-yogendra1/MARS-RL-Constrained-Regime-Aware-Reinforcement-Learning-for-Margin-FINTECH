"""Generate a broad, nested sub-component architecture diagram and a deep technical Hinglish PDF guide."""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from fpdf import FPDF


# ---------------------------------------------------------------------------
# 1. BROAD NESTED ARCHITECTURE DIAGRAM (18 x 13.5 in, 300 DPI)
# ---------------------------------------------------------------------------
def _box(
    ax, x, y, w, h, title, lines=None,
    fc="#FFFFFF", ec="#94A3B8", lw=1.4, ls="-",
    title_color="#0F172A", body_color="#334155",
    title_fs=10.5, body_fs=8.4, zorder=2,
):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    ax.text(
        x + 0.18, y + h - 0.18, title,
        ha="left", va="top", fontsize=title_fs, fontweight="bold",
        color=title_color, zorder=zorder + 1,
    )
    if lines:
        ax.text(
            x + 0.18, y + h - 0.45, "\n".join(lines),
            ha="left", va="top", fontsize=body_fs,
            color=body_color, linespacing=1.35, zorder=zorder + 1,
        )


def _arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.6):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw),
        zorder=5,
    )


def generate_broad_diagram(out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(18.0, 13.5), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 13.5)
    ax.axis("off")

    # Header
    ax.text(
        0.55, 13.18,
        "MARS-FUSION RL: COMPLETE NESTED ARCHITECTURE & SUB-COMPONENT BLUEPRINT",
        ha="left", va="top", fontsize=16.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.55, 12.78,
        "Component-by-Component Deep Technical Flow: Causal Data -> Digital Twin -> Core-Satellite -> 3-Seed CMDP PPO Meta-RL -> Dynamic Conformal Guard -> MarginTradingEnv",
        ha="left", va="top", fontsize=10.0, color="#475569",
    )

    # =========================================================================
    # LAYER 1: DATA & DIGITAL TWIN (y=10.65, h=1.85)
    # =========================================================================
    _box(
        ax, 0.55, 10.65, 16.90, 1.85,
        "LAYER 1: POINT-IN-TIME CAUSAL DATA & REGIME-SWITCHING DIGITAL TWIN",
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 10.82, 5.30, 1.28,
        "1A. Point-in-Time Market Panel (src/data.py)",
        [
            "• D1 (28 DJIA, N=12), D2 (Top 30, N=20), D3 (Live 23-26, N=10)",
            "• Strict causal slicing: only t, t-1, ... (zero look-ahead)",
            "• Precomputes 9 market features (panel.mkt[t]) + EWMA cov + conf_q",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )
    _box(
        ax, 6.28, 10.82, 5.65, 1.28,
        "1B. Regime-Switching Digital Twin (src/twin.py)",
        [
            "• Identifies Bull / Bear / High-Vol Crisis regimes from Train data",
            "• Block-bootstrap synthetic paths: twin_prob=0.30 during PPO training",
            "• + 8 dedicated Crash Stress Scenarios (T=310) for tail-risk audit",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )
    _box(
        ax, 12.13, 10.82, 5.10, 1.28,
        "1C. Removed Legacy Complexity",
        [
            "• Removed: 3 separate N-asset PPO experts (high turnover)",
            "• Removed: k=30 Retrieval Gate & DAgger Student",
            "• Removed: Code-only LLM signal dependency (no API/staleness)",
        ],
        fc="#F1F5F9", ec="#94A3B8", ls="--", title_color="#475569", body_color="#64748B", zorder=2,
    )

    _arrow(ax, 3.43, 10.65, 3.43, 10.22)
    _arrow(ax, 9.10, 10.65, 9.10, 10.22)
    _arrow(ax, 14.68, 10.65, 14.68, 10.22)

    # =========================================================================
    # LAYER 2: CAUSAL CORE-SATELLITE ENGINE (y=8.22, h=2.00)
    # =========================================================================
    _box(
        ax, 0.55, 8.22, 16.90, 2.00,
        "LAYER 2: CAUSAL CORE-SATELLITE UNIT WEIGHT ENGINE (src/fusion_model.py -> compute_core_sat_units, hold_days=12)",
        fc="#FFFFFF", ec="#0284C7", lw=1.7, title_color="#0369A1", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 8.38, 5.35, 1.42,
        "2A. Core Bedrock (w_core[t], Low-Drawdown Anchor)",
        [
            "• 20-day total annualized volatility: tot_vol = std(lr20)*sqrt(252)",
            "• Clipped inverse-vol: inv_v = (1 / clip(tot_vol, 0.10, 1.50)) normalized",
            "• Blend: w_core = 0.60 * (1/N) + 0.40 * inv_v",
            "• Rebalanced every 12 trading days -> minimal turnover",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 6.33, 8.38, 7.35, 1.42,
        "2B. Multi-Horizon Alpha Satellite (w_sat[t], Top 35% Rank-Tilted)",
        [
            "• Fast Sortino Signal (50%): s_fast = (0.45*r60 + 0.55*r120) / downside_vol",
            "• Slow 52w-High Signal (50%): s_slow = (0.60*r120 + 0.40*r250) * (c[t]/max_250d) / tot_vol",
            "• Cross-sectional z-score: score = 0.50*z(s_fast) + 0.50*z(s_slow)",
            "• Rank-tilt: keep top_frac=35% assets proportional to (pct - 0.65), normalize to sum=1",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 13.88, 8.38, 3.35, 1.42,
        "2C. Spread & Beta Signals",
        [
            "• spread[t] = std(w_sat - w_core)*sqrt(N)",
            "  (measures active alpha tilt)",
            "• ew_lr[t] = log(1 + mean(EW_ret))",
            "  (used as Control Variate baseline)",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )

    _arrow(ax, 3.45, 8.22, 3.45, 7.78)
    _arrow(ax, 10.00, 8.22, 10.00, 7.78)
    _arrow(ax, 15.55, 8.22, 15.55, 7.78)

    # =========================================================================
    # LAYER 3: 3-SEED CMDP PPO META-CONTROLLER ENSEMBLE (y=4.88, h=2.90)
    # =========================================================================
    _box(
        ax, 0.55, 4.88, 16.90, 2.90,
        "LAYER 3: DIMENSION-INVARIANT 3-SEED CMDP PPO META-CONTROLLER ENSEMBLE (MarsMetaEnv + mars_fusion_s0, s1, s2)",
        fc="#F8FAFC", ec="#334155", lw=1.8, title_color="#0F172A", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 5.95, 5.35, 1.42,
        "3A. 15-Dim Observation Space (build_meta_obs)",
        [
            "• 9 Market State dims (panel.mkt[t]: trend, vol, breadth, etc.)",
            "• + 6 Portfolio/Risk dims: vol_ratio (vol20/vol60 - 1),",
            "  conf_q/3, gross/2, dd*5, core-sat spread, dispersion",
            "• Clipped to [-5, +5]; completely independent of universe size N!",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 6.33, 5.95, 5.35, 1.42,
        "3B. PPO Actor-Critic (3 Seeds: s0, s1, s2)",
        [
            "• MlpPolicy [64, 64], 40k steps/seed, DummyVecEnv (4 envs)",
            "• Clipped Surrogate (clip=0.2), GAE (gamma=0.99, lam=0.95)",
            "• n_steps=1024, batch=128, epochs=6, lr=1.5e-4, ent=0.005",
            "• Best checkpoint selected strictly on D1-Val + D2-Val score",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 11.88, 5.95, 5.35, 1.42,
        "3C. 3-Dim Action & Asymmetric EMA",
        [
            "• Mean action across 3 seeds -> decode_meta_action():",
            "  1) alpha_mix in [0.15, 0.85]  (Core vs Satellite mix)",
            "  2) target_lev in [0.65, 2.00] (Gross leverage target)",
            "  3) guard_budget in [2.6%, 6.8%] (Dynamic conformal limit)",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 0.78, 5.02, 8.15, 0.82,
        "3D. Control-Variate CMDP Reward & Lagrangian Dual Ascent",
        [
            "• cv_reward = raw_reward - 30.0 * ew_lr[t]  (strips market beta noise -> learns pure regime timing)",
            "• Rollout Dual Update: mu_margin += 200*(mean_mc - 0.001)*0.01;  mu_dd += 10*(mean_dd - 0.01)*0.1",
        ],
        fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E", body_color="#713F12", zorder=2,
    )
    _box(
        ax, 9.13, 5.02, 8.10, 0.82,
        "3E. Asymmetric EMA Smoothing & Target Weight Synthesis",
        [
            "• Deleverages 2x faster (eta_down=0.50) than releveraging (eta_up=0.25); alpha_ema=0.25",
            "• w_target = ((1 - alpha)*w_core[t] + alpha*w_sat[t]) / sum * lev_state",
        ],
        fc="#ECFDF5", ec="#059669", title_color="#065F46", body_color="#064E3B", zorder=2,
    )

    _arrow(ax, 9.00, 4.88, 9.00, 4.42)

    # =========================================================================
    # LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD (y=3.18, h=1.24)
    # =========================================================================
    _box(
        ax, 0.55, 3.18, 16.90, 1.24,
        "LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD (Hard Daily Execution Safety Bound)",
        [
            "• Computes portfolio 1-day risk bound: bound = q_t * sqrt(w_target^T * Sigma_t * w_target), where q_t = rolling 250-day 95% conformal quantile & Sigma_t = EWMA cov (lambda=0.94)",
            "• Enforces: scale = min(1.0, guard_budget / bound);  w_final = w_target * scale  (Strictly scales DOWN in stress; NEVER increases gross exposure)",
        ],
        fc="#EBF5FF", ec="#2563EB", lw=2.0, title_color="#1E3A8A", body_color="#1E40AF", title_fs=11.0, body_fs=8.8, zorder=2,
    )

    _arrow(ax, 9.00, 3.18, 9.00, 2.75)

    # =========================================================================
    # LAYER 5: MARGIN ACCOUNT SIMULATOR (y=1.48, h=1.27)
    # =========================================================================
    _box(
        ax, 0.55, 1.48, 16.90, 1.27,
        "LAYER 5: REALISTIC MARGIN ACCOUNT SIMULATOR (src/margin_env.py -> MarginTradingEnv)",
        [
            "• Next-open execution (no same-close fill bias); Institutional friction: 0.1% commission + 2 bps slippage + 0.5%/yr borrow fee + 4%/yr margin loan interest",
            "• Margin Rules: Equity ratio < 40% triggers risk-band restriction;  Equity ratio < 30% triggers Margin Call & forced liquidation back to 50% equity ratio",
        ],
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, body_fs=8.8, zorder=2,
    )

    # Feedback Loop Arrow (Layer 5 -> Layer 3)
    ax.plot([0.55, 0.25, 0.25], [2.11, 2.11, 6.65], color="#2563EB", lw=1.7, zorder=4)
    _arrow(ax, 0.25, 6.65, 0.78, 6.65, color="#2563EB", lw=1.7)
    ax.text(
        0.15, 4.38, "Daily State Feedback: gross exposure, drawdown (dd)",
        rotation=90, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1D4ED8",
    )

    _arrow(ax, 9.00, 1.48, 9.00, 1.08)

    # =========================================================================
    # LAYER 6: MULTI-DATASET & STRESS EVALUATION (y=0.18, h=0.90)
    # =========================================================================
    _box(
        ax, 0.55, 0.18, 16.90, 0.90,
        "LAYER 6: MULTI-DATASET BENCHMARKING, STRESS & UNIT-TEST VERIFICATION",
        [
            "• Audited across D1 (28 DJIA), D2 (Top 30), & Unseen Live D3 (2023-2026) under Paper (0.1%) and Real 1x / 2x / 3x Costs + 8 Twin Crash Paths (T=310) -> 0 Margin Calls | 12/12 pytest PASS",
        ],
        fc="#F0FDF4", ec="#16A34A", lw=1.6, title_color="#14532D", body_color="#166534", title_fs=10.8, body_fs=8.6, zorder=2,
    )

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(pad=0.30)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. DEEP TECHNICAL HINGLISH PDF BUILDER (ZERO-OVERLAP GUARANTEED)
# ---------------------------------------------------------------------------
class DeepGuidePDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 5, "MARS-Fusion RL: Deep Technical Hinglish Architecture & RL Guide", align="L")
        self.cell(0, 5, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(226, 232, 240)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(4)

    def ensure_space(self, needed_mm: float) -> None:
        if self.get_y() + needed_mm > self.h - self.b_margin:
            self.add_page()

    def sec_title(self, text: str) -> None:
        self.ensure_space(18)
        self.ln(2)
        self.set_fill_color(15, 23, 42)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11.5)
        self.cell(0, 8.5, f"  {text}", fill=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def sub_title(self, text: str) -> None:
        self.ensure_space(12)
        self.set_text_color(30, 58, 138)
        self.set_font("Helvetica", "B", 10.5)
        self.cell(0, 6.5, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def para(self, text: str) -> None:
        self.set_text_color(31, 41, 55)
        self.set_font("Helvetica", "", 9.5)
        lines = self.multi_cell(0, 5.2, text, dry_run=True, output="LINES")
        self.ensure_space(len(lines) * 5.2 + 3)
        self.multi_cell(0, 5.2, text)
        self.ln(2)

    def bullet(self, lead: str, text: str) -> None:
        full = f"- {lead}: {text}" if lead else f"- {text}"
        self.set_font("Helvetica", "", 9.3)
        lines = self.multi_cell(self.w - self.l_margin - self.r_margin - 4, 5.0, full, dry_run=True, output="LINES")
        self.ensure_space(len(lines) * 5.0 + 2)
        x0 = self.get_x()
        self.set_x(x0 + 3)
        self.set_text_color(15, 23, 42)
        self.set_font("Helvetica", "B", 9.3)
        if lead:
            self.write(5.0, f"- {lead}: ")
            self.set_font("Helvetica", "", 9.3)
            self.set_text_color(31, 41, 55)
            self.multi_cell(0, 5.0, text)
        else:
            self.set_font("Helvetica", "", 9.3)
            self.set_text_color(31, 41, 55)
            self.multi_cell(0, 5.0, f"- {text}")
        self.ln(1)

    def example_box(self, title: str, text: str, bg=(239, 246, 255), border=(37, 99, 235)) -> None:
        w = self.w - self.l_margin - self.r_margin
        self.set_font("Helvetica", "", 9.0)
        lines = self.multi_cell(w - 8, 4.8, text, dry_run=True, output="LINES")
        box_h = 8 + len(lines) * 4.8 + 4
        self.ensure_space(box_h + 4)

        x0, y0 = self.l_margin, self.get_y()
        self.set_fill_color(*bg)
        self.set_draw_color(*border)
        self.set_line_width(0.45)
        self.rect(x0, y0, w, box_h, style="DF")

        self.set_xy(x0 + 4, y0 + 2.5)
        self.set_font("Helvetica", "B", 9.4)
        self.set_text_color(*border)
        self.cell(w - 8, 5.5, title, new_x="LMARGIN", new_y="NEXT")

        self.set_x(x0 + 4)
        self.set_font("Helvetica", "", 9.0)
        self.set_text_color(30, 41, 59)
        self.multi_cell(w - 8, 4.8, text)
        self.set_y(y0 + box_h + 3.5)

    def clean_table(self, headers: list[str], rows: list[tuple[str, ...]], widths: list[int]) -> None:
        self.ensure_space(18)
        self.set_fill_color(30, 58, 138)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 9.0)
        for h, w in zip(headers, widths):
            self.cell(w, 7.5, f" {h}", border=1, fill=True)
        self.ln()

        for r_idx, row in enumerate(rows):
            self.set_font("Helvetica", "", 8.6)
            line_counts = [
                len(self.multi_cell(w - 3, 4.6, str(val), dry_run=True, output="LINES"))
                for val, w in zip(row, widths)
            ]
            row_h = max(line_counts) * 4.6 + 3.5
            self.ensure_space(row_h + 2)

            y0 = self.get_y()
            x0 = self.l_margin
            fill_rgb = (248, 250, 252) if r_idx % 2 == 0 else (255, 255, 255)
            self.set_fill_color(*fill_rgb)
            self.set_draw_color(203, 213, 225)

            cx = x0
            for w in widths:
                self.rect(cx, y0, w, row_h, style="DF")
                cx += w

            cx = x0
            for c_idx, (val, w) in enumerate(zip(row, widths)):
                self.set_xy(cx + 1.5, y0 + 1.8)
                self.set_font("Helvetica", "B" if c_idx == 0 else "", 8.6)
                self.set_text_color(15, 23, 42)
                self.multi_cell(w - 3, 4.6, str(val))
                cx += w
            self.set_y(y0 + row_h)
        self.ln(3)


def build_deep_pdf(png_path: str, out_pdf: str) -> None:
    pdf = DeepGuidePDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)

    # -------------------------------------------------------------------------
    # PAGE 1: COVER & OVERVIEW
    # -------------------------------------------------------------------------
    pdf.add_page()
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 44, style="F")
    pdf.set_xy(14, 11)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.multi_cell(182, 8.5, "MARS-FUSION RL: DEEP TECHNICAL HINGLISH GUIDE")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 6, "Complete Architecture, Sub-Components, CMDP PPO Math, Digital Twin & Conformal Guard Explained")
    pdf.set_y(52)

    pdf.sec_title("1. Executive Overview: Yeh Framework Kya Hai Aur Kaise Kaam Karta Hai?")
    pdf.para(
        "MARS-Fusion RL ek Constrained Regime-Aware Margin Trading framework hai jo traditional Equal-Weight / Mean-Variance "
        "models ki do sabse badi kamzoriyon ko solve karta hai: (1) Crash regimes mein fixed 2x leverage ki wajah se massive "
        "drawdown ya Margin Call aana, aur (2) High-dimensional N-asset RL policies mein extreme turnover aur overfitting hona."
    )
    pdf.para(
        "Is problem ko solve karne ke liye hamne architecture ko 6 clean, modular layers mein toda hai: "
        "(1) Point-in-Time Causal Data + Regime-Switching Digital Twin, (2) Deterministic Causal Core-Satellite Engine, "
        "(3) Dimension-Invariant 3-Seed CMDP PPO Meta-Controller Ensemble, (4) Dynamic Conformal Exposure Guard, "
        "(5) Realistic MarginTradingEnv Simulator, aur (6) 3-Dataset + Cost-Stress Verification."
    )

    pdf.clean_table(
        ["Layer", "Module / File", "Core Technical Responsibility"],
        [
            ("Layer 1", "src/data.py, src/twin.py", "Zero look-ahead OHLCV panel + Bull/Bear/Crisis block-bootstrap Digital Twin paths"),
            ("Layer 2", "src/fusion_model.py (compute_core_sat_units)", "12-day causal Core (60% EW + 40% Inv-Vol) & Satellite (Sortino + 52w-High) unit weights"),
            ("Layer 3", "src/fusion_model.py (MarsMetaEnv) + PPO", "15-dim -> 3-dim CMDP PPO Ensemble (alpha_mix, target_lev, guard_budget) + Asymmetric EMA"),
            ("Layer 4", "src/fusion_model.py (apply_conformal_guard)", "Rolling 250d 95% Conformal Quantile q_t * EWMA Sigma_t <= dynamic guard_budget"),
            ("Layer 5", "src/margin_env.py (MarginTradingEnv)", "Next-open execution, 0.1%+2bps cost, 4%/yr loan, 40% risk band, 30% margin call"),
            ("Layer 6", "run_fusion_master.py, tests/test_fusion.py", "D1/D2/Unseen D3 + 1x/2x/3x Cost Stress + 8 Twin Crash Paths + 12/12 pytest checks"),
        ],
        [22, 62, 106],
    )

    pdf.example_box(
        "Sabse Bada Architectural Breakthrough (Asset-Count N Independence)",
        "Purane MoE framework mein har expert N assets ke weights output karta tha (e.g., N=12 ke liye 12 outputs, N=20 ke liye 20 outputs) -- "
        "isliye ek dataset par trained model dusre dataset par nahi chal sakta tha. MARS-Fusion RL mein stock selection Core-Satellite "
        "engine karta hai, aur PPO Meta-Controller sirf 15 universal market/risk numbers dekh kar 3 universal controls (alpha_mix, target_lev, "
        "guard_budget) nikalta hai. Isliye ek hi 3-seed ensemble D1 (N=12), D2 (N=20), aur unseen D3 (N=10) teeno par zero-shot chalta hai!"
    )

    # -------------------------------------------------------------------------
    # PAGE 2: BROAD LANDSCAPE ARCHITECTURE DIAGRAM
    # -------------------------------------------------------------------------
    pdf.add_page(orientation="L")
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "2. Complete Broad Architecture Blueprint (Every Component & Sub-Component)", new_x="LMARGIN", new_y="NEXT")
    pdf.image(png_path, x=10, y=22, w=277)

    # -------------------------------------------------------------------------
    # PAGE 3+: DEEP COMPONENT-BY-COMPONENT EXPLANATION
    # -------------------------------------------------------------------------
    pdf.add_page(orientation="P")

    # LAYER 1
    pdf.sec_title("3. Layer 1: Point-in-Time Data & Regime-Switching Digital Twin")
    pdf.sub_title("3.1 Point-in-Time Causal Panel (src/data.py)")
    pdf.para(
        "Finance mein sabse common bug 'Look-Ahead Bias' hota hai (kal ka price ya future volatility aaj ke decision mein use kar lena). "
        "Hamara Panel object strict causality follow karta hai: day t par sirf prices[0..t], rolling EWMA covariance Sigma_t, "
        "conformal quantile q_t, aur 9 market state features (panel.mkt[t]) available hote hain. Trade execution hamesha next-open par hota hai."
    )
    pdf.sub_title("3.2 Digital Twin Kya Hai Aur Kaise Kaam Karta Hai? (src/twin.py)")
    pdf.para(
        "Digital Twin ek synthetic market simulator hai jo historical data ke statistical regimes ko preserve karte hue naye realistic "
        "market paths generate karta hai. Agar RL agent sirf ek historical path (2009-2018) par train ho, to woh us ek path ko memorize kar leta hai. "
        "Digital Twin is overfitting ko khatam karta hai:"
    )
    pdf.bullet("Regime Identification", "Historical returns aur volatility ko dekh kar har din ko market regimes (Bull, Sideways, High-Vol Crash) mein classify kiya jata hai.")
    pdf.bullet("Regime-Switching Block Bootstrap", "Contiguous multi-day blocks ko regime transition probabilities ke hisaab se sample kiya jata hai, jisse volatility clustering aur cross-asset correlations zinda rehte hain.")
    pdf.bullet("Training Augmentation (twin_prob = 0.30)", "Training ke dauran 30% episodes real D1/D2 ki jagah 1200-day synthetic Digital Twin paths (stress=True aur stress=False) par chalte hain.")
    pdf.bullet("Crash Stress Testing (T = 310)", "Evaluation mein 8 alag synthetic Crash Stress paths (stress=True, 310 days) par model ko test kiya jata hai taaki verify ho ki severe crash mein bhi 0 margin calls aayein.")

    pdf.example_box(
        "Example: Digital Twin Training vs Crash Stress",
        "Maan lo real Dataset 1 Train (2009-2018) mein zyada tar bull market tha. Agar PPO sirf uspar train hota, to woh hamesha 2.0x leverage "
        "rakhna seekh leta. Jab MarsMetaEnv 30% chance se stress=True Digital Twin episode chunta hai jahan achanak -25% crash aata hai, "
        "tab PPO ko penalty lagti hai aur woh seekh jata hai ki vol_ratio spike hote hi target_lev ko 2.0x se 0.7x par girana hai."
    )

    # LAYER 2
    pdf.sec_title("4. Layer 2: Causal Core-Satellite Unit Weight Engine (src/fusion_model.py)")
    pdf.para(
        "compute_core_sat_units(panel, hold_days=12, top_frac=0.35) har 12 trading days mein do unit-sum portfolios (sum = 1.0) banata hai: "
        "ek stable Core Bedrock aur ek high-alpha Satellite. Har signal strict causal lags (c[t-3]/c[t-60], c[t-5]/c[t-120]) use karta hai."
    )
    pdf.sub_title("4.1 Core Bedrock (w_core[t]): 60% Equal-Weight + 40% Inverse-Volatility")
    pdf.para(
        "Pichle 20 din ke log-returns (lr20) se har stock ki annualized volatility (tot_vol = std(lr20)*sqrt(252)) nikali jati hai, "
        "use [0.10, 1.50] mein clip karke inverse (1/tot_vol) liya jata hai. Phir 60% Equal-Weight (1/N) aur 40% Inverse-Vol ko blend "
        "kiya jata hai. Iska kaam hai portfolio ko broad diversification aur low drawdown anchor dena."
    )
    pdf.sub_title("4.2 Alpha Satellite (w_sat[t]): Multi-Horizon Sortino + 52-Week High Momentum")
    pdf.bullet("Fast Sortino Signal (50% weight)", "s_fast = (0.45 * r60 + 0.55 * r120) / downside_vol. Yeh un stocks ko upar rakhta hai jo 3-6 mahine mein kam downside risk ke saath return de rahe hain.")
    pdf.bullet("Slow 52w-High Signal (50% weight)", "s_slow = (0.60 * r120 + 0.40 * r250) * (c[t] / max_250d) / tot_vol. Yeh institutional trend-persistence (52-week high ke paas strong stocks) pakadta hai.")
    pdf.bullet("Cross-Sectional Z-Score & Top-35% Rank-Tilt", "Dono signals ko cross-sectionally standardize karke 50-50 average kiya jata hai. Sirf top 35% (pct > 0.65) stocks ko linear rank weight milta hai; baaki 65% ko 0 weight.")

    pdf.example_box(
        "Numerical Example: Core vs Satellite on 4 Stocks (Rebalance Day t)",
        "Maan lo 4 stocks hain: Stock A (low vol 15%, strong Sortino rank=1.00), Stock B (vol 20%, rank=0.67), Stock C (vol 30%, rank=0.33), Stock D (high vol 45%, rank=0.00).\n"
        "1) Core: Equal-Weight = [0.25, 0.25, 0.25, 0.25]. Inv-Vol weights ~ [0.39, 0.29, 0.19, 0.13]. Blend (60/40) = [0.306, 0.266, 0.226, 0.202].\n"
        "2) Satellite (top_frac=0.35 -> cutoff 0.65): Stock A gets (1.00-0.65)=0.35, Stock B gets (0.67-0.65)=0.02, C & D get 0. Normalized: w_sat = [0.946, 0.054, 0.0, 0.0].\n"
        "3) Spread Signal: std(w_sat - w_core) * sqrt(4) batata hai ki Satellite Core se kitna alag bet le raha hai."
    )

    # LAYER 3 (RL DEEP DIVE)
    pdf.sec_title("5. Layer 3: Reinforcement Learning Deep Dive (CMDP + PPO + Control Variate)")
    pdf.para(
        "Yahan sirf 'RL' nahi, balki 5 specific advanced RL concepts ek saath kaam karte hain. Har concept ka matlab aur role neeche hai:"
    )

    pdf.sub_title("5.1 Concept 1: MDP vs. CMDP (Constrained Markov Decision Process)")
    pdf.para(
        "Standard MDP mein agent sirf cumulative reward maximize karta hai: max E[sum gamma^t * r_t]. Trading mein iska khatra yeh hai ki "
        "agent zyada return ke lalach mein 2.0x leverage le kar Margin Call kha sakta hai. CMDP isme hard safety constraints add karta hai: "
        "E[margin_calls] <= 0.001 aur E[dd_excess] <= 0.01 (16% drawdown budget). Is constrained problem ko solve karne ke liye "
        "Lagrangian relaxation use hota hai jahan penalty weights (mu_margin, mu_dd) fixed nahi rehte, balki rollout ke baad Dual Ascent se update hote hain:"
    )
    pdf.bullet("mu_margin update", "mu_margin = clip(mu_margin + 200.0 * (mean_margin_calls - 0.001) * 0.01, 0.0, 5.0)")
    pdf.bullet("mu_dd update", "mu_dd = clip(mu_dd + 10.0 * (mean_dd_excess - 0.01) * 0.1, 0.0, 2.5)")

    pdf.sub_title("5.2 Concept 2: PPO (Proximal Policy Optimization) Actor-Critic")
    pdf.para(
        "Hamne Stable-Baselines3 ka PPO algorithm use kiya hai with MlpPolicy [64, 64] (2 hidden layers of 64 neurons each). "
        "PPO ek On-Policy Actor-Critic algorithm hai jo policy update ko ek 'trust region' (clip_range = 0.2) ke andar rakhta hai taaki "
        "noisy financial returns ki wajah se policy ek dum crash na ho. Key hyperparameters: n_steps=1024, batch_size=128, n_epochs=6, "
        "gamma=0.99, gae_lambda=0.95 (Generalized Advantage Estimation), learning_rate=1.5e-4, ent_coef=0.005 (exploration ke liye)."
    )

    pdf.sub_title("5.3 Concept 3: 15-Dim State Space & 3-Dim Action Space")
    pdf.para(
        "build_meta_obs() har din ek 15-dim vector banata hai: [9 market features panel.mkt[t]] + [vol_ratio = vol20/vol60 - 1, "
        "conf_q/3, gross_exposure/2, drawdown*5, core_sat_spread, dispersion]. Iske jawab mein PPO 3 numbers [-1, +1]^3 deta hai "
        "jinhe decode_meta_action() map karta hai:"
    )
    pdf.bullet("alpha_mix in [0.15, 0.85]", "Kitna Core (1-alpha) aur kitna Alpha Satellite (alpha) rakhna hai.")
    pdf.bullet("target_lev in [0.65, 2.00]", "Kitna gross leverage target karna hai (defensive 0.65x se aggressive 2.00x tak).")
    pdf.bullet("guard_budget in [2.6%, 6.8%]", "Conformal guard ka daily 1-day VaR/loss budget kitna rakhna hai.")

    pdf.sub_title("5.4 Concept 4: Asymmetric EMA Smoothing")
    pdf.para(
        "Market crash achanak aata hai, lekin recovery dheere hoti hai. Agar leverage turant upar-neeche ho to massive transaction cost lagega. "
        "Isliye target_lev par Asymmetric Exponential Moving Average (EMA) lagta hai: jab leverage ghatana ho (lev_raw < lev_state), "
        "eta_down = 0.50 (2x fast deleveraging!); jab badhana ho, eta_up = 0.25 (gradual releveraging!). alpha_mix par alpha_ema = 0.25 lagta hai."
    )

    pdf.example_box(
        "Example: Asymmetric EMA & Control-Variate Reward in Action",
        "1) Asymmetric EMA: Maan lo current lev_state = 1.60x hai aur crash signal dekh kar PPO lev_raw = 0.80x bolta hai. Kyunki 0.80 < 1.60, "
        "eta_down = 0.50 lagega -> new lev_state = 0.50*1.60 + 0.50*0.80 = 1.20x (ek din mein 0.40x cut!). Agar agle din PPO 1.60x wapas maange, "
        "to eta_up = 0.25 lagega -> 0.75*1.20 + 0.25*1.60 = 1.30x (sirf +0.10x rise, zero whipsaw!).\n"
        "2) Control-Variate Reward: cv_reward = raw_reward - 30.0 * ew_lr[t]. Agar market (EW) +2% upar gaya aur agent bhi +2% kamaya, to "
        "agent ko koi free credit nahi milta (cv_reward ~ 0). Credit tabhi milta hai jab agent risk-adjusted alpha ya crash protection de!"
    )

    pdf.sub_title("5.5 Concept 5: 3-Seed Ensemble & Strict Validation Selection")
    pdf.para(
        "RL training stochastic hoti hai, isliye 3 alag random seeds (s0, s1, s2) ko 40,000 steps (4 parallel DummyVecEnv) par train kiya jata hai. "
        "Har 8,000 steps par D1-Val + D2-Val (2019-2020) par validate karke best checkpoint save hota hai (s0: 24k, s1: 24k, s2: 16k). "
        "Test/Live inference par teeno models ke deterministic actions ka average liya jata hai -- isse variance ghatti hai aur stability badhti hai."
    )

    # LAYER 4
    pdf.sec_title("6. Layer 4: Dynamic Conformal Exposure Guard (Hard Safety Layer)")
    pdf.para(
        "RL policy kitni bhi acchi ho, tail-risk events mein neural network overconfident ho sakta hai. Isliye execution se pehle ek "
        "mathematically guaranteed Conformal Prediction safety layer lagti hai: apply_conformal_guard(w_target, panel, t, guard_budget)."
    )
    pdf.bullet("EWMA Covariance (Sigma_t)", "Decay factor lambda = 0.94 se daily portfolio variance (w^T * Sigma_t * w) nikali jati hai.")
    pdf.bullet("Rolling Conformal Quantile (q_t)", "Pichle 250 din ke realized volatility residuals ka 95th percentile quantile q_t calculate hota hai. Agar normal distribution fail ho (fat tails!), to q_t automatically 1.96 se badh kar ~2.5-3.2 ho jata hai.")
    pdf.bullet("Hard Scaling Inequality", "bound = q_t * sqrt(w_target^T * Sigma_t * w_target). Agar bound > guard_budget, to w_final = w_target * (guard_budget / bound). Yeh guard kabhi leverage badhata nahi (scale <= 1.0).")

    pdf.example_box(
        "Numerical Example: Conformal Guard Preventing Margin Call",
        "Maan lo PPO ne 1.80x leverage par w_target diya aur guard_budget = 0.045 (4.5% 1-day loss limit) set kiya.\n"
        "- Normal Market: portfolio daily vol = 1.2%, q_t = 2.0 -> bound = 2.0 * 0.012 = 2.4% <= 4.5% -> scale = 1.0 (full 1.80x allowed).\n"
        "- Crisis Spike: portfolio daily vol = 3.0%, fat-tail q_t = 2.5 -> bound = 2.5 * 0.030 = 7.5% > 4.5% -> scale = 0.045 / 0.075 = 0.60!\n"
        "Result: Guard automatically 1.80x ko turant 1.08x par scale-down kar dega -- zero human intervention, zero margin call!"
    )

    # LAYER 5 & 6
    pdf.sec_title("7. Layer 5 & 6: MarginTradingEnv Simulator & Audited Results")
    pdf.para(
        "Har strategy (Base Paper EW-1x, EW-2x, aur MARS-Fusion RL) bilkul same institutional simulator MarginTradingEnv par test hoti hai: "
        "next-open execution, 0.1% commission + 2 bps slippage, 0.5%/yr short borrow fee, 4%/yr margin loan interest, 40% equity risk-band, "
        "aur 30% margin-call threshold (forced deleverage back to 50% equity)."
    )

    pdf.clean_table(
        ["Dataset (Realistic 1x Cost)", "Model", "Acc Ret", "Ann Ret", "Sharpe", "Max DD", "Margin Calls"],
        [
            ("D1 (28 DJIA Test)", "Base Paper EW-1x", "+49.82%", "14.05%", "0.862", "-21.09%", "0"),
            ("D1 (28 DJIA Test)", "MARS-Fusion RL", "+48.06%", "13.61%", "0.729", "-23.83%", "0"),
            ("D2 (Top 30 Test)", "Base Paper EW-1x", "+74.05%", "19.75%", "0.994", "-25.50%", "0"),
            ("D2 (Top 30 Test)", "MARS-Fusion RL", "+99.23%", "25.12%", "1.029", "-30.01%", "0"),
            ("D3 (Live Unseen 23-26)", "Base Paper EW-1x", "+112.34%", "24.22%", "1.477", "-20.09%", "0"),
            ("D3 (Live Unseen 23-26)", "MARS-Fusion RL", "+147.82%", "29.87%", "1.350", "-26.58%", "0"),
        ],
        [44, 38, 22, 20, 20, 22, 24],
    )

    pdf.para(
        "Verification: 1x / 2x / 3x Cost Stress par bhi teeno datasets mein 0 Margin Calls aaye (3x cost par bhi +24.07%, +66.09%, +98.36% "
        "positive return), 8 Twin Crash Paths (T=310) par 0 Margin Calls, aur pytest tests/ -v mein 12/12 unit tests PASS hue."
    )

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    pdf.output(out_pdf)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    png_path = os.path.join(root, "reports", "MARS_Fusion_Broad_Architecture.png")
    pdf_path = os.path.join(root, "reports", "MARS_FUSION_DEEP_TECHNICAL_HINGLISH_GUIDE.pdf")
    generate_broad_diagram(png_path)
    build_deep_pdf(png_path, pdf_path)
    print(f"Generated Broad PNG: {png_path}")
    print(f"Generated Deep Hinglish PDF: {pdf_path}")
