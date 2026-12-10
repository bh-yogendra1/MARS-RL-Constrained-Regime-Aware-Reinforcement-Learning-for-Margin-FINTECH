"""Generate a clean, research-grade Framework Architecture Diagram (no hardware clutter) and Hinglish PDF."""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from fpdf import FPDF


def _box(
    ax, x, y, w, h, title, lines=None,
    fc="#FFFFFF", ec="#94A3B8", lw=1.4, ls="-",
    title_color="#0F172A", body_color="#334155",
    title_fs=10.5, body_fs=8.5, zorder=2,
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
            color=body_color, linespacing=1.38, zorder=zorder + 1,
        )


def _arrow(ax, x1, y1, x2, y2, color="#64748B", lw=1.6):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw),
        zorder=5,
    )


def generate_framework_diagram(out_png: str) -> None:
    fig, ax = plt.subplots(figsize=(18.0, 13.5), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 13.5)
    ax.axis("off")

    ax.text(
        0.55, 13.18,
        "MARS-FUSION RL: COMPLETE RESEARCH FRAMEWORK & COMPONENT ARCHITECTURE",
        ha="left", va="top", fontsize=16.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.55, 12.78,
        "Constrained Regime-Aware Meta-RL Framework: Causal Data -> Digital Twin -> Core-Satellite -> CMDP PPO Ensemble -> Conformal Guard -> Margin Simulator",
        ha="left", va="top", fontsize=10.0, color="#475569",
    )

    # LAYER 1: DATA & DIGITAL TWIN (Pure Framework Inputs)
    _box(
        ax, 0.55, 10.65, 16.90, 1.85,
        "LAYER 1: CAUSAL DATA PIPELINE & SYNTHETIC DIGITAL TWIN",
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 10.82, 8.15, 1.28,
        "1A. Point-in-Time Market Panel (src/data.py)",
        [
            "• Multi-universe datasets: D1 (28 DJIA, N=12), D2 (Top 30, N=20), & Unseen Live D3 (2023-2026, N=10)",
            "• Strict causal indexing (zero look-ahead leakage) with clean Train / Validation / Test splits",
            "• Precomputes market regime state, rolling volatility, and covariance tensors",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )
    _box(
        ax, 9.13, 10.82, 8.10, 1.28,
        "1B. Regime-Switching Digital Twin (src/twin.py)",
        [
            "• Markov Regime-Switching Block-Bootstrap generator (Bull, Sideways, & High-Vol Crisis regimes)",
            "• Augments RL training episodes (twin_prob = 0.30) to prevent overfitting to historical bull runs",
            "• Generates 8 dedicated synthetic Crash Stress scenarios (T=310) for tail-risk evaluation",
        ],
        fc="#F8FAFC", ec="#CBD5E1", zorder=2,
    )

    _arrow(ax, 4.85, 10.65, 4.85, 10.22)
    _arrow(ax, 13.18, 10.65, 13.18, 10.22)

    # LAYER 2: PORTFOLIO REPRESENTATION & STATE ENCODING
    _box(
        ax, 0.55, 8.22, 16.90, 2.00,
        "LAYER 2: CAUSAL PORTFOLIO REPRESENTATION & DIMENSION-INVARIANT STATE ENCODER (src/fusion_model.py)",
        fc="#FFFFFF", ec="#0284C7", lw=1.7, title_color="#0369A1", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 8.38, 5.35, 1.42,
        "2A. Core Bedrock Anchor (Low Turnover)",
        [
            "• Equal-Weight + Inverse-Volatility diversified anchor",
            "• Rebalanced on a 12-day low-churn schedule",
            "• Provides stability & downside protection in choppy markets",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 6.33, 8.38, 5.55, 1.42,
        "2B. Multi-Horizon Alpha Satellite",
        [
            "• Combines medium-term & long-term trend strength",
            "• Rank-tilts toward top 35% strongest assets every 12 days",
            "• Captures bull-market alpha without high-frequency churn",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )
    _box(
        ax, 12.08, 8.38, 5.15, 1.42,
        "2C. Dimension-Invariant State Encoder",
        [
            "• Compresses N-asset universe into fixed 15-dim state vector",
            "• Encodes regime, vol ratio, dispersion, spread & risk state",
            "• Enables zero-shot transfer across N=12, N=20, & N=10",
        ],
        fc="#F0F9FF", ec="#7DD3FC", zorder=2,
    )

    _arrow(ax, 3.45, 8.22, 3.45, 7.78)
    _arrow(ax, 9.10, 8.22, 9.10, 7.78)
    _arrow(ax, 14.65, 8.22, 14.65, 7.78)

    # LAYER 3: CONSTRAINED META-RL CONTROLLER (CMDP PPO ENSEMBLE)
    _box(
        ax, 0.55, 4.88, 16.90, 2.90,
        "LAYER 3: CONSTRAINED REGIME-AWARE META-RL CONTROLLER (CMDP PPO 3-SEED ENSEMBLE)",
        fc="#F8FAFC", ec="#334155", lw=1.8, title_color="#0F172A", title_fs=11.0, zorder=1,
    )
    _box(
        ax, 0.78, 5.95, 5.35, 1.42,
        "3A. Meta-RL Environment (MarsMetaEnv)",
        [
            "• Custom Gymnasium environment wrapping MarginTradingEnv",
            "• Observes 15-dim universal state (independent of asset count N)",
            "• Outputs 3 continuous meta-controls per day",
            "• Trains jointly on D1 + D2 + Digital Twin paths",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 6.33, 5.95, 5.35, 1.42,
        "3B. PPO Actor-Critic (3-Seed Ensemble)",
        [
            "• Proximal Policy Optimization (PPO) with MLP [64, 64] Actor-Critic",
            "• Clipped Surrogate Objective + Generalized Advantage Estimation",
            "• 3 independent seeds (s0, s1, s2) selected strictly on Val score",
            "• Deterministic ensemble averaging at inference for stability",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 11.88, 5.95, 5.35, 1.42,
        "3C. 3-Dim Meta-Control Action Space",
        [
            "• 1) alpha_mix [0.15, 0.85]: Core vs Alpha Satellite blend",
            "• 2) target_lev [0.65, 2.00]: Dynamic gross leverage target",
            "• 3) guard_budget [2.6%, 6.8%]: Adaptive daily risk limit",
        ],
        fc="#FFFFFF", ec="#94A3B8", zorder=2,
    )
    _box(
        ax, 0.78, 5.02, 8.15, 0.82,
        "3D. Control-Variate Reward & Lagrangian Dual Ascent",
        [
            "• Control-Variate Reward: subtracts market-beta baseline so PPO learns pure regime timing",
            "• CMDP Dual Ascent: dynamically updates margin & drawdown constraint penalties during training",
        ],
        fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E", body_color="#713F12", zorder=2,
    )
    _box(
        ax, 9.13, 5.02, 8.10, 0.82,
        "3E. Asymmetric EMA Filter & Target Portfolio Synthesis",
        [
            "• Asymmetric EMA: deleverages 2x faster in downturns than releveraging in recoveries",
            "• Synthesizes final target weights from smoothed alpha_mix and target_lev",
        ],
        fc="#ECFDF5", ec="#059669", title_color="#065F46", body_color="#064E3B", zorder=2,
    )

    _arrow(ax, 9.00, 4.88, 9.00, 4.42)

    # LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD
    _box(
        ax, 0.55, 3.18, 16.90, 1.24,
        "LAYER 4: DYNAMIC CONFORMAL EXPOSURE GUARD (Hard Daily Safety Layer)",
        [
            "• Distribution-free Conformal Prediction risk bound using rolling 250-day 95% quantile and EWMA covariance",
            "• Strictly scales DOWN gross exposure whenever projected 1-day risk exceeds the policy's guard_budget (never increases leverage)",
        ],
        fc="#EBF5FF", ec="#2563EB", lw=2.0, title_color="#1E3A8A", body_color="#1E40AF", title_fs=11.0, body_fs=8.8, zorder=2,
    )

    _arrow(ax, 9.00, 3.18, 9.00, 2.75)

    # LAYER 5: MARGIN ACCOUNT SIMULATOR
    _box(
        ax, 0.55, 1.48, 16.90, 1.27,
        "LAYER 5: REALISTIC MARGIN ACCOUNT SIMULATOR (src/margin_env.py -> MarginTradingEnv)",
        [
            "• Next-open order execution with realistic friction: 0.1% commission + 2 bps slippage + 0.5%/yr borrow fee + 4%/yr margin loan",
            "• Enforces 40% equity risk-band restriction & 30% margin-call liquidation (restoring to 50% equity) identically for all models",
        ],
        fc="#FFFFFF", ec="#64748B", lw=1.6, title_fs=11.0, body_fs=8.8, zorder=2,
    )

    # Feedback Loop Arrow (Layer 5 -> Layer 3)
    ax.plot([0.55, 0.25, 0.25], [2.11, 2.11, 6.65], color="#2563EB", lw=1.7, zorder=4)
    _arrow(ax, 0.25, 6.65, 0.78, 6.65, color="#2563EB", lw=1.7)
    ax.text(
        0.15, 4.38, "Daily Portfolio Feedback (gross exposure, drawdown)",
        rotation=90, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1D4ED8",
    )

    _arrow(ax, 9.00, 1.48, 9.00, 1.08)

    # LAYER 6: EVALUATION & VERIFICATION
    _box(
        ax, 0.55, 0.18, 16.90, 0.90,
        "LAYER 6: MULTI-DATASET BENCHMARKING, STRESS TESTING & VERIFICATION",
        [
            "• Evaluated on D1, D2 & Unseen D3 (Paper 0.1% & Real 1x/2x/3x Cost Stress) + 8 Twin Crash Paths -> 0 Margin Calls | 12/12 unit tests PASS",
        ],
        fc="#F0FDF4", ec="#16A34A", lw=1.6, title_color="#14532D", body_color="#166534", title_fs=10.8, body_fs=8.6, zorder=2,
    )

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout(pad=0.30)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


class FrameworkGuidePDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 5, "MARS-Fusion RL: Research Framework & RL Architecture Guide (Hinglish)", align="L")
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
        full = f"- {lead}: {text}"
        self.set_font("Helvetica", "", 9.3)
        lines = self.multi_cell(self.w - self.l_margin - self.r_margin - 4, 5.0, full, dry_run=True, output="LINES")
        self.ensure_space(len(lines) * 5.0 + 2)
        self.set_x(self.get_x() + 3)
        self.set_text_color(15, 23, 42)
        self.set_font("Helvetica", "B", 9.3)
        self.write(5.0, f"- {lead}: ")
        self.set_font("Helvetica", "", 9.3)
        self.set_text_color(31, 41, 55)
        self.multi_cell(0, 5.0, text)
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


def build_framework_pdf(png_path: str, out_pdf: str) -> None:
    pdf = FrameworkGuidePDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)

    # PAGE 1: COVER & RESEARCH FRAMEWORK STACK
    pdf.add_page()
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 44, style="F")
    pdf.set_xy(14, 11)
    pdf.set_font("Helvetica", "B", 17.5)
    pdf.set_text_color(255, 255, 255)
    pdf.multi_cell(182, 8.5, "MARS-FUSION RL: FRAMEWORK & ALGORITHMIC ARCHITECTURE")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10.2)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 6, "Clean Research Framework Guide: Models, RL Algorithms, Libraries & System Design in Hinglish")
    pdf.set_y(52)

    pdf.sec_title("1. Framework Overview & Core ML/RL Stack")
    pdf.para(
        "Yeh document MARS-Fusion RL ke pure research aur algorithmic framework ko explain karta hai -- bina kisi hardware/server "
        "clutter ke aur bina raw finance equation spam ke. Har layer ek clear software aur machine-learning responsibility handle karti hai."
    )

    pdf.clean_table(
        ["Layer", "Framework Component", "Libraries / Algorithms Used"],
        [
            ("Layer 1", "Causal Data Panel & Digital Twin", "Pandas, NumPy, Markov Regime-Switching Block Bootstrap (src/data.py, src/twin.py)"),
            ("Layer 2", "Portfolio Representation & State Encoder", "Vectorized NumPy causal precompute + 15-dim Shape-Decoupling Adapter (src/fusion_model.py)"),
            ("Layer 3", "CMDP PPO Meta-RL Ensemble", "Gymnasium, Stable-Baselines3 PPO (PyTorch Actor-Critic MLP [64,64]), GAE, Dual Ascent"),
            ("Layer 4", "Dynamic Conformal Risk Guardrail", "Distribution-free Rolling Conformal Quantile + EWMA Covariance Post-Policy Clamp"),
            ("Layer 5", "Margin Account Simulator", "Discrete-time Finite State Machine (MarginTradingEnv) with feedback loop"),
            ("Layer 6", "Benchmarking & Automated Verification", "Multi-dataset evaluation, 8 Twin Crash Stress paths, Pytest (12/12 unit tests)"),
        ],
        [22, 64, 104],
    )

    # PAGE 2: BROAD LANDSCAPE ARCHITECTURE DIAGRAM
    pdf.add_page(orientation="L")
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, "2. Complete Research Framework Blueprint (Every Layer & Sub-Component)", new_x="LMARGIN", new_y="NEXT")
    pdf.image(png_path, x=10, y=22, w=277)

    # PAGE 3+: LAYER-BY-LAYER HINGLISH EXPLANATION WITH EXAMPLES
    pdf.add_page(orientation="P")

    pdf.sec_title("3. Layer 1: Causal Data Pipeline & Regime-Switching Digital Twin")
    pdf.sub_title("1A. Point-in-Time Market Panel (src/data.py)")
    pdf.para(
        "Framework ke input par teen alag-alag market universes hain: D1 (N=12), D2 (N=20), aur unseen D3 (N=10). Panel module "
        "strict causal slicing enforce karta hai -- matlab time step t par sirf past observations access ho sakte hain, future "
        "data bilkul invisible rehta hai. Sabhi datasets ko clean Train / Validation / Test splits mein divide kiya jata hai."
    )
    pdf.sub_title("1B. Regime-Switching Digital Twin (src/twin.py)")
    pdf.para(
        "Digital Twin ek synthetic environment generator hai jo Markov Regime-Switching Block-Bootstrap algorithm use karta hai. "
        "Yeh real data se Bull, Sideways, aur High-Vol Crisis regimes seekh kar naye synthetic market paths banata hai. Training ke "
        "dauran 30% episodes (twin_prob = 0.30) in synthetic paths par chalte hain taaki RL model sirf ek historical path memorize na kare."
    )

    pdf.sec_title("4. Layer 2: Portfolio Representation & Shape-Decoupling State Encoder")
    pdf.sub_title("2A & 2B. Core Bedrock + Alpha Satellite Representation")
    pdf.para(
        "High-dimensional RL (jahan neural net seedha har stock ka weight predict kare) mein bahut zyada noise aur turnover hota hai. "
        "Isliye framework pehle do clean, low-churn portfolio representations precompute karta hai: ek stable diversified Core Bedrock "
        "aur ek trend-following Alpha Satellite. Dono har 12 days mein causal tareeke se update hote hain."
    )
    pdf.sub_title("2C. Dimension-Invariant State Encoder (Adapter Pattern)")
    pdf.para(
        "Software architecture ke hisaab se yeh ek Adapter Layer hai. Chahe universe mein 10 stocks hon, 12 hon, ya 20 hon, State Encoder "
        "poore market aur portfolio state ko hamesha ek fixed 15-dimensional vector mein compress karta hai. Is wajah se hamara neural "
        "network kisi bhi asset count N par bina retrain kiye chal sakta hai."
    )

    pdf.example_box(
        "Example: Shape-Decoupling Adapter in Action",
        "Maan lo aapne model ko D1 (12 stocks) aur D2 (20 stocks) par train kiya. Jab aap use unseen D3 (10 stocks) par run karte hain, "
        "State Encoder D3 ke 10 stocks ka volatility ratio, dispersion, aur portfolio drawdown nikal kar wahi exact 15-dim tensor banata hai -- "
        "isliye PyTorch model ka input layer (15 neurons) bina kisi error ke turant kaam karta hai."
    )

    pdf.sec_title("5. Layer 3: CMDP PPO Meta-RL Controller Ensemble")
    pdf.para(
        "Yeh framework ka core AI decision-making engine hai. Isme standard RL ke upar 4 advanced RL mechanisms use hue hain:"
    )
    pdf.bullet("1. Custom Gymnasium Environment (MarsMetaEnv)", "Standard gym.Env interface (reset/step) implement karta hai aur MarginTradingEnv ko wrap karta hai. Observation space Box(-5, 5, (15,)) aur Action space Box(-1, 1, (3,)) hai.")
    pdf.bullet("2. PPO Actor-Critic (Stable-Baselines3)", "Proximal Policy Optimization (PPO) ek On-Policy Actor-Critic algorithm hai. Actor MLP [64, 64] policy actions nikalta hai aur Critic MLP [64, 64] state value estimate karta hai. Clipped surrogate objective (clip=0.2) aur GAE (gamma=0.99, lambda=0.95) training ko stable rakhte hain.")
    pdf.bullet("3. Control-Variate Reward & CMDP Dual Ascent", "Normal MDP sirf reward badhata hai; CMDP (Constrained MDP) Lagrangian dual multipliers (mu_margin, mu_dd) ke through safety constraints enforce karta hai. Control-variate reward market-beta noise ko hata kar PPO ko pure regime timing sikhata hai.")
    pdf.bullet("4. Asymmetric EMA & 3-Seed Ensemble", "3 independent seeds (s0, s1, s2) train hote hain aur validation score par best checkpoint save hota hai. Inference par teeno ka average action liya jata hai, aur Asymmetric EMA crash mein 2x tez deleverage karta hai.")

    pdf.sec_title("6. Layer 4, 5 & 6: Conformal Guardrail, Simulator & Verification")
    pdf.bullet("Layer 4 -- Dynamic Conformal Exposure Guard", "Neural network ke output par blind trust karne ke bajaye ek deterministic Guardrail Pattern lagta hai. Agar portfolio ka estimated 1-day risk policy ke guard_budget se zyada ho, to yeh automatically exposure scale-down karta hai.")
    pdf.bullet("Layer 5 -- MarginTradingEnv (Finite State Machine)", "Yeh discrete-time simulator order execution, realistic costs, aur 40%/30% margin rules ko track karta hai, aur har step ke baad updated gross exposure aur drawdown wapas Layer 3 ko feedback deta hai.")
    pdf.bullet("Layer 6 -- Evaluation & Pytest Suite", "Poora framework D1, D2, unseen D3, 1x/2x/3x cost stress, aur 8 synthetic crash paths par verify hota hai, saath hi 12/12 automated pytest unit tests code integrity ensure karte hain.")

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    pdf.output(out_pdf)


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    png_path = os.path.join(root, "reports", "MARS_Fusion_CS_System_Architecture.png")
    pdf_path = os.path.join(root, "reports", "MARS_FUSION_CS_SYSTEM_ARCHITECTURE_GUIDE.pdf")
    generate_framework_diagram(png_path)
    build_framework_pdf(png_path, pdf_path)
    print(f"Generated Framework PNG: {png_path}")
    print(f"Generated Framework PDF: {pdf_path}")
