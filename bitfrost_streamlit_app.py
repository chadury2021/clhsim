import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dataclasses import dataclass
from typing import Dict, List, Tuple
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="BitFrost Clearinghouse Simulator",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
    h1 {
        color: #1e40af;
    }
    h2 {
        color: #3b82f6;
    }
    .highlight-box {
        background-color: #eff6ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3b82f6;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# MATHEMATICAL MODEL DOCUMENTATION
# ============================================================================

def render_mathematical_model():
    st.header("📐 Mathematical Model")

    st.markdown("""
    ## 1. Revenue Model

    The BitFrost clearinghouse generates revenue through three primary mechanisms:

    ### Core Revenue Formula
    """)

    st.latex(r"""
    R = V \times [\phi(\eta + \theta) + (1 - \phi) \times \alpha \times f_{venue}]
    """)

    st.markdown("""
    **Where:**
    - $R$ = Total revenue per unit volume
    - $V$ = Trading volume
    - $\phi$ = Internalization ratio (proportion of trades matched internally)
    - $\eta$ = Internal spread capture (basis points)
    - $\theta$ = Funding carry differential (basis points per day)
    - $\alpha$ = Protocol fee share (HIP-3 deployer split)
    - $f_{venue}$ = External venue fees (basis points)

    ### Revenue Components Breakdown

    **1. Internalized Revenue:**
    """)

    st.latex(r"""
    R_{internal} = V \times \phi \times (\eta + \theta)
    """)

    st.markdown("""
    For trades matched internally, BitFrost captures:
    - Bid-ask spread ($\eta$) without paying venue fees
    - Funding rate differential ($\theta$) from cross-venue positions

    **2. External Revenue (HIP-3):**
    """)

    st.latex(r"""
    R_{external} = V \times (1 - \phi) \times \alpha \times f_{venue}
    """)

    st.markdown("""
    For externally routed trades, BitFrost earns a share of fees from HIP-3 deployed markets.

    ## 2. Capital Efficiency Model

    ### Portfolio Netting

    The core advantage of BitFrost is multilateral netting across venues:
    """)

    st.latex(r"""
    \rho = \frac{E_g - E_n}{E_g} = 1 - \frac{E_n}{E_g}
    """)

    st.markdown("""
    **Where:**
    - $\rho$ = Netting ratio
    - $E_g$ = Gross exposure (sum of absolute positions)
    - $E_n$ = Net exposure (after offsetting)

    ### Capital Multiplier
    """)

    st.latex(r"""
    M = \frac{1}{1 - \rho \times \epsilon}
    """)

    st.markdown("""
    **Where:**
    - $M$ = Capital efficiency multiplier
    - $\epsilon$ = Netting efficiency factor (typically 0.6-0.8)

    **Example:** If $\rho = 0.60$ and $\epsilon = 0.6$:
    """)

    st.latex(r"""
    M = \frac{1}{1 - 0.60 \times 0.6} = \frac{1}{0.64} = 1.56\times
    """)

    st.markdown("""
    This means each dollar of margin supports 1.56× more trading notional compared to isolated margining.

    ## 3. Margin Requirements

    ### Portfolio Margining Formula
    """)

    st.latex(r"""
    M_{required} = E_{effective} \times m_{initial}
    """)

    st.markdown("""
    **Where:**
    """)

    st.latex(r"""
    E_{effective} = E_g \times (1 - \rho \times \epsilon)
    """)

    st.markdown("""
    **Parameters:**
    - $m_{initial}$ = Initial margin ratio (typically 5%)
    - $m_{maintenance}$ = Maintenance margin ratio (typically 3%)

    **Margin Call Trigger:**
    """)

    st.latex(r"""
    \text{Margin Call if: } M_{posted} < M_{required}
    """)

    st.markdown("""
    ## 4. Funding Rate Arbitrage

    ### Perpetual Futures Funding

    Funding payments occur every 8 hours:
    """)

    st.latex(r"""
    P_{funding} = P_{position} \times r_{funding}
    """)

    st.markdown("""
    **Where:**
    - $P_{position}$ = Position size (positive = long, negative = short)
    - $r_{funding}$ = Funding rate (positive means longs pay shorts)

    ### Cross-Venue Funding Capture

    For positions at venues $i$ and $j$ with different funding rates:
    """)

    st.latex(r"""
    \Delta r = |r_i - r_j|
    """)

    st.markdown("""
    BitFrost captures this spread by taking offsetting positions:
    - Long at venue with negative funding (receive payment)
    - Short at venue with positive funding (receive payment)

    **Annualized Funding Yield:**
    """)

    st.latex(r"""
    Y_{funding} = (1 + \Delta r)^{1095} - 1
    """)

    st.markdown("""
    (1095 = 365 days × 3 funding periods per day)

    ## 5. Risk Waterfall Model

    ### Three-Tier Loss Absorption

    **Tier 1: User Margin**
    """)

    st.latex(r"""
    L_1 = M_{user}
    """)

    st.markdown("""
    **Tier 2: Insurance Pool**
    """)

    st.latex(r"""
    L_2 = I_{pool}
    """)

    st.markdown("""
    **Tier 3: HYPE Stake**
    """)

    st.latex(r"""
    L_3 = S_{HYPE}
    """)

    st.markdown("""
    **Total Risk Capacity:**
    """)

    st.latex(r"""
    L_{total} = L_1 + L_2 + L_3
    """)

    st.markdown("""
    ### Insurance Pool Accumulation
    """)

    st.latex(r"""
    \frac{dI}{dt} = \gamma \times P_{daily}
    """)

    st.markdown("""
    **Where:**
    - $\gamma$ = Insurance pool contribution ratio (typically 10% of profits)
    - $P_{daily}$ = Daily profit

    ## 6. Optimization Problems

    ### Optimal Internalization Ratio
    """)

    st.latex(r"""
    \phi^* = \arg\max_{\phi} R(\phi)
    """)

    st.markdown("""
    Subject to:
    - $0 \leq \phi \leq 1$
    - Risk constraints

    **Solution:** Internalize when $\eta + \theta > \alpha \times f_{venue}$

    ### Optimal Hedge Allocation
    """)

    st.latex(r"""
    \{h_1^*, h_2^*, ..., h_N^*\} = \arg\max \sum_{i=1}^{N} h_i \times (r_i - f_i + b_i)
    """)

    st.markdown("""
    Subject to:
    """)

    st.latex(r"""
    \sum_{i=1}^{N} h_i = H_{total}
    """)

    st.markdown("""
    **Where:**
    - $h_i$ = Hedge allocation at venue $i$
    - $r_i$ = Funding rate at venue $i$
    - $f_i$ = Fee at venue $i$
    - $b_i$ = Rebate at venue $i$
    - $H_{total}$ = Total hedge requirement

    ## 7. Sensitivity Analysis

    ### Revenue Sensitivity to Internalization
    """)

    st.latex(r"""
    \frac{\partial R}{\partial \phi} = V \times [(\eta + \theta) - \alpha \times f_{venue}]
    """)

    st.markdown("""
    ### Capital Efficiency Sensitivity to Netting
    """)

    st.latex(r"""
    \frac{\partial M}{\partial \rho} = \frac{\epsilon}{(1 - \rho \times \epsilon)^2}
    """)

    st.markdown("""
    This shows capital efficiency improves **quadratically** with netting ratio.

    ## 8. Key Assumptions & Constraints

    ### Model Assumptions
    1. **Liquidity:** Sufficient depth at all venues for hedge execution
    2. **Latency:** Sub-100ms routing between venues
    3. **Correlation:** Funding rates have ~70% correlation across venues
    4. **Slippage:** Proportional to volume with venue-specific factors
    5. **Counterparty Risk:** All participants post adequate margin

    ### Constraints
    """)

    st.latex(r"""
    \begin{align}
    & 0 \leq \phi \leq 1 \\
    & M_{posted} \geq m_{maintenance} \times E_{effective} \\
    & I_{pool} \geq \tau \times M_{total} \quad (\tau = 0.1-0.2) \\
    & |P_i| \leq P_{max} \quad \forall i
    \end{align}
    """)

    st.markdown("""
    ## 9. Performance Metrics

    ### Return on Equity (ROE)
    """)

    st.latex(r"""
    ROE = \frac{P_{net}}{E_{initial}} \times 100\%
    """)

    st.markdown("""
    ### Sharpe Ratio
    """)

    st.latex(r"""
    S = \frac{\mu_R - r_f}{\sigma_R}
    """)

    st.markdown("""
    **Where:**
    - $\mu_R$ = Mean daily return
    - $r_f$ = Risk-free rate
    - $\sigma_R$ = Standard deviation of returns

    ### Capital Efficiency Ratio
    """)

    st.latex(r"""
    CER = \frac{\text{Gross Notional}}{\text{Capital Deployed}}
    """)

    st.markdown("""
    Target: CER > 2.5× (vs 1× for isolated margining)
    """)

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class VenueConfig:
    name: str
    base_fee_bps: float
    maker_rebate_bps: float
    avg_funding_rate_bps: float
    funding_volatility: float
    latency_ms: float
    slippage_factor: float

@dataclass
class BitFrostConfig:
    initial_capital: float
    target_internalization_ratio: float
    internal_spread_bps: float
    hip3_fee_share: float
    maintenance_margin_ratio: float
    initial_margin_ratio: float
    insurance_pool_target_ratio: float
    hype_stake_amount: float
    operational_costs_daily: float

@dataclass
class RiskTier:
    name: str
    capacity: float
    current_balance: float
    yield_apy: float = 0.0

# ============================================================================
# SIMULATOR CLASS
# ============================================================================

class BitFrostSimulator:
    def __init__(self, config: BitFrostConfig, venues: List[VenueConfig]):
        self.config = config
        self.venues = {v.name: v for v in venues}

        # Financial state
        self.treasury_balance = config.initial_capital
        self.total_volume = 0.0
        self.total_fees_earned = 0.0
        self.total_fees_paid = 0.0
        self.total_funding_earned = 0.0

        # Position tracking
        self.participant_positions: Dict[str, Dict[str, float]] = {}
        self.net_positions_by_venue: Dict[str, float] = {v: 0.0 for v in self.venues}
        self.margin_posted: Dict[str, float] = {}

        # Risk management
        self.insurance_pool = RiskTier(
            name="Insurance Pool",
            capacity=config.initial_capital * 0.2,
            current_balance=config.initial_capital * 0.1,
            yield_apy=0.0
        )
        self.hype_stake = RiskTier(
            name="HYPE Stake (HIP-3)",
            capacity=config.hype_stake_amount,
            current_balance=config.hype_stake_amount,
            yield_apy=0.0
        )

        # Analytics
        self.daily_metrics: List[Dict] = []
        self.current_day = 0

    def add_participant(self, participant_id: str, initial_margin: float):
        self.participant_positions[participant_id] = {v: 0.0 for v in self.venues}
        self.margin_posted[participant_id] = initial_margin
        self.treasury_balance += initial_margin

    def execute_trade(self, participant_id: str, venue: str, size: float, 
                     internalized: bool = False) -> Dict:
        venue_config = self.venues[venue]
        notional = abs(size)

        # Update position
        self.participant_positions[participant_id][venue] += size
        self.net_positions_by_venue[venue] += size
        self.total_volume += notional

        # Calculate fees
        if internalized:
            fee_earned = notional * (self.config.internal_spread_bps / 10000)
            fee_paid = 0.0
        else:
            fee_paid = notional * (venue_config.base_fee_bps / 10000)
            fee_earned = fee_paid * self.config.hip3_fee_share

        net_fee = fee_earned - (fee_paid * (1 - self.config.hip3_fee_share) if not internalized else 0)

        self.total_fees_earned += fee_earned
        self.total_fees_paid += fee_paid
        self.treasury_balance += net_fee

        # Check margin
        required_margin = self._calculate_required_margin(participant_id)
        if self.margin_posted[participant_id] < required_margin:
            return {
                "status": "margin_call",
                "required": required_margin,
                "posted": self.margin_posted[participant_id]
            }

        return {
            "status": "success",
            "fee_earned": fee_earned,
            "fee_paid": fee_paid,
            "net_fee": net_fee
        }

    def _calculate_required_margin(self, participant_id: str) -> float:
        positions = self.participant_positions[participant_id]
        gross_exposure = sum(abs(pos) for pos in positions.values())
        net_exposure = abs(sum(positions.values()))

        netting_ratio = 1.0 - (net_exposure / gross_exposure) if gross_exposure > 0 else 0.0
        effective_exposure = gross_exposure * (1.0 - netting_ratio * 0.6)

        return effective_exposure * self.config.initial_margin_ratio

    def calculate_funding_payments(self) -> Dict:
        funding_details = {}
        total_funding = 0.0

        for venue_name, net_position in self.net_positions_by_venue.items():
            if abs(net_position) < 1e-6:
                continue

            venue = self.venues[venue_name]
            funding_rate = np.random.normal(
                venue.avg_funding_rate_bps / 10000,
                venue.funding_volatility
            )

            funding_payment = -net_position * funding_rate

            funding_details[venue_name] = {
                "net_position": net_position,
                "funding_rate_bps": funding_rate * 10000,
                "payment": funding_payment
            }

            total_funding += funding_payment

        self.total_funding_earned += total_funding
        self.treasury_balance += total_funding

        return {"total_funding": total_funding, "by_venue": funding_details}

    def calculate_netting_efficiency(self) -> Dict:
        gross_exposure = sum(abs(pos) for positions in self.participant_positions.values() 
                           for pos in positions.values())

        net_exposure_per_venue = sum(abs(net) for net in self.net_positions_by_venue.values())

        if gross_exposure < 1e-6:
            return {
                "gross_exposure": 0.0,
                "net_exposure": 0.0,
                "netting_ratio": 0.0,
                "capital_efficiency_multiplier": 1.0
            }

        netting_ratio = 1.0 - (net_exposure_per_venue / gross_exposure)
        capital_multiplier = 1.0 / (1.0 - netting_ratio * 0.6) if netting_ratio < 0.999 else 100.0

        return {
            "gross_exposure": gross_exposure,
            "net_exposure": net_exposure_per_venue,
            "netting_ratio": netting_ratio,
            "capital_efficiency_multiplier": capital_multiplier
        }

    def simulate_day(self, num_trades: int, avg_trade_size: float) -> Dict:
        self.current_day += 1
        day_start_balance = self.treasury_balance

        internalization_count = 0
        for _ in range(num_trades):
            if not self.participant_positions:
                break

            participant = np.random.choice(list(self.participant_positions.keys()))
            venue = np.random.choice(list(self.venues.keys()))
            size = np.random.normal(avg_trade_size, avg_trade_size * 0.3)
            size *= np.random.choice([-1, 1])

            internalized = np.random.random() < self.config.target_internalization_ratio
            if internalized:
                internalization_count += 1

            self.execute_trade(participant, venue, size, internalized)

        # Funding payments (3x per day)
        for _ in range(3):
            self.calculate_funding_payments()

        # Calculate netting
        netting = self.calculate_netting_efficiency()

        # Update insurance pool
        day_profit = self.treasury_balance - day_start_balance - self.config.operational_costs_daily
        if day_profit > 0:
            insurance_contribution = day_profit * 0.1
            self.insurance_pool.current_balance += insurance_contribution
            self.treasury_balance -= insurance_contribution

        self.treasury_balance -= self.config.operational_costs_daily

        daily_metric = {
            "day": self.current_day,
            "num_trades": num_trades,
            "internalization_ratio": internalization_count / num_trades if num_trades > 0 else 0,
            "daily_volume": num_trades * avg_trade_size,
            "treasury_balance": self.treasury_balance,
            "total_fees_earned": self.total_fees_earned,
            "total_funding_earned": self.total_funding_earned,
            "netting_ratio": netting["netting_ratio"],
            "capital_multiplier": netting["capital_efficiency_multiplier"],
            "gross_exposure": netting["gross_exposure"],
            "insurance_pool": self.insurance_pool.current_balance,
            "day_profit": day_profit
        }

        self.daily_metrics.append(daily_metric)
        return daily_metric

    def run_simulation(self, num_days: int, trades_per_day: int, avg_trade_size: float):
        for _ in range(num_days):
            self.simulate_day(trades_per_day, avg_trade_size)
        return pd.DataFrame(self.daily_metrics)

# ============================================================================
# STREAMLIT APP
# ============================================================================

def main():
    st.title("🌉 BitFrost Clearinghouse Economic Simulator")
    st.markdown("**Cross-Venue Derivatives Clearing with Portfolio Netting & HIP-3 Integration**")

    # Sidebar
    st.sidebar.header("⚙️ Configuration")

    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Dashboard", "📐 Mathematical Model", "🎮 Run Simulation", "📊 Results Analysis", "📚 Documentation"]
    )

    if page == "📐 Mathematical Model":
        render_mathematical_model()
        return

    # Configuration inputs in sidebar
    st.sidebar.subheader("Clearinghouse Config")

    initial_capital = st.sidebar.number_input(
        "Initial Capital ($)",
        min_value=1_000_000,
        max_value=100_000_000,
        value=10_000_000,
        step=1_000_000
    )

    internalization_ratio = st.sidebar.slider(
        "Target Internalization Ratio",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05
    )

    internal_spread_bps = st.sidebar.slider(
        "Internal Spread (bps)",
        min_value=0.5,
        max_value=3.0,
        value=1.0,
        step=0.1
    )

    hype_stake = st.sidebar.number_input(
        "HYPE Stake ($)",
        min_value=1_000_000,
        max_value=100_000_000,
        value=25_000_000,
        step=1_000_000
    )

    st.sidebar.subheader("Simulation Parameters")

    num_days = st.sidebar.slider(
        "Simulation Days",
        min_value=7,
        max_value=365,
        value=90,
        step=7
    )

    trades_per_day = st.sidebar.slider(
        "Trades per Day",
        min_value=50,
        max_value=1000,
        value=200,
        step=50
    )

    avg_trade_size = st.sidebar.number_input(
        "Average Trade Size ($)",
        min_value=10_000,
        max_value=1_000_000,
        value=50_000,
        step=10_000
    )

    num_participants = st.sidebar.slider(
        "Number of Participants",
        min_value=5,
        max_value=100,
        value=20,
        step=5
    )

    # Store configuration in session state
    if 'simulator' not in st.session_state or st.sidebar.button("🔄 Reset Simulator"):
        venues = [
            VenueConfig("Binance", 2.0, 0.2, 0.03, 0.002, 50, 0.001),
            VenueConfig("Hyperliquid", 2.5, 0.0, -0.02, 0.003, 100, 0.0015),
            VenueConfig("OKX", 2.0, 0.1, 0.05, 0.0025, 60, 0.0012),
            VenueConfig("Bybit", 2.5, 0.0, 0.01, 0.002, 70, 0.0013)
        ]

        config = BitFrostConfig(
            initial_capital=initial_capital,
            target_internalization_ratio=internalization_ratio,
            internal_spread_bps=internal_spread_bps,
            hip3_fee_share=0.50,
            maintenance_margin_ratio=0.03,
            initial_margin_ratio=0.05,
            insurance_pool_target_ratio=0.20,
            hype_stake_amount=hype_stake,
            operational_costs_daily=30_000
        )

        simulator = BitFrostSimulator(config, venues)

        # Add participants
        for i in range(num_participants):
            simulator.add_participant(f"trader_{i}", 500_000)

        st.session_state.simulator = simulator
        st.session_state.results = None

    simulator = st.session_state.simulator

    if page == "🏠 Dashboard":
        render_dashboard(simulator)
    elif page == "🎮 Run Simulation":
        render_simulation(simulator, num_days, trades_per_day, avg_trade_size)
    elif page == "📊 Results Analysis":
        render_results_analysis()
    elif page == "📚 Documentation":
        render_documentation()

def render_dashboard(simulator):
    st.header("📊 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Treasury Balance",
            f"${simulator.treasury_balance:,.0f}",
            delta=None
        )

    with col2:
        st.metric(
            "Participants",
            len(simulator.participant_positions)
        )

    with col3:
        st.metric(
            "Insurance Pool",
            f"${simulator.insurance_pool.current_balance:,.0f}"
        )

    with col4:
        st.metric(
            "HYPE Stake",
            f"${simulator.hype_stake.current_balance:,.0f}"
        )

    st.markdown("---")

    # Show venue configuration
    st.subheader("🏦 Venue Configuration")

    venue_df = pd.DataFrame([
        {
            "Venue": v.name,
            "Base Fee (bps)": v.base_fee_bps,
            "Avg Funding (bps)": v.avg_funding_rate_bps,
            "Latency (ms)": v.latency_ms
        }
        for v in simulator.venues.values()
    ])

    st.dataframe(venue_df, use_container_width=True)

    # Revenue projection
    st.subheader("💰 Revenue Projections")

    scenarios = [
        {"Volume": "$1B", "Daily": 1e9},
        {"Volume": "$10B", "Daily": 10e9},
        {"Volume": "$100B", "Daily": 100e9}
    ]

    proj_data = []
    for scenario in scenarios:
        V = scenario["Daily"]
        phi = simulator.config.target_internalization_ratio
        eta = simulator.config.internal_spread_bps / 10000
        theta = 0.000005
        alpha = 0.5
        f_venue = 0.0002

        R_daily = V * (phi * (eta + theta) + (1 - phi) * alpha * f_venue)
        R_annual = R_daily * 365

        proj_data.append({
            "Scenario": scenario["Volume"],
            "Daily Volume": f"${V:,.0f}",
            "Annual Revenue": f"${R_annual:,.0f}",
            "BitFrost Share (50%)": f"${R_annual * 0.5:,.0f}"
        })

    st.dataframe(pd.DataFrame(proj_data), use_container_width=True)

def render_simulation(simulator, num_days, trades_per_day, avg_trade_size):
    st.header("🎮 Run Simulation")

    if st.button("▶️ Start Simulation", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()

        # Run simulation
        for day in range(num_days):
            simulator.simulate_day(trades_per_day, avg_trade_size)
            progress = (day + 1) / num_days
            progress_bar.progress(progress)
            status_text.text(f"Simulating day {day + 1}/{num_days}...")

        results = pd.DataFrame(simulator.daily_metrics)
        st.session_state.results = results

        progress_bar.empty()
        status_text.empty()
        st.success("✅ Simulation Complete!")

        # Show summary
        summary_stats(results, simulator)

def summary_stats(results, simulator):
    st.subheader("📈 Simulation Summary")

    col1, col2, col3, col4 = st.columns(4)

    total_volume = results['daily_volume'].sum()
    final_treasury = results['treasury_balance'].iloc[-1]
    initial_capital = simulator.config.initial_capital
    roi = (final_treasury - initial_capital) / initial_capital

    with col1:
        st.metric("Total Volume", f"${total_volume:,.0f}")

    with col2:
        st.metric("Final Treasury", f"${final_treasury:,.0f}")

    with col3:
        st.metric("Total Profit", f"${final_treasury - initial_capital:,.0f}")

    with col4:
        st.metric("ROI", f"{roi:.2%}")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Avg Netting Ratio", f"{results['netting_ratio'].mean():.2%}")

    with col2:
        st.metric("Avg Capital Multiplier", f"{results['capital_multiplier'].mean():.2f}×")

    with col3:
        st.metric("Avg Internalization", f"{results['internalization_ratio'].mean():.2%}")

    # Charts
    st.subheader("📊 Performance Charts")

    # Treasury balance chart
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=results['day'],
        y=results['treasury_balance'],
        mode='lines',
        name='Treasury Balance',
        line=dict(color='#3b82f6', width=2)
    ))
    fig1.update_layout(
        title="Treasury Balance Over Time",
        xaxis_title="Day",
        yaxis_title="Balance ($)",
        hovermode='x unified'
    )
    st.plotly_chart(fig1, use_container_width=True)

    # Netting ratio chart
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=results['day'],
        y=results['netting_ratio'],
        mode='lines',
        name='Netting Ratio',
        line=dict(color='#10b981', width=2)
    ))
    fig2.update_layout(
        title="Netting Efficiency Over Time",
        xaxis_title="Day",
        yaxis_title="Netting Ratio",
        hovermode='x unified'
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Download button
    csv = results.to_csv(index=False)
    st.download_button(
        label="📥 Download Results CSV",
        data=csv,
        file_name="bitfrost_simulation_results.csv",
        mime="text/csv"
    )

def render_results_analysis():
    st.header("📊 Results Analysis")

    if 'results' not in st.session_state or st.session_state.results is None:
        st.warning("⚠️ No simulation results available. Please run a simulation first.")
        return

    results = st.session_state.results

    # Detailed metrics table
    st.subheader("📋 Daily Metrics")
    st.dataframe(results, use_container_width=True)

    # Additional charts
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(results, x='day', y='daily_volume', title='Daily Trading Volume')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.line(results, x='day', y='capital_multiplier', title='Capital Efficiency Multiplier')
        st.plotly_chart(fig, use_container_width=True)

def render_documentation():
    st.header("📚 Documentation")

    st.markdown("""
    ## BitFrost Clearinghouse Simulator

    ### Overview
    This simulator models a cross-venue derivatives clearinghouse that achieves capital efficiency
    through portfolio netting and generates revenue through fee internalization and funding arbitrage.

    ### Key Features
    - **Portfolio Netting**: 60-90% capital efficiency improvement
    - **Cross-Venue Arbitrage**: Systematic funding rate capture
    - **HIP-3 Integration**: 50% deployer fee share
    - **Risk Management**: Three-tier default waterfall

    ### Usage Guide
    1. Configure parameters in the sidebar
    2. Run simulation from the "Run Simulation" page
    3. Analyze results in "Results Analysis"
    4. Export data as CSV

    ### Mathematical Model
    See the "Mathematical Model" page for detailed formulas and explanations.

    ### Contact
    For questions or support, please refer to the documentation files.
    """)

if __name__ == "__main__":
    main()