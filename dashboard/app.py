"""Lotto 6/49 randomness dashboard.

Run from the project root:
    streamlit run dashboard/app.py

Reads the results exported by notebooks 02-04 from data/outputs/.
The pair-relationship Monte Carlo test is computed here (cached), because
notebook 04 does not export it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "data" / "outputs"
PROCESSED = ROOT / "data" / "processed" / "649_processed_wide.csv"

N_NUMBERS = 49
NUMBERS_PER_DRAW = 6
ALPHA = 0.05
EXPECTED_P = NUMBERS_PER_DRAW / N_NUMBERS
EXPECTED_PAIR_P = NUMBERS_PER_DRAW * (NUMBERS_PER_DRAW - 1) / (N_NUMBERS * (N_NUMBERS - 1))

# Colours (validated reference palette): observed data = blue, reference = gray,
# the single observed test statistic = orange.
OBSERVED = "#257de0"
OBSERVED_LIGHT = "#9dc8f7"
BAND = "rgba(37, 125, 224, 0.15)"
REFERENCE = "#8a8a8a"
HIGHLIGHT = "#f47230"
DIVERGING = [[0.0, "#1757ac"], [0.5, "#efefef"], [1.0, "#c62f30"]]

st.set_page_config(page_title="Lotto 6/49 Randomness", page_icon="🎲", layout="wide")


# --------------------------------------------------------------------------- data
@st.cache_data
def load_csv(relative_path: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUTS / relative_path)


@st.cache_data
def load_draws() -> pd.DataFrame:
    return pd.read_csv(PROCESSED, parse_dates=["draw_date"])


def draw_matrix(picks: np.ndarray, n_draws: int) -> np.ndarray:
    m = np.zeros((n_draws, N_NUMBERS), dtype=np.int32)
    m[np.arange(n_draws)[:, None], picks] = 1
    return m


@st.cache_data(show_spinner="Simulating fair lotteries...")
def pair_monte_carlo(n_sims: int, seed: int = 42) -> dict:
    """Null distributions of the pair chi-square, max and min pair counts."""
    draws = load_draws()
    n_draws = len(draws)
    expected = n_draws * EXPECTED_PAIR_P
    iu = np.triu_indices(N_NUMBERS, 1)

    def counts(m):
        return (m.T @ m)[iu]

    obs = counts(draw_matrix(draws.iloc[:, 4:10].to_numpy() - 1, n_draws))
    rng = np.random.default_rng(seed)
    sim_chi2, sim_max, sim_min = (np.empty(n_sims) for _ in range(3))
    for s in range(n_sims):
        picks = np.argsort(rng.random((n_draws, N_NUMBERS)), axis=1)[:, :NUMBERS_PER_DRAW]
        c = counts(draw_matrix(picks, n_draws))
        sim_chi2[s] = ((c - expected) ** 2 / expected).sum()
        sim_max[s], sim_min[s] = c.max(), c.min()

    def mc_p(hits):
        return (hits.sum() + 1) / (n_sims + 1)

    obs_chi2 = ((obs - expected) ** 2 / expected).sum()
    return {
        "sim_chi2": sim_chi2, "sim_max": sim_max, "sim_min": sim_min,
        "obs_chi2": obs_chi2, "obs_max": int(obs.max()), "obs_min": int(obs.min()),
        "p_chi2": mc_p(sim_chi2 >= obs_chi2),
        "p_max": mc_p(sim_max >= obs.max()),
        "p_min": mc_p(sim_min <= obs.min()),
    }


# ------------------------------------------------------------------------ helpers
def verdict(p: float) -> str:
    return "Reject H₀" if p < ALPHA else "Fail to reject H₀"


def style(fig: go.Figure, title: str, x: str, y: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=title, xaxis_title=x, yaxis_title=y, height=height,
        margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


def null_histogram(sims, observed, title, x_label, extra=None, label_side="right") -> go.Figure:
    fig = go.Figure()
    fig.add_histogram(x=sims, nbinsx=40, name="Simulated fair lottery",
                      marker=dict(color=OBSERVED_LIGHT, line=dict(color="white", width=1)),
                      hovertemplate="%{x}<br>%{y} simulations<extra></extra>")
    if extra is not None:
        extra(fig)
    label = f"Observed {observed:,.0f}" if float(observed).is_integer() else f"Observed {observed:,.1f}"
    fig.add_vline(x=observed, line=dict(color=HIGHLIGHT, width=2, dash="dash"),
                  annotation_text=label, annotation_position=f"top {label_side}")
    fig = style(fig, title, x_label, "Simulations", height=320)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


# -------------------------------------------------------------------- load all
freq = load_csv("uniformity/number_frequencies.csv")
uni_tests = load_csv("uniformity/test_results.csv")
uni_sims = load_csv("uniformity/simulation_statistics.csv")["chi_square_statistic"]
lag = load_csv("temporal_independence/lag_results.csv")
perm = load_csv("temporal_independence/permutation_results.csv")
cumulative = load_csv("temporal_independence/cumulative_results.csv")
waiting = load_csv("temporal_independence/waiting_time_results.csv")
pairs = load_csv("pair_relationships/pair_results.csv")
# Bonferroni-adjusted p-values are probabilities: cap them at 1.
pairs["adjusted_p_value"] = pairs["adjusted_p_value"].clip(upper=1)
draws = load_draws()

uni_mc_p = uni_tests.loc[uni_tests["method"].str.contains("Monte Carlo"), "p_value"].iloc[0]
lag_sig = int(lag["significant"].sum())
lag_sig_bonf = int((lag["p_value"] < ALPHA / len(lag)).sum())  # corrected for 30 lags
pair_sig = int(pairs["significant"].sum())

# ---------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    n_sims = st.select_slider("Pair Monte Carlo simulations", [500, 1000, 2000, 5000, 10000],
                              value=1000, help="More simulations = more precise p-values, "
                              "but slower (~11 s per 1,000 the first time; cached afterwards).")
    st.divider()
    st.caption(f"Significance level α = {ALPHA}")
    st.caption(f"{len(draws):,} draws, {draws['draw_date'].min():%b %Y} – "
               f"{draws['draw_date'].max():%b %Y}")
    st.caption("Temporal tests use regular draws only (sequence 0); "
               "uniformity and pair tests use every draw.")

# -------------------------------------------------------------------- header
st.title("Is Lotto 6/49 random?")
st.markdown("Three hypothesis tests on 36 years of draws: do all numbers come up equally often, "
            "are draws independent over time, and do any pairs appear together too often or too rarely?")

tab_overview, tab_uni, tab_temp, tab_pair = st.tabs(
    ["Overview", "Number uniformity", "Temporal independence", "Pair relationships"])

# ==================================================================== overview
with tab_overview:
    mc = pair_monte_carlo(n_sims)
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.markdown("#### Number uniformity")
        st.metric("Monte Carlo p-value", f"{uni_mc_p:.3f}")
        st.markdown(f"**{verdict(uni_mc_p)}**. All 49 numbers appear about equally often.")
    with c2, st.container(border=True):
        st.markdown("#### Temporal independence")
        st.metric("Significant lags after Bonferroni", f"{lag_sig_bonf} of {len(lag)}")
        st.markdown(f"**{'Fail to reject H₀' if lag_sig_bonf == 0 else 'Reject H₀'}**. "
                    "A number is no more likely to return after it was just drawn.")
    with c3, st.container(border=True):
        st.markdown("#### Pair relationships")
        st.metric("Monte Carlo p-value (χ²)", f"{mc['p_chi2']:.3f}")
        st.markdown(f"**{verdict(mc['p_chi2'])}**. No pair co-occurs unusually often or rarely.")

    st.info("Every test is consistent with a fair 6-from-49 lottery: past draws carry no "
            "information about future ones.", icon="ℹ️")

# ============================================================ number uniformity
with tab_uni:
    st.markdown("**H₀:** every number has the same chance, 6/49 ≈ 12.24% per draw.")

    conv = uni_tests.iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("χ² statistic", f"{conv['chi_square_statistic']:.1f}")
    m2.metric("Conventional p-value", f"{conv['p_value']:.3f}")
    m3.metric("Monte Carlo p-value", f"{uni_mc_p:.3f}", help="Simulates the real draw "
              "mechanism (6 distinct numbers per draw), so it is the one to trust.")

    sort_by = st.radio("Sort numbers by", ["Number", "Observed Count"], horizontal=True)
    f = freq.sort_values(sort_by, ascending=sort_by == "Number")
    fig = go.Figure()
    fig.add_bar(x=f["Number"].astype(str), y=f["Observed Count"], name="Observed count",
                marker=dict(color=OBSERVED, cornerradius=4),
                customdata=f["Frequency Gap"] * 100,
                hovertemplate="Number %{x}<br>%{y} draws<br>%{customdata:+.2f} pp vs expected"
                              "<extra></extra>")
    fig.add_hline(y=freq["Expected Count"].iloc[0], line=dict(color=REFERENCE, dash="dash"),
                  annotation_text=f"Expected {freq['Expected Count'].iloc[0]:.1f}",
                  annotation_position="top left")
    fig = style(fig, "How often each number was drawn", "Number", "Times drawn")
    fig.update_xaxes(type="category")
    fig.update_layout(hovermode="closest", bargap=0.15)
    fig.update_yaxes(range=[freq["Observed Count"].min() * 0.9, freq["Observed Count"].max() * 1.03])
    st.plotly_chart(fig, width="stretch")
    st.caption("The y-axis starts near the minimum count so the differences are visible; "
               "they are all within a few percent of the expected count.")

    def add_chi2_curve(fig):
        x = np.linspace(uni_sims.min(), uni_sims.max(), 300)
        bin_width = (uni_sims.max() - uni_sims.min()) / 40
        fig.add_scatter(x=x, y=chi2.pdf(x, df=N_NUMBERS - 1) * len(uni_sims) * bin_width,
                        mode="lines", name="Conventional χ²(48)",
                        line=dict(color=REFERENCE, width=2), hoverinfo="skip")

    fig = null_histogram(uni_sims, conv["chi_square_statistic"],
                         "Observed χ² vs 10,000 simulated fair lotteries", "χ² statistic",
                         extra=add_chi2_curve)
    fig.update_layout(showlegend=True)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Frequency table"):
        st.dataframe(freq, hide_index=True, width="stretch")

# ======================================================== temporal independence
with tab_temp:
    st.markdown("**H₀:** draws are independent. After a number is drawn, its chance of "
                "appearing *k* draws later is still 6/49.")

    t = lag.merge(perm, on="lag")
    m1, m2, m3 = st.columns(3)
    m1.metric("Lag-1 repeat rate", f"{t['observed_probability'].iloc[0]:.2%}",
              f"{(t['observed_probability'].iloc[0] - EXPECTED_P) * 100:+.2f} pp vs expected",
              delta_color="off")
    m2.metric("Lags tested", f"{len(t)}")
    m3.metric("Significant lags", f"{lag_sig} raw · {lag_sig_bonf} corrected",
              help=f"Raw: p < {ALPHA}. Corrected (Bonferroni): p < {ALPHA}/{len(lag)}. "
              f"With {len(lag)} tests, about {ALPHA * len(lag):.1f} raw 'hits' are expected by chance.")

    fig = go.Figure()
    fig.add_scatter(x=pd.concat([t["lag"], t["lag"][::-1]]),
                    y=pd.concat([t["permutation_ci_upper"], t["permutation_ci_lower"][::-1]]),
                    fill="toself", fillcolor=BAND, line=dict(width=0), hoverinfo="skip",
                    name="95% range under H₀ (permutation)")
    fig.add_hline(y=EXPECTED_P, line=dict(color=REFERENCE, dash="dash"),
                  annotation_text="Expected 12.24%", annotation_position="bottom right")
    fig.add_scatter(x=t["lag"], y=t["observed_probability"], mode="lines+markers",
                    name="Observed", line=dict(color=OBSERVED, width=2), marker=dict(size=8),
                    customdata=t["p_value"],
                    hovertemplate="%{y:.2%} (p = %{customdata:.3f})")
    fig = style(fig, "Chance a number reappears exactly k draws later",
                "Lag k (draws)", "Reappearance probability")
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    st.caption("Points inside the shaded band are what a fair lottery produces 95% of the time.")

    left, right = st.columns(2)
    with left:
        max_wait = st.slider("Show waiting times up to", 10, int(waiting["waiting_time"].max()), 40)
        w = waiting[waiting["waiting_time"] <= max_wait]
        fig = go.Figure()
        fig.add_bar(x=w["waiting_time"], y=w["observed_probability"], name="Observed",
                    marker=dict(color=OBSERVED, cornerradius=4),
                    hovertemplate="%{y:.2%}")
        fig.add_scatter(x=w["waiting_time"], y=w["expected_probability"], mode="lines",
                        name="Geometric (expected)", line=dict(color=HIGHLIGHT, width=2),
                        hovertemplate="%{y:.2%}")
        fig = style(fig, "Draws until a number comes back", "Waiting time (draws)", "Share of gaps")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(bargap=0.1)
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        fig.add_scatter(x=cumulative["horizon"], y=cumulative["expected_probability"],
                        mode="lines", name="Expected", line=dict(color=REFERENCE, width=2, dash="dash"),
                        hovertemplate="%{y:.1%}")
        fig.add_scatter(x=cumulative["horizon"], y=cumulative["observed_probability"],
                        mode="lines+markers", name="Observed", line=dict(color=OBSERVED, width=2),
                        marker=dict(size=6), hovertemplate="%{y:.1%}")
        fig = style(fig, "Chance a number returns within k draws", "Horizon k (draws)",
                    "Cumulative probability")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Lag table"):
        st.dataframe(t, hide_index=True, width="stretch")

# =========================================================== pair relationships
with tab_pair:
    expected_count = len(draws) * EXPECTED_PAIR_P
    st.markdown(f"**H₀:** every pair of numbers is drawn together with probability "
                f"15/1176 ≈ 1.28%, about {expected_count:.2f} times in {len(draws):,} draws.")

    m1, m2, m3 = st.columns(3)
    m1.metric("χ² Monte Carlo p-value", f"{mc['p_chi2']:.3f}")
    m2.metric(f"Most frequent pair ({mc['obs_max']}×) p-value", f"{mc['p_max']:.3f}")
    m3.metric(f"Least frequent pair ({mc['obs_min']}×) p-value", f"{mc['p_min']:.3f}")
    st.caption(f"Based on {n_sims:,} simulated fair lotteries. The max/min tests compare the "
               "extreme pair with the extreme pair of each simulation, which accounts for "
               "testing all 1,176 pairs at once.")

    # Deviation heatmap (observed - expected), symmetric, diagonal blank
    dev = np.full((N_NUMBERS, N_NUMBERS), np.nan)
    i, j = pairs["number_1"].to_numpy() - 1, pairs["number_2"].to_numpy() - 1
    dev[i, j] = dev[j, i] = pairs["count"].to_numpy() - expected_count
    limit = np.nanmax(np.abs(dev))
    labels = list(range(1, N_NUMBERS + 1))
    fig = go.Figure(go.Heatmap(
        z=dev, x=labels, y=labels, colorscale=DIVERGING, zmid=0, zmin=-limit, zmax=limit,
        colorbar=dict(title="vs expected"), xgap=1, ygap=1,
        hovertemplate="Pair %{y} & %{x}<br>%{z:+.1f} vs expected<extra></extra>"))
    fig = style(fig, "How often each pair appeared together, relative to expected",
                "Number", "Number", height=640)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[0.5, N_NUMBERS + 0.5], constrain="domain", dtick=4)
    fig.update_yaxes(range=[N_NUMBERS + 0.5, 0.5], scaleanchor="x", constrain="domain",
                     showgrid=False, dtick=4)
    st.plotly_chart(fig, width="stretch")
    st.caption("Red = drawn together more often than expected, blue = less often.")

    left, right = st.columns([1, 2])
    with left, st.container(border=True):
        st.markdown("**Look up a pair**")
        a = st.selectbox("First number", labels, index=19)
        b = st.selectbox("Second number", [n for n in labels if n != a], index=41)
        lo, hi = sorted((a, b))
        row = pairs[(pairs["number_1"] == lo) & (pairs["number_2"] == hi)].iloc[0]
        st.metric(f"{lo} & {hi} drawn together", f"{int(row['count'])} times",
                  f"{row['count'] - expected_count:+.1f} vs expected", delta_color="off")
        st.caption(f"Raw p = {row['p_value']:.2g}, Bonferroni-adjusted p = "
                   f"{row['adjusted_p_value']:.3f}")
    with right:
        show = st.radio("Show", ["Most frequent", "Least frequent"], horizontal=True)
        ranked = pairs.sort_values("count", ascending=show == "Least frequent").head(10)
        st.dataframe(
            ranked[["number_1", "number_2", "count", "p_value", "adjusted_p_value", "significant"]],
            hide_index=True, width="stretch",
            column_config={"p_value": st.column_config.NumberColumn(format="%.4f"),
                           "adjusted_p_value": st.column_config.NumberColumn(format="%.3f")})
        st.caption(f"{pair_sig} of 1,176 pairs are significant after Bonferroni correction.")

    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(null_histogram(mc["sim_chi2"], mc["obs_chi2"], "χ² across all pairs",
                                   "χ² statistic"), width="stretch")
    c2.plotly_chart(null_histogram(mc["sim_max"], mc["obs_max"], "Most frequent pair",
                                   "Times drawn together"), width="stretch")
    c3.plotly_chart(null_histogram(mc["sim_min"], mc["obs_min"], "Least frequent pair",
                                   "Times drawn together", label_side="left"), width="stretch")
