import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import numpy as np
import warnings
 
warnings.filterwarnings("ignore")
 
# ─────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────
CSV_PATH = "gdp_vs_age.csv"   # adjust path if needed
 
COUNTRY_COLORS = {
    "Chile":                    "#E63946",
    "China":                    "#F4A261",
    "Germany":                  "#2A9D8F",
    "Mexico":                   "#6A4C93",
    "United States of America": "#457B9D",
    "Zimbabwe":                 "#8D99AE",
}
 
# ─────────────────────────────────────────────
# 1. DATA CLEANING
# ─────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    """Load CSV, normalise types, derive helper columns."""
    df = pd.read_csv(path)
 
    # Rename columns to snake_case
    df.columns = ["country", "year", "life_expectancy", "gdp"]
 
    # Ensure numeric types
    df["year"]            = pd.to_numeric(df["year"],            errors="coerce")
    df["life_expectancy"] = pd.to_numeric(df["life_expectancy"], errors="coerce")
    df["gdp"]             = pd.to_numeric(df["gdp"],             errors="coerce")
 
    # Drop rows with any NaN
    before = len(df)
    df.dropna(inplace=True)
    after  = len(df)
    if before != after:
        print(f"[clean] Dropped {before - after} rows with missing values.")
 
    # Helper columns
    df["gdp_billions"]   = df["gdp"] / 1e9          # GDP in USD billions
    df["log_gdp"]        = np.log10(df["gdp"])       # log10 GDP for regression
 
    print(f"[clean] Loaded {after} rows · {df['country'].nunique()} countries "
          f"· years {int(df['year'].min())}–{int(df['year'].max())}")
    return df
 
 
def export_clean(df: pd.DataFrame, out: str = "gdp_vs_age_clean.csv") -> None:
    """Save the cleaned dataframe (without helper columns) to CSV."""
    cols = ["country", "year", "life_expectancy", "gdp"]
    df[cols].to_csv(out, index=False)
    print(f"[export] Clean data saved → {out}")
 
 
# ─────────────────────────────────────────────
# 2. STATISTICS & ANALYSIS
# ─────────────────────────────────────────────
def print_summary(df: pd.DataFrame) -> None:
    """Print descriptive statistics and per-country summaries."""
    print("\n" + "═" * 60)
    print("  DESCRIPTIVE STATISTICS")
    print("═" * 60)
    print(df[["life_expectancy", "gdp_billions"]].describe().round(2).to_string())
 
    print("\n" + "─" * 60)
    print("  PER-COUNTRY SUMMARY  (2000 → 2015 change)")
    print("─" * 60)
    for country, grp in df.groupby("country"):
        grp = grp.sort_values("year")
        le_start, le_end  = grp["life_expectancy"].iloc[0], grp["life_expectancy"].iloc[-1]
        gdp_start, gdp_end = grp["gdp_billions"].iloc[0],   grp["gdp_billions"].iloc[-1]
        print(f"  {country:<30}  "
              f"Life exp: {le_start:.1f} → {le_end:.1f} (+{le_end-le_start:.1f} yrs)  |  "
              f"GDP: ${gdp_start:,.0f}B → ${gdp_end:,.0f}B")
 
 
def correlation_analysis(df: pd.DataFrame) -> None:
    """Pearson and Spearman correlations + OLS regression on log-GDP."""
    print("\n" + "─" * 60)
    print("  CORRELATION  (life expectancy vs GDP)")
    print("─" * 60)
 
    pearson_r,  p_pearson  = stats.pearsonr( df["gdp_billions"],  df["life_expectancy"])
    spearman_r, p_spearman = stats.spearmanr(df["gdp_billions"],  df["life_expectancy"])
    log_r, p_log           = stats.pearsonr( df["log_gdp"],       df["life_expectancy"])
 
    print(f"  Pearson  r  = {pearson_r:+.4f}  (p={p_pearson:.2e})")
    print(f"  Spearman ρ  = {spearman_r:+.4f}  (p={p_spearman:.2e})")
    print(f"  Pearson  r  = {log_r:+.4f}  (p={p_log:.2e})  [vs log10 GDP]")
 
    slope, intercept, r_val, p_val, se = stats.linregress(df["log_gdp"], df["life_expectancy"])
    print(f"\n  OLS  life_exp = {slope:.3f} · log10(GDP) + {intercept:.3f}  "
          f"(R²={r_val**2:.4f}, p={p_val:.2e})")
 
 
# ─────────────────────────────────────────────
# 3. VISUALISATIONS
# ─────────────────────────────────────────────
def _country_color(country: str) -> str:
    return COUNTRY_COLORS.get(country, "#999999")
 
 
def plot_gdp_over_time(df: pd.DataFrame) -> None:
    """Line chart: GDP (billions) per country over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for country, grp in df.groupby("country"):
        grp = grp.sort_values("year")
        ax.plot(grp["year"], grp["gdp_billions"],
                marker="o", markersize=4,
                color=_country_color(country), label=country, linewidth=2)
 
    ax.set_title("GDP Over Time by Country  (2000–2015)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("GDP (USD Billions)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}B"))
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("01_gdp_over_time.png", dpi=150)
    print("[plot] 01_gdp_over_time.png saved")
    plt.show()
 
 
def plot_life_expectancy_over_time(df: pd.DataFrame) -> None:
    """Line chart: life expectancy per country over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for country, grp in df.groupby("country"):
        grp = grp.sort_values("year")
        ax.plot(grp["year"], grp["life_expectancy"],
                marker="o", markersize=4,
                color=_country_color(country), label=country, linewidth=2)
 
    ax.set_title("Life Expectancy Over Time by Country  (2000–2015)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Life Expectancy at Birth (years)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("02_life_expectancy_over_time.png", dpi=150)
    print("[plot] 02_life_expectancy_over_time.png saved")
    plt.show()
 
 
def plot_scatter_gdp_vs_le(df: pd.DataFrame) -> None:
    """Scatter: log10 GDP vs life expectancy with OLS trend line."""
    fig, ax = plt.subplots(figsize=(9, 6))
 
    for country, grp in df.groupby("country"):
        ax.scatter(grp["log_gdp"], grp["life_expectancy"],
                   color=_country_color(country), label=country,
                   alpha=0.75, edgecolors="white", linewidths=0.4, s=55)
 
    # OLS trend line
    slope, intercept, *_ = stats.linregress(df["log_gdp"], df["life_expectancy"])
    x_range = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
    ax.plot(x_range, slope * x_range + intercept,
            color="black", linestyle="--", linewidth=1.5, label="OLS trend")
 
    ax.set_title("Life Expectancy vs GDP  (log scale)  2000–2015",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("log₁₀ GDP (USD)")
    ax.set_ylabel("Life Expectancy at Birth (years)")
 
    # Custom x-tick labels: show actual dollar amounts
    xticks = np.arange(int(df["log_gdp"].min()), int(df["log_gdp"].max()) + 1)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"$10^{{{t}}}$" for t in xticks])
 
    ax.legend(fontsize=8)
    ax.grid(linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig("03_scatter_gdp_vs_le.png", dpi=150)
    print("[plot] 03_scatter_gdp_vs_le.png saved")
    plt.show()
 
 
def plot_bubble_chart(df: pd.DataFrame) -> None:
    """Animated-style bubble chart for a single year (latest available)."""
    year = int(df["year"].max())
    snap = df[df["year"] == year].copy()
 
    fig, ax = plt.subplots(figsize=(9, 6))
    sizes = (snap["gdp_billions"] / snap["gdp_billions"].max()) * 3000 + 100
 
    for _, row in snap.iterrows():
        ax.scatter(row["log_gdp"], row["life_expectancy"],
                   s=(row["gdp_billions"] / snap["gdp_billions"].max()) * 3000 + 100,
                   color=_country_color(row["country"]),
                   alpha=0.75, edgecolors="white", linewidths=0.8)
        ax.annotate(row["country"].replace("United States of America", "USA"),
                    (row["log_gdp"], row["life_expectancy"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8)
 
    ax.set_title(f"Life Expectancy vs GDP — {year}  (bubble size ∝ GDP)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("log₁₀ GDP (USD)")
    ax.set_ylabel("Life Expectancy at Birth (years)")
    ax.grid(linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig("04_bubble_chart.png", dpi=150)
    print("[plot] 04_bubble_chart.png saved")
    plt.show()
 
 
def plot_heatmap(df: pd.DataFrame) -> None:
    """Heatmap: life expectancy by country × year."""
    pivot = df.pivot(index="country", columns="year", values="life_expectancy")
    # Shorten long country name
    pivot.index = pivot.index.str.replace("United States of America", "USA")
 
    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGn",
                linewidths=0.4, linecolor="#cccccc",
                cbar_kws={"label": "Life Expectancy (yrs)"}, ax=ax)
    ax.set_title("Life Expectancy Heatmap — Country × Year", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig("05_heatmap.png", dpi=150)
    print("[plot] 05_heatmap.png saved")
    plt.show()
 
 
# ─────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_clean(CSV_PATH)
 
    # ── Analysis ──
    print_summary(df)
    correlation_analysis(df)
 
    # ── Export clean CSV ──
    export_clean(df)
 
    # ── Charts ──
    plot_gdp_over_time(df)
    plot_life_expectancy_over_time(df)
    plot_scatter_gdp_vs_le(df)
    plot_bubble_chart(df)
    plot_heatmap(df)
