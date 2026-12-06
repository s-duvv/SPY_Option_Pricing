# %% [markdown]
# # FE 620 Project: Interim progress
# **Authors:** Sahishnu Sarma Duvvuri, , Julian Gutierrez, Prabhav Somraj, Iegor Litus
#
# This notebook outlines the progress that we have made so far for the interim report. We are aiming to gather more data and flesh out the boiler plate code further in the future for our final report. We have also yet to finalize our delta-hedging process and sensitivity/convergence analysis

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from datetime import date
from dateutil.relativedelta import relativedelta
from scipy.stats import norm, probplot, kurtosis
from scipy.optimize import brentq
import warnings

DATA_DIR = Path(__file__).resolve().parent

# %% [markdown]
# ## 1. Problem setup
#
# We study the pricing and hedging of an American call option on the **SPDR S&P 500 ETF Trust (SPY)** under the Black-Scholes model assumptions using a recombining binomial tree with backward induction:
# $$dS(t) = (r - q)S(t)dt + \sigma S(t)dW(t)$$
#
# - **Underlying:** SPY tracks the S&P 500 Index and distributes cash dividends, which makes early exercise potentially optimal for an American call option.
# - **Payoff:** $C_T = \max(S_T - K, 0)$.
# - **Model Inputs:** Spot price ($S_0$), historical volatility ($\sigma$), risk-free rate ($r$ proxied by the 13-week T-bill `^IRX`), continuous dividend yield ($q$), strike price ($K$), and time to maturity ($T = n_{\text{days}} / 252$).

# %% [markdown]
# ## 2. Market Data Ingestion and Parameter Calibration
#
# Run `python data_collection.py` to collect daily prices, rates, and dividends. When an option snapshot is available, use historical closes before its date. Otherwise, include data through the latest date shared by prices and rates.

# %%
# Lookback window setup 

def load_daily(filename):
    data = pd.read_csv(DATA_DIR / filename)
    # Preserve the exchange-local calendar date, regardless of DST offsets.
    data["Date"] = pd.to_datetime(data["Date"].astype(str).str[:10])
    return data.set_index("Date").sort_index()

prices = load_daily("historical_prices/SPY.csv")
rates = load_daily("treasury_rates/t_rates.csv")
dividends = load_daily("dividends/SPY_dividends.csv")

calls_path = DATA_DIR / "spy_calls.csv"
puts_path = DATA_DIR / "spy_puts.csv"
has_option_snapshot = calls_path.exists() or puts_path.exists()
if has_option_snapshot:
    calls_raw = pd.read_csv(calls_path)
    puts_raw = pd.read_csv(puts_path)
    today = pd.Timestamp(calls_raw["snapshot_at"].iloc[0]).date()
else:
    latest_shared_date = prices.index.intersection(rates.index).max()
    if pd.isna(latest_shared_date):
        raise ValueError("SPY prices and Treasury rates have no shared trading date.")
    # The analysis windows use an exclusive upper bound.
    today = (latest_shared_date + pd.Timedelta(days=1)).date()


def returns(index: str, lookback: int, today=today):
    window = pd.Timestamp(today - relativedelta(months=lookback))
    source = prices if index == "SPY" else rates
    column = "Adj Close" if index == "SPY" else "Close"
    data = source.loc[(source.index >= window) & (source.index < pd.Timestamp(today)), column].dropna()
    log_returns = np.log(data / data.shift(1)).dropna()
    return data, np.mean(log_returns) * 252, np.std(log_returns) * np.sqrt(252)

spy_1, spy_1_mean, spy_1_vol = returns("SPY", 1) # we get the dataframe, annualized mean and annualized vol
spy_3, spy_3_mean, spy_3_vol = returns("SPY", 3)
spy_6, spy_6_mean, spy_6_vol = returns("SPY", 6)
spy_12, spy_12_mean, spy_12_vol = returns("SPY", 12)

# get daily log returns
log_ret_1 = np.log(spy_1 / spy_1.shift(1)).dropna()
log_ret_3 = np.log(spy_3 / spy_3.shift(1)).dropna()
log_ret_6 = np.log(spy_6 / spy_6.shift(1)).dropna()
log_ret_12 = np.log(spy_12 / spy_12.shift(1)).dropna()


print(f"The (annualized) volatility over a 1 month lookback window is: {spy_1_vol:.4%}")
print(f"The (annualized) volatility over a 3 month lookback window is: {spy_3_vol:.4%}")
print(f"The (annualized) volatility over a 6 month lookback window is: {spy_6_vol:.4%}")
print(f"The (annualized) volatility over a 12 month lookback window is: {spy_12_vol:.4%}")

# We use the 3 month lb window, since it seems the best
sigma_hist = spy_3_vol
n_days = len(log_ret_3)
sigma_err = spy_3_vol / np.sqrt(2 * n_days)

print(f"The selected volaitlity is the volatility from the 3 month lookback window for balance. The error is +/- {sigma_err: .4%}")

# %%
spy_hist = prices.loc[prices.index < pd.Timestamp(today), "Adj Close"].dropna()
log_returns_hist = np.log(spy_hist / spy_hist.shift(1)).dropna()

print(f"Full-history daily log-return excess kurtosis: {kurtosis(log_returns_hist):.4f}")
print(f"3-month lookback daily log-return excess kurtosis: {kurtosis(log_ret_3):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))


axes[0].plot(spy_3.index, spy_3.values, color="black")
axes[0].set_title("SPY Closing Price (3-Month Window)")
axes[0].set_ylabel("Price ($)")
axes[0].tick_params(axis="x", rotation=45)
axes[0].grid(True, alpha=0.3)


probplot(log_ret_3, dist="norm", plot=axes[1])
axes[1].set_title("Q-Q Plot of Daily Log-Returns (3m)")
axes[1].grid(True, alpha=0.3)

# Comaprison to normal
mu_h = log_returns_hist.mean()
sig_h = log_returns_hist.std()
axes[2].hist(log_returns_hist, bins=100, density=True, alpha=0.6, color="skyblue", label="SPY Empirical")
x_grid = np.linspace(mu_h - 4 * sig_h, mu_h + 4 * sig_h, 200)
axes[2].plot(x_grid, norm.pdf(x_grid, mu_h, sig_h), color="blue", lw=2, label=f"Normal (mu={mu_h:.4f}, sig={sig_h:.4f})")
axes[2].set_title("SPY Historical Log-Returns")
axes[2].set_xlabel("Daily Log Return")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Risk Free rate estimate 
irx, _, _ = returns("^IRX", 1)

r = float(irx.iloc[-1]) / 100.0 # Latest closing 

print(f"the estimated risk free rate is: {r}")

# S0: most recent unadjusted close before the analysis cutoff
S0 = float(prices.loc[prices.index < pd.Timestamp(today), "Close"].dropna().iloc[-1])
print(f"S0 is {S0}")

# Estimate continuous dividend yield q from trailing 12-month cash dividends.
one_year_ago = pd.Timestamp(today - relativedelta(years=1))
ttm_dividends = float(dividends.loc[(dividends.index >= one_year_ago) & (dividends.index < pd.Timestamp(today)), "Dividends"].sum())
q = np.log(1.0 + ttm_dividends / S0)

print(f"The estimated dividend yield q is: {q}")

plt.figure(figsize=(8, 3.5))
plt.plot(irx.index, irx.values, color="black")
plt.title("13-Week T-Bill Rate (^IRX, 1-Month Window)")
plt.ylabel("Yield (%)")
plt.grid(True, alpha=0.3)
plt.show()

params_df = pd.DataFrame({
    "S0": [round(S0, 2)],
    "sigma (3m hist)": [f"{sigma_hist:.2%} +/- {sigma_err:.2%}"],
    "r (13w T-bill)": [f"{r:.3%}"],
    "q (div yield)": [f"{q:.3%}"]
})
print(params_df.to_string(index=False))

# %% [markdown]
# ## 3. Option Chain
#
# Load the Yahoo Finance calls and puts for a common expiration, match by strike, compute bid-ask midpoints, and check American put-call parity bounds. Zero-bid, missing, and crossed quotes are excluded. Maturity uses weekdays/252 (not an exchange holiday calendar).

# %%
def check_american_put_call_parity(df, S0, r, q, T):
    """Checks S0*exp(-qT) - K <= C - P <= S0 - K*exp(-rT) when market prices are populated."""
    valid = df.dropna(subset=["Call_Mid", "Put_Mid"]).copy()
    if valid.empty:
        print("No valid paired option quotes; skipping Put-Call Parity plot.")
        return
    valid["C_minus_P"] = valid["Call_Mid"] - valid["Put_Mid"]
    valid["Lower_Bound"] = S0 * np.exp(-q * T) - valid["Strike"]
    valid["Upper_Bound"] = S0 - valid["Strike"] * np.exp(-r * T)
    valid["Within_Bounds"] = (valid["C_minus_P"] >= valid["Lower_Bound"]) & (valid["C_minus_P"] <= valid["Upper_Bound"])
   
   #Graph 
    plt.figure(figsize=(7, 4))
    plt.scatter(valid["Strike"], valid["C_minus_P"], color="steelblue", label="Market C(K) - P(K)")
    plt.plot(valid["Strike"], valid["Lower_Bound"], color="red", linestyle="--", label="Lower Bound: S0*exp(-qT) - K")
    plt.plot(valid["Strike"], valid["Upper_Bound"], color="darkred", label="Upper Bound: S0 - K*exp(-rT)")
    plt.title("American Put-Call Parity Bounds Check")
    plt.xlabel("Strike K")
    plt.ylabel("C(K) - P(K)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    return valid

if has_option_snapshot:
    # Match calls and puts at the same expiration and strike.
    expiration = pd.Timestamp(calls_raw["expiration"].iloc[0])
    assert calls_raw["expiration"].nunique() == puts_raw["expiration"].nunique() == 1
    assert calls_raw["expiration"].iloc[0] == puts_raw["expiration"].iloc[0]
    assert calls_raw["snapshot_at"].iloc[0] == puts_raw["snapshot_at"].iloc[0]
    n_bus_days = np.busday_count(today.isoformat(), expiration.date().isoformat())
    T_example = n_bus_days / 252.0

    calls = calls_raw[["strike", "bid", "ask"]].rename(columns={"strike": "Strike", "bid": "Call_Bid", "ask": "Call_Ask"})
    puts = puts_raw[["strike", "bid", "ask"]].rename(columns={"strike": "Strike", "bid": "Put_Bid", "ask": "Put_Ask"})
    options_df = calls.merge(puts, on="Strike", how="inner", validate="one_to_one").sort_values("Strike")
    for side in ("Call", "Put"):
        bid, ask = options_df[f"{side}_Bid"], options_df[f"{side}_Ask"]
        options_df[f"{side}_Mid"] = ((bid + ask) / 2).where((bid > 0) & (ask >= bid))

    check_american_put_call_parity(options_df, S0, r, q, T_example)
else:
    print("No option-chain CSVs found. Skipping the put-call parity check.")

# %% [markdown]
# ## 4. Recombining Binomial Tree Pricer & European Black-Scholes Formula
#
# Following Cox-Ross-Rubinstein parameterization with continuous dividend yield $q$:
# - $\Delta t = T / n$
# - $u = e^{\sigma\sqrt{\Delta t}}, \quad d = \frac{1}{u} = e^{-\sigma\sqrt{\Delta t}}$
# - $a = e^{(r - q)\Delta t}, \quad p = \frac{a - d}{u - d}$
# - At each node $(i, j)$ during backward induction, an American option takes $\max(\text{continuation value}, \text{intrinsic value})$.
#
# We also extract internal tree Greeks:
# - $\Delta = \frac{f_{1,1} - f_{1,0}}{S_{1,1} - S_{1,0}}$
# - $\Gamma = \frac{\Delta_1 - \Delta_0}{\frac{1}{2}(S_{2,2} - S_{2,0})}$, where $\Delta_1 = \frac{f_{2,2} - f_{2,1}}{S_{2,2} - S_{2,1}}$ and $\Delta_0 = \frac{f_{2,1} - f_{2,0}}{S_{2,1} - S_{2,0}}$
# - $\Theta = \frac{f_{2,1} - f_{0,0}}{2\Delta t}$

# %%
def bs_european_price(option_type: str, S0: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Closed-form Black-Scholes-Merton European option price with continuous dividend yield q."""
    if T <= 0:
        return max(S0 - K, 0.0) if option_type == "call" else max(K - S0, 0.0)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return float(S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    else:
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1))


def binomial_option_pricer(
    option_type: str,
    sigma: float,
    T: float,
    r: float,
    q: float,
    K: float,
    S0: float,
    n: int,
    american: bool = True,
    use_control_variate: bool = False
) -> dict:
    """
    Returns price and internal tree Greeks per 
    """
    if T <= 0:
        intrinsic = max(S0 - K, 0.0) if option_type == "call" else max(K - S0, 0.0)
        delta = (1.0 if S0 > K else 0.0) if option_type == "call" else (-1.0 if S0 < K else 0.0)
        return {"price": intrinsic, "delta": delta, "gamma": 0.0, "theta": 0.0}

    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    a = np.exp((r - q) * dt)
    p = (a - d) / (u - d)
    disc = np.exp(-r * dt)

    # asset prices at step n 
    j = np.arange(n + 1)
    S_T = S0 * (u ** j) * (d ** (n - j))
    if option_type == "call":
        V = np.maximum(S_T - K, 0.0)
    elif option_type == "put":
        V = np.maximum(K - S_T, 0.0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    V_step2, S_step2 = None, None
    V_step1, S_step1 = None, None

    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        j_i = np.arange(i + 1)
        S_i = S0 * (u ** j_i) * (d ** (i - j_i))
        if american:
            intrinsic = np.maximum(S_i - K, 0.0) if option_type == "call" else np.maximum(K - S_i, 0.0)
            V = np.maximum(V, intrinsic)
        if i == 2:
            V_step2, S_step2 = V.copy(), S_i.copy()
        elif i == 1:
            V_step1, S_step1 = V.copy(), S_i.copy()

    price = float(V[0])

    # adjustment using control variate
    if american and use_control_variate:
        euro_tree = binomial_option_pricer(option_type, sigma, T, r, q, K, S0, n, american=False, use_control_variate=False)["price"]
        euro_bs = bs_european_price(option_type, S0, K, T, r, q, sigma)
        price = price + (euro_bs - euro_tree)

    # Internal tree Greeks
    delta = float((V_step1[1] - V_step1[0]) / (S_step1[1] - S_step1[0])) if n >= 1 else np.nan
    if n >= 2:
        delta_1 = (V_step2[2] - V_step2[1]) / (S_step2[2] - S_step2[1])
        delta_0 = (V_step2[1] - V_step2[0]) / (S_step2[1] - S_step2[0])
        gamma = float((delta_1 - delta_0) / (0.5 * (S_step2[2] - S_step2[0])))
        theta = float((V_step2[1] - price) / (2.0 * dt))
    else:
        gamma, theta = np.nan, np.nan

    return {"price": price, "delta": delta, "gamma": gamma, "theta": theta}
