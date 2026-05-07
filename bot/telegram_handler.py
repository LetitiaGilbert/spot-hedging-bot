from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, InputFile
from telegram.ext import ApplicationBuilder, CommandHandler, CallbackQueryHandler, ContextTypes
from persistence import load_data, save_data
from telegram.helpers import escape_markdown
from data_fetcher import get_price
import asyncio, csv, os, math, requests, uuid, time, logging
import matplotlib.pyplot as plt
from math import log, sqrt, exp
from datetime import datetime
from io import StringIO, BytesIO
from utils.greeks import calculate_greeks
import numpy as np
import pandas as pd
from scipy.stats import norm
import pandas as pd

# Environment constants

TELEGRAM_TOKEN = "7639593912:AAEbsmm0LaedNCllwVzboXu9Yf0NAh-SZ7A"
SLIPPAGE_RATE = 0.001
TRANSACTION_FEE_RATE = 0.0005
MIN_HEDGE_UNIT = 0.01
MAX_HEDGE_PERCENT = 0.25
# In-memory task tracking dictionaries

monitor_tasks = {}
auto_hedge_tasks = {}
summary_tasks = {}
user_data = {}

def calculate_adjusted_price(price):
    """
    Calculate adjusted execution price including slippage and transaction fees.
    """
    slippage = price * SLIPPAGE_RATE
    fee = price * TRANSACTION_FEE_RATE
    return price + slippage + fee

def calculate_var(position_value, volatility, confidence_level=0.95, time_horizon=1):
    """
    Calculate Value at Risk (VaR) using the parametric method (Variance-Covariance).
    Args:
        position_value (float): Total value of the asset position in USD.
        volatility (float): Daily standard deviation (in decimal, e.g., 0.02 for 2%).
        confidence_level (float): Confidence level for VaR (default 95%).
        time_horizon (int): Number of days for VaR horizon.
    Returns:
        float: Value at Risk (in USD).
    """
    z_score = norm.ppf(1 - confidence_level)
    var = position_value * volatility * np.sqrt(time_horizon) * -z_score
    return round(var, 2)

def estimate_volatility(prices: list[float]) -> float:
    """
    Estimate daily volatility from historical prices.
    Args:
        prices (list): List of daily closing prices.
    Returns:
        float: Daily volatility (std dev of log returns).
    """
    if not prices or len(prices) < 2:
        raise ValueError("Not enough prices to estimate volatility.")
    returns = np.diff(np.log(prices))
    return np.std(returns)

def calculate_max_drawdown(values):
    """
    Calculate the maximum drawdown from a series of portfolio values.

    Args:
        values (list): List of historical portfolio values.

    Returns:
        float: Maximum drawdown as a decimal (e.g., 0.25 = 25%).
    """

    max_drawdown = 0
    peak = values[0]
    for value in values:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak
        max_drawdown = max(max_drawdown, drawdown)
    return max_drawdown

async def drawdown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Command handler to calculate and send the maximum drawdown to the user.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    history = user_data.get("value_history", [])
    if len(history) < 2:
        await update.message.reply_text("📉 Not enough data to calculate drawdown.")
        return
    max_dd = calculate_max_drawdown(history)
    await update.message.reply_text(f"📉 *Max Drawdown:* {max_dd:.2f}%", parse_mode="Markdown")

async def simulate_drawdown(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Command to simulate a set of predefined portfolio values for drawdown testing.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    all_data[user_id]["value_history"] = [100000, 105000, 98000, 95000, 99000, 97000, 110000]
    save_data(all_data)
    await update.message.reply_text("✅ Simulated portfolio values for drawdown testing.")

def simulate_crash(current_price, drop_pct=10):
    """Simulate a market crash."""
    return current_price * (1 - drop_pct / 100)

def simulate_volatility_spike(current_iv, spike_pct=25):
    """Simulate implied volatility spike."""
    return current_iv * (1 + spike_pct / 100)

async def greeks_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Telegram command to calculate option Greeks for a monitored asset.
    Usage: /greeks <asset>
    """
    try:
        if not context.args:
            await update.message.reply_text("⚠️ Usage: /greeks <asset>")
            return
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring = user_data.get("monitoring", {})
        if monitoring.get("asset") != asset:
            await update.message.reply_text(f"⚠️ You are not monitoring {asset}. Use /monitor_risk first.")
            return
        price = get_price(asset)
        if not price:
            await update.message.reply_text(f"⚠️ Failed to fetch price for {asset}.")
            return
        try:
            price = float(price)
            volatility = float(estimate_volatility(asset)) or 0.6
            if price <= 0 or volatility <= 0:
                raise ValueError("Invalid price or volatility.")
            greeks = calculate_greeks(
                option_type='put',
                S=price,
                K= price * 1.05,
                T=30 / 365,
                r=0.01,
                sigma=volatility
            )
        except Exception as e:
            await update.message.reply_text(f"❌ Error computing Greeks: {e}")
            print(f"[ERROR] Greek calc failed for {asset}: {e}")
            return
        msg = (
            f"📐 *Option Greeks for {asset}*\n"
            f"• Price: ${price:,.2f}\n"
            f"• Volatility: {volatility:.2%}\n\n"
            f"• Delta:  `{greeks['delta']:.4f}`\n"
            f"• Gamma:  `{greeks['gamma']:.4f}`\n"
            f"• Theta:  `{greeks['theta']:.4f}`\n"
            f"• Vega:   `{greeks['vega']:.4f}`"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    except (IndexError, ValueError):
        await update.message.reply_text("⚠️ Usage: /greeks <asset>")
    except Exception as e:
        print(f"❌ Error in greeks_command: {e}")
        await update.message.reply_text("❌ An error occurred while calculating Greeks.")

def calculate_greeks(option_type, S, K, T, r, sigma):
    """
    Calculate the Black-Scholes option Greeks for a European option.

    Args:
        option_type (str): 'call' or 'put'
        S (float): Spot price of the asset
        K (float): Strike price of the option
        T (float): Time to maturity in years
        r (float): Risk-free interest rate
        sigma (float): Volatility of the underlying asset

    Returns:
        dict: A dictionary containing delta, gamma, theta, and vega
    """
    try:
        S = float(S)
        K = float(K)
        T = float(T)
        r = float(r)
        sigma = float(sigma)
        print(f"[DEBUG] Greeks: S={S}, K={K}, T={T}, r={r}, sigma={sigma}")
        if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
            raise ValueError("Inputs to Greeks must be > 0")
        d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)
        if option_type.lower() == 'call':
            delta = norm.cdf(d1)
            theta = (-S * norm.pdf(d1) * sigma / (2 * sqrt(T)) -
                     r * K * exp(-r * T) * norm.cdf(d2)) / 365
        elif option_type.lower() == 'put':
            delta = -norm.cdf(-d1)
            theta = (-S * norm.pdf(d1) * sigma / (2 * sqrt(T)) +
                     r * K * exp(-r * T) * norm.cdf(-d2)) / 365
        else:
            raise ValueError("option_type must be 'call' or 'put'")
        gamma = norm.pdf(d1) / (S * sigma * sqrt(T))
        theta = -((S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)))
        vega = S * norm.pdf(d1) * sqrt(T) / 100
        return {
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega
        }
    except Exception as e:
        print(f"[ERROR] calculate_greeks failed: {e}")
        return {
            "delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "error": str(e)
        }

"""
    Fetch spot price of the given asset from Bybit, Deribit, Coingecko, Binance, Coinbase exchange.

    Args:
        asset (str): Asset symbol (e.g., BTC)

    Returns:
        float: Latest spot price, or None if failed.
    """
def fetch_bybit_price(asset):
    try:
        response = requests.get("https://api.bybit.com/v5/market/tickers?category=spot", timeout=5)
        response.raise_for_status()
        data = response.json()
        for ticker in data.get("result", {}).get("list", []):
            if ticker["symbol"] == asset + "USDT":
                return float(ticker["lastPrice"])
    except Exception as e:
        print(f"❌ Bybit fetch error: {e}")
        return None

def fetch_deribit_price(asset):
    try:
        instrument = asset + "-PERPETUAL"
        response = requests.get(f"https://www.deribit.com/api/v2/public/ticker?instrument_name={instrument}", timeout=5)
        response.raise_for_status()
        data = response.json()
        return float(data["result"]["last_price"])
    except Exception as e:
        print(f"❌ Deribit fetch error: {e}")
        return None

def fetch_coingecko_price(asset):
    try:
        id_map = {
            "BTC": "bitcoin",
            "ETH": "ethereum",
            "SOL": "solana"
        }
        coin_id = id_map.get(asset.upper())
        if not coin_id:
            print(f"❌ Unsupported asset for CoinGecko: {asset}")
            return None
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return response.json()[coin_id]["usd"]
    except Exception as e:
        print(f"❌ CoinGecko fetch error: {e}")
        return None

def fetch_binance_price(asset):
    try:
        symbol = asset.upper() + "USDT"
        url = f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return float(response.json()["price"])
    except Exception as e:
        print(f"❌ Binance fetch error: {e}")
        return None

def fetch_coinbase_price(asset):
    try:
        symbol = asset.upper() + "-USD"
        url = f"https://api.coinbase.com/v2/prices/{symbol}/spot"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return float(response.json()["data"]["amount"])
    except Exception as e:
        print(f"❌ Coinbase fetch error: {e}")
        return None

def fetch_price_history(asset: str, days: int = 30, retries: int = 3, delay: float = 1.5) -> list[float]:
    """
    Fetch historical daily closing prices for a cryptocurrency asset using CoinGecko API.

    Args:
        asset (str): Symbol of the crypto asset (e.g., "BTC", "ETH").
        days (int): Number of days of history to fetch (default: 30).
        retries (int): Number of retry attempts if request fails (default: 3).
        delay (float): Delay (in seconds) between retries (default: 1.5s).

    Returns:
        list[float]: List of daily prices (floats), or empty list if fetch fails.
    """
    id_map = {
        "BTC": "bitcoin",
        "ETH": "ethereum",
        "SOL": "solana"
    }
    coin_id = id_map.get(asset.upper())
    if not coin_id:
        print(f"❌ Unsupported asset for historical data: {asset}")
        return []

    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {
        "vs_currency": "usd",
        "days": days,
        "interval": "daily"
    }

    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=5)
            resp.raise_for_status()
            raw_prices = resp.json().get("prices", [])
            prices = [float(p[1]) for p in raw_prices if p[1] is not None]

            if len(prices) < 2:
                print(f"⚠️ Not enough historical data for {asset}. Got {len(prices)} prices.")
                return []

            return prices

        except Exception as e:
            print(f"❌ Attempt {attempt+1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                print(f"❌ All {retries} attempts to fetch {asset} history failed.")
                return []

def setup_logger(name: str, log_file: str = "bot.log", level=logging.INFO):
    """Setup and return a logger with file + stream handlers."""
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s')
    handler = logging.FileHandler(log_file)
    stream_handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.addHandler(stream_handler)
    return logger
logger = setup_logger("RiskAlerts")

def check_thresholds(user_data: dict, risk_metrics: dict) -> list:
    """
    Check if user-defined risk thresholds are breached.
    Returns list of alerts if thresholds breached.
    """
    alerts = []
    thresholds = user_data.get("thresholds", {})
    for metric in ['delta', 'gamma', 'theta', 'vega', 'var', 'max_drawdown']:
        limit = thresholds.get(metric)
        value = risk_metrics.get(metric)
        if limit is not None and abs(value) > limit:
            alerts.append(f"⚠️ {metric.upper()} breach: {value:.4f} > {limit:.4f}")
            logger.warning(f"Threshold Breach: {metric}={value:.4f}, limit={limit:.4f}")
    return alerts

def protective_put(position_size, current_price, strike_price, premium):
    """
    Protective Put: Buy a put option to protect downside.
    """
    cost = premium * position_size
    payoff = max(strike_price - current_price, 0) * position_size - cost
    return payoff, cost

def covered_call(position_size, current_price, strike_price, premium):
    """
    Covered Call: Sell a call option while holding asset.
    """
    revenue = premium * position_size
    capped_gain = max(strike_price - current_price, 0) * position_size
    return capped_gain + revenue, revenue

def rebalance_delta(current_delta, threshold, position_size):
    """
    Rebalance to keep delta within threshold.
    Returns new hedge size required.
    """
    if abs(current_delta) <= threshold:
        return 0.0
    return -current_delta * position_size

def collar(position_size, spot, put_strike, put_premium, call_strike, call_premium):
    """
    Collar: Long put + short call.
    """
    total_cost = put_premium - call_premium
    protection_range = (put_strike, call_strike)
    return protection_range, total_cost * position_size

def generate_alert_message(asset: str, metrics: dict, actions: list) -> str:
    """
    Generate a formatted risk alert message with portfolio metrics and suggested actions.

    Args:
        asset (str): The asset symbol (e.g., "BTC").
        metrics (dict): Dictionary containing risk metrics like delta, gamma, theta, vega, var, and max_drawdown.
        actions (list): List of recommended actions as strings.

    Returns:
        str: Formatted alert message string for Telegram.
    """
    msg = f"🚨 Risk Alert for {asset} 🚨\n"
    msg += "\n".join(actions)
    msg += f"\n\n📊 Current Metrics:\n"
    msg += f"• Δ: {metrics['delta']:.4f}, Γ: {metrics['gamma']:.4f}, Θ: {metrics['theta']:.4f}, Vega: {metrics['vega']:.4f}\n"
    msg += f"• VaR: {metrics['var']:.2f}, Max Drawdown: {metrics['max_drawdown']:.2f}%\n"
    return msg

def get_alert_buttons():
    """
    Create an inline keyboard with risk management action buttons for Telegram.

    Returns:
        InlineKeyboardMarkup: A markup object containing buttons for hedging, threshold adjustment, and analytics view.
    """
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🛡 Hedge Now", callback_data="hedge_now")],
        [InlineKeyboardButton("⚙️ Adjust Threshold", callback_data="adjust_threshold")],
        [InlineKeyboardButton("📈 View Analytics", callback_data="view_analytics")]
    ])

def compute_correlation_matrix(assets):
    """
    Compute the correlation matrix of returns for a list of crypto assets based on historical price data.

    Args:
        assets (list): List of asset symbols (e.g., ["BTC", "ETH", "SOL"]).

    Returns:
        pd.DataFrame or None: A correlation matrix of asset returns if at least 2 valid assets are found, else None.
    """

    price_histories = {}
    for asset in assets:
        prices = fetch_price_history(asset)
        if prices:
            returns = np.diff(prices) / prices[:-1]
            price_histories[asset] = returns
        else:
            print(f"⚠️ No data for {asset}, skipping.")
    if len(price_histories) < 2:
        return None
    df = pd.DataFrame(price_histories)
    correlation_matrix = df.corr()
    return correlation_matrix

async def stress_test(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Perform a stress test by simulating changes in price and implied volatility,
    and calculate the resulting portfolio value and Greeks.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Context with command arguments.

    Usage:
        /stress_test <asset> <price_change_%> <vol_change_%>
    """
    try:
        asset = context.args[0].upper()
        price_change = float(context.args[1]) / 100
        vol_change = float(context.args[2]) / 100
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring = user_data.get("monitoring", {})
        position_size = monitoring.get("position_size")
        price = get_price(asset)
        if not price or not position_size:
            await update.message.reply_text("⚠️ No price or position data available. Use /monitor_risk first.")
            return
        current_price = price
        base_vol = 0.6
        stress_price = current_price * (1 + price_change)
        stress_vol = base_vol * (1 + vol_change)
        greeks = calculate_greeks("put", S=stress_price, K=stress_price, T=30 / 365, r=0.01, sigma=stress_vol)
        stressed_value = position_size * stress_price
        pnl_change = (stress_price - current_price) * position_size
        msg = (
            f"📉 *Stress Test Result for {asset}*\n"
            f"• Simulated Price: ${stress_price:,.2f} ({price_change*100:+.1f}%)\n"
            f"• Implied Volatility: {stress_vol*100:.1f}% ({vol_change*100:+.1f}%)\n"
            f"• Portfolio Value: ${stressed_value:,.2f} (Δ ${pnl_change:,.2f})\n\n"
            f"*Option Greeks (at stressed level)*:\n"
            f"• Gamma: `{greeks['gamma']:.4f}`\n"
            f"• Theta: `{greeks['theta']:.2f}`\n"
            f"• Vega:  `{greeks['vega']:.2f}`"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")
    except (IndexError, ValueError):
        await update.message.reply_text("⚠️ Usage:\n/stress_test <asset> <price_change_%> <vol_change_%>")
    except Exception as e:
        print(f"❌ Error in stress_test: {e}")
        await update.message.reply_text("❌ Error occurred during stress test.")

def get_price(asset: str, source: str = "binance") -> float | None:
    """
    Fetch the latest price for the specified asset from the selected exchange.

    Args:
        asset (str): Asset symbol (e.g., "BTC").
        source (str, optional): Data source name ("binance", "bybit", etc.). Defaults to "binance".

    Returns:
        float | None: Latest price if successful, else None.
    """
    asset = asset.upper()
    try:
        if source == "bybit":
            return fetch_bybit_price(asset)
        elif source == "deribit":
            return fetch_deribit_price(asset)
        elif source == "coingecko":
            return fetch_coingecko_price(asset)
        elif source == "binance":
            return fetch_binance_price(asset)
        elif source == "coinbase":
            return fetch_coinbase_price(asset)
        else:
            print(f"⚠️ Unknown source '{source}', defaulting to CoinGecko")
            return fetch_coingecko_price(asset)
    except Exception as e:
        print(f"❌ Error in get_price({asset}, {source}): {e}")
        return None

def plot_pnl_series(pnl_series, filename="pnl_chart.png"):
    """
    Plot and save a line chart of PnL (profit and loss) over time.

    Args:
        pnl_series (list): List of profit/loss values.
        filename (str): Output file name for the PNG image.

    Returns:
        str: File path of the saved plot image.
    """
    plt.figure(figsize=(8,4))
    plt.plot(pnl_series, label="PnL")
    plt.title("PnL Over Time")
    plt.xlabel("Time")
    plt.ylabel("Profit/Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    return filename

async def portfolio_chart(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Generate and send two portfolio risk charts to the user:
    1. Asset-wise portfolio allocation (pie chart)
    2. Delta exposure and 1-day VaR by asset (bar chart)

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram command context.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    portfolio = user_data.get("portfolio", {})
    if not portfolio:
        await update.message.reply_text("📭 No portfolio data found. Use /monitor_risk to track assets.")
        return
    labels = []
    sizes = []
    delta_exposures = []
    vars_ = []
    for asset, data in portfolio.items():
        position_size = data.get("position_size", 0)
        strategy = data.get("strategy", "unhedged")
        price = get_price(asset)
        if not price:
            continue
        value = position_size * price
        delta_multiplier = {
            "delta_neutral": 0.0,
            "protective_put": 0.7,
            "collar": 0.5,
            "covered_call": 0.9
        }.get(strategy, 1.0)
        delta = position_size * delta_multiplier
        var = estimate_var(value)
        labels.append(asset)
        sizes.append(value)
        delta_exposures.append(delta)
        vars_.append(var)
    if not sizes:
        await update.message.reply_text("⚠️ Failed to fetch prices for chart generation.")
        return
    fig1, ax1 = plt.subplots()
    ax1.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
    ax1.axis("equal")
    buf1 = BytesIO()
    plt.savefig(buf1, format='png')
    buf1.seek(0)
    plt.close(fig1)
    x = range(len(labels))
    fig2, ax2 = plt.subplots()
    ax2.bar(x, delta_exposures, width=0.4, label='Delta Exposure')
    ax2.bar([i + 0.4 for i in x], vars_, width=0.4, label='1-Day VaR', color='orange')
    ax2.set_xticks([i + 0.2 for i in x])
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Value ($)")
    ax2.set_title("Asset-wise Delta Exposure & 1-Day VaR")
    ax2.legend()
    plt.tight_layout()
    buf2 = BytesIO()
    plt.savefig(buf2, format='png')
    buf2.seek(0)
    plt.close(fig2)
    await update.message.reply_photo(photo=buf1, caption="📊 *Portfolio Allocation by Asset*", parse_mode="Markdown")
    await update.message.reply_photo(photo=buf2, caption="📉 *Risk Exposure: Delta & VaR*", parse_mode="Markdown")

def generate_portfolio_summary(user_data: dict, metrics: dict) -> str:
    """
    Create a human-readable summary of the user's portfolio and risk metrics.

    Args:
        user_data (dict): Dictionary containing user's tracked positions and strategy.
        metrics (dict): Aggregated risk metrics (delta, vega, VaR, max drawdown).

    Returns:
        str: Formatted summary string.
    """
    lines = [
        "📊 Portfolio Summary:",
        f"Assets Monitored: {', '.join(user_data.get('positions', {}).keys())}",
        f"Strategy: {user_data.get('strategy')}",
        f"Total Delta: {metrics['delta']:.4f}",
        f"Total Vega: {metrics['vega']:.4f}",
        f"VaR: {metrics['var']:.2f}",
        f"Max Drawdown: {metrics['max_drawdown']:.2f}%"
    ]
    return "\n".join(lines)

def estimate_var(position_value, volatility=0.04, confidence_z=1.65):
    """
    Estimate Value at Risk (VaR) using a simplified linear formula.

    Args:
        position_value (float): Value of the position.
        volatility (float, optional): Expected volatility. Default is 0.04.
        confidence_z (float, optional): Z-score for the confidence level. Default is 1.65 (95%).

    Returns:
        float: Estimated VaR.
    """
    return position_value * volatility * confidence_z

async def monitor_risk(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Track the user's crypto asset exposure and determine if hedging is needed.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Contains args: <asset> <size> <risk_threshold> [exchange].

    Usage:
        /monitor_risk <asset> <size> <risk_threshold> [exchange]
    """
    try:
        if len(context.args) < 3:
            await update.message.reply_text("⚠️ Usage:\n/monitor_risk <asset> <size> <risk_threshold> [exchange]")
            return
        asset = context.args[0].upper()
        size = float(context.args[1])
        threshold = float(context.args[2])
        exchange = context.args[3].lower() if len(context.args) >= 4 else "bybit"  # Default to Bybit
        if threshold <= 0 or size <= 0:
            await update.message.reply_text("⚠️ Position size and risk threshold must be positive numbers.")
            return
        price = get_price(asset, exchange)
        if not price:
            await update.message.reply_text(f"⚠️ Failed to fetch {asset} price from {exchange}.")
            return
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        user_data["monitoring"] = {
            "asset": asset,
            "position_size": size,
            "risk_threshold": threshold,
            "exchange": exchange,
            "entry_price": price
        }
        portfolio = user_data.get("portfolio", {})
        portfolio[asset] = {
            "position_size": size,
            "strategy": "unhedged",
            "exchange": exchange
        }
        user_data["portfolio"] = portfolio
        all_data[user_id] = user_data
        save_data(all_data)
        threshold_exposure = threshold * size
        current_exposure = size
        hedge_needed = max(0, current_exposure - threshold_exposure)
        estimated_cost = hedge_needed * price
        price = get_price(asset, exchange)
        if price:
            value = size * price
            user_data.setdefault("value_history", []).append(value)
        await update.message.reply_text(
            f"🥮 Monitoring Risk for {asset}:\n"
            f"• Position Size: {size} {asset}\n"
            f"• Delta Risk Threshold: {threshold * 100:.1f}%\n"
            f"• Exchange: {exchange.capitalize()}\n"
            f"📈 Current Price: ${price:,.2f}\n"
            f"{'⚠️ Delta Exposure Exceeded!' if hedge_needed > 0 else '✅ Within acceptable exposure.'}\n"
            f"• Current Delta Exposure: {current_exposure:.4f}\n"
            f"• Threshold: {threshold_exposure:.4f}\n"
            f"• 🛡 Recommended Hedge: {hedge_needed:.4f} {asset}\n"
            f"• 💸 Estimated Hedge Cost: ${estimated_cost:,.2f}"
        )
    except (ValueError, IndexError):
        await update.message.reply_text("⚠️ Invalid input. Usage:\n/monitor_risk <asset> <size> <risk_threshold> [exchange]")
    except Exception as e:
        print(f"❌ Error in monitor_risk: {e}")
        await update.message.reply_text("❌ An unexpected error occurred.")

async def rebalance_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Analyze whether the user's portfolio is aligned with the risk threshold
    and suggest rebalancing if deviation exceeds tolerance.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Contains the asset as a command argument.

    Usage:
        /rebalance_check <asset>
    """
    try:
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring = user_data.get("monitoring", {})
        portfolio = user_data.get("portfolio", {})
        if not monitoring or asset != monitoring.get("asset"):
            await update.message.reply_text(f"⚠️ No monitoring data found for {asset}. Use /monitor_risk first.")
            return
        position_size = monitoring["position_size"]
        risk_threshold = monitoring["risk_threshold"]
        price = get_price(asset)
        if not price:
            await update.message.reply_text(f"⚠️ Failed to fetch {asset} price.")
            return
        delta_exposure = position_size
        allowed_exposure = risk_threshold * position_size
        hedge_history = user_data.get("hedge_history", {}).get(asset, [])
        total_hedged = sum(h.get("hedged", 0) for h in hedge_history)
        unhedged_exposure = delta_exposure - total_hedged
        deviation = abs(unhedged_exposure - allowed_exposure)
        if deviation < 0.01:
            await update.message.reply_text("✅ Portfolio is well balanced. No rebalancing needed.")
            return
        cost = deviation * price
        await update.message.reply_text(
            f"🔁 Rebalancing Suggestion for {asset}:\n"
            f"• Total Position: {delta_exposure:.4f} {asset}\n"
            f"• Hedge Target: {allowed_exposure:.4f} {asset}\n"
            f"• Currently Hedged: {total_hedged:.4f} {asset}\n"
            f"• Hedge Deviation: {deviation:.4f} {asset}\n"
            f"• Estimated Hedge Cost: ${cost:,.2f}",
            reply_markup=InlineKeyboardMarkup([
                [InlineKeyboardButton("🛡 Hedge Now", callback_data=f"hedge_now {asset}")],
            ])
        )
    except (IndexError, ValueError):
        await update.message.reply_text("⚠️ Usage:\n/rebalance_check <asset>")
    except Exception as e:
        print(f"❌ Error in rebalance_check: {e}")
        await update.message.reply_text("❌ Failed to perform rebalancing check.")

async def portfolio_analytics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Perform detailed analysis of the user's entire portfolio, including:
    - Position sizes
    - Hedging coverage
    - Simulated drawdown
    - Delta exposure
    - 1-day VaR

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram command context.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    portfolio = user_data.get("portfolio", {})
    strategy_map = user_data.get("strategy", {})
    hedge_history = user_data.get("hedge_history", {})
    if not portfolio:
        await update.message.reply_text("📭 No portfolio data found. Use /monitor_risk to track assets.")
        return
    total_value = 0
    total_var = 0
    total_delta = 0
    total_hedged = 0
    total_position = 0
    response_lines = ["📊 *Portfolio Risk Summary*:\n"]
    for asset, data in portfolio.items():
        position_size = data["position_size"]
        price = get_price(asset)
        if not price:
            response_lines.append(escape_markdown(f"• {asset}: ❌ Failed to fetch price"))
            continue
        strategy = data.get("strategy", "unhedged")
        value = position_size * price
        total_value += value
        total_position += position_size
        hedged_amount = sum([h['hedged'] for h in hedge_history.get(asset, [])])
        hedge_pct = (hedged_amount / position_size) * 100 if position_size else 0
        total_hedged += hedged_amount
        delta_multiplier = {
            "delta_neutral": 0.0,
            "protective_put": 0.7,
            "collar": 0.5,
            "covered_call": 0.9
        }.get(strategy, 1.0)
        delta = position_size * delta_multiplier
        total_delta += delta
        var = estimate_var(value)
        total_var += var
        drawdown_pct = 0.30
        unhedged_loss = position_size * price * drawdown_pct
        hedged_loss = unhedged_loss * (1 - delta_multiplier)
        response_lines.append(escape_markdown(
            f"  ├─ Simulated Drawdown (30% drop):\n"
            f"  ├─ Unhedged Loss: ${unhedged_loss:,.2f}\n"
            f"  ├─ Mitigated by Strategy: ${unhedged_loss - hedged_loss:,.2f}\n"
            f"  └─ Net Exposure Loss: ${hedged_loss:,.2f}"
        ))
        response_lines.append(escape_markdown(
            f"\n• {asset}:\n"
            f"  ├─ Size: {position_size:.4f} × ${price:,.2f} = ${value:,.2f}\n"
            f"  ├─ Strategy: {strategy}\n"
            f"  ├─ Hedged Exposure: {hedged_amount:.4f} {asset} ({hedge_pct:.1f}%)\n"
            f"  ├─ Delta Exposure: {delta:.4f}\n"
            f"  └─ 1-Day VaR: ${var:,.2f}"
        ))
    agg_hedge_pct = (total_hedged / total_position) * 100 if total_position else 0
    response_lines.append(escape_markdown(f"\n💼 Total Portfolio Value: ${total_value:,.2f}"))
    response_lines.append(escape_markdown(f"📐 Aggregated Delta Exposure: {total_delta:.4f}"))
    response_lines.append(escape_markdown(f"🛡️ Total Hedging Coverage: {total_hedged:.4f} ({agg_hedge_pct:.1f}%)"))
    response_lines.append(escape_markdown(f"📉 Estimated 1-Day VaR (95%): ${estimate_var(total_value):,.2f}"))
    response_lines.append(escape_markdown(f"\n⚠️ Simulated Portfolio Drawdown (30% crash): ${total_value * drawdown_pct:,.2f}"))
    drawdown_pct = 0.30
    total_unhedged_loss = total_value * drawdown_pct
    total_hedged_loss = 0.0
    for asset, data in portfolio.items():
        position_size = data["position_size"]
        price = get_price(asset)
        strategy = data.get("strategy", "unhedged")
        delta_multiplier = {
            "delta_neutral": 0.0,
            "protective_put": 0.7,
            "collar": 0.5,
            "covered_call": 0.9
        }.get(strategy, 1.0)
        value = position_size * price
        unhedged_loss = value * drawdown_pct
        hedged_loss = unhedged_loss * (1 - delta_multiplier)
        total_hedged_loss += hedged_loss
    portfolio_mitigated = total_unhedged_loss - total_hedged_loss
    response_lines.append(escape_markdown("\n🔎 Portfolio-Level Drawdown Analysis:"))
    response_lines.append(escape_markdown(f"• Unhedged Loss (30% drop): ${total_unhedged_loss:,.2f}"))
    response_lines.append(escape_markdown(f"• Mitigated by Strategies: ${portfolio_mitigated:,.2f}"))
    response_lines.append(escape_markdown(f"• Net Portfolio Loss: ${total_hedged_loss:,.2f}"))
    await update.message.reply_text("\n".join(response_lines), parse_mode="Markdown")

async def portfolio_risk(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Provide real-time portfolio risk metrics including:
    - Greeks (Δ, Γ, Θ, ν)
    - Value at Risk (VaR)
    - Max Drawdown (if PnL series is long enough)

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram command context.
    """
    user_id = str(update.effective_user.id)
    if user_id not in user_data or not user_data[user_id].get("positions"):
        await update.message.reply_text("No active positions found.")
        return
    positions = user_data[user_id]["positions"]
    pnl_series = user_data.get("pnl_series", [])
    risk_report = []
    greeks = aggregate_portfolio_greeks(positions)
    risk_report.append(f"📊 Portfolio Greeks:\nΔ: {greeks['delta']:.2f}, Γ: {greeks['gamma']:.2f}, Θ: {greeks['theta']:.2f}, ν: {greeks['vega']:.2f}")
    if len(pnl_series) > 10:
        var = calculate_var(pnl_series)
        mdd = calculate_max_drawdown(pnl_series)
        risk_report.append(f"📉 VaR (95%): {var:.2f}")
        risk_report.append(f"📉 Max Drawdown: {mdd:.2f}")
    else:
        risk_report.append("📉 VaR & Drawdown: Not enough PnL data")
    await update.message.reply_text("\n".join(risk_report))

async def stress_test(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Visualize stress test results based on historical PnL from hedging activity.
    Displays a PnL-over-time chart and computes basic stats.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        pnl_series = user_data.get("pnl_series", [])
        print(f"[DEBUG] pnl_series: {pnl_series}")
        if not pnl_series or len(pnl_series) < 1:
            await update.message.reply_text("⚠️ No PnL data available. Try running /hedge_now twice to generate it.")
            return
        cumulative_pnl = sum(pnl_series)
        avg_pnl = cumulative_pnl / len(pnl_series)
        total_events = len(pnl_series)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(pnl_series, marker='o', color='blue', label='PnL per Hedge')
        ax.axhline(0, color='red', linestyle='--', linewidth=1)
        ax.set_title("Stress Test: PnL over Time")
        ax.set_xlabel("Hedge Event")
        ax.set_ylabel("PnL ($)")
        ax.legend()
        ax.grid(True)
        fig_path = f"/tmp/pnl_chart_{uuid.uuid4().hex}.png"
        plt.savefig(fig_path)
        plt.close(fig)
        caption = (
            f"📉 *Stress Test: Hedge PnL Over Time*\n\n"
            f"• Total Events: {total_events}\n"
            f"• Average PnL: ${avg_pnl:,.2f}\n"
            f"• Cumulative PnL: ${cumulative_pnl:,.2f}\n"
            f"🔍 Trend shown above:"
        )
        with open(fig_path, "rb") as f:
            await context.bot.send_photo(
                chat_id=update.effective_chat.id,
                photo=f,
                caption=caption,
                parse_mode="Markdown"
            )
        os.remove(fig_path)
    except Exception as e:
        print(f"❌ Error in /stress_test: {e}")
        await update.message.reply_text("❌ Error generating stress test report.")

async def slippage_check(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Estimate slippage cost based on simulated order book and given trade size.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Requires two arguments: price and size.

    Usage:
        /slippage_check <price> <size>
    """
    if len(context.args) < 2:
        await update.message.reply_text("Usage: /slippage_check <price> <size>")
        return
    try:
        price = float(context.args[0])
        size = float(context.args[1])
    except ValueError:
        await update.message.reply_text("Invalid input.")
        return
    order_book = [(price * 1.001 + i * 0.1, 1) for i in range(10)]  # Simulated order book
    slip = estimate_slippage(price, size, order_book)
    await update.message.reply_text(f"Estimated slippage: {slip:.2f}")

def estimate_slippage(ideal_price, order_size, order_book):
    """
    Estimate slippage when executing an order against an order book.

    Parameters:
        ideal_price (float): The target/expected execution price (e.g., best bid or ask)
        order_size (float): The size of the order to be executed
        order_book (list): List of (price, quantity) tuples sorted by price ascending for buys

    Returns:
        float: Estimated slippage (executed average price - ideal price)
    """
    cost = 0.0
    filled = 0.0
    for level_price, level_size in order_book:
        available = min(level_size, order_size - filled)
        cost += available * level_price
        filled += available
        if filled >= order_size:
            break
    if filled < order_size:
        avg_price = cost / filled if filled > 0 else ideal_price
        return avg_price - ideal_price
    avg_exec_price = cost / order_size
    return avg_exec_price - ideal_price

async def pnl_report(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Generate a detailed PnL attribution report for the user's most recent hedge,
    including hedge cost and net performance comparison.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context.
    """

    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    monitoring = user_data.get("monitoring", {})
    hedge_history = user_data.get("hedge_history", {})
    asset = monitoring.get("asset")
    size = monitoring.get("position_size")
    last_hedge = user_data.get("last_hedge", {})
    entry_price = last_hedge.get("entry_price")
    if not (asset and size and entry_price):
        await update.message.reply_text("⚠️ No monitored position with entry price found.")
        return
    current_price = get_price(asset)
    if not current_price:
        await update.message.reply_text(f"❌ Failed to fetch price for {asset}")
        return
    unhedged_pnl = (current_price - entry_price) * size
    total_hedge_cost = sum(h['cost'] for h in hedge_history.get(asset, []))
    hedged_pnl = unhedged_pnl - total_hedge_cost
    msg = (
        f"📊 *PnL Attribution Report: {asset}*\n"
        f"• Entry Price: ${entry_price:,.2f}\n"
        f"• Current Price: ${current_price:,.2f}\n"
        f"• Position Size: {size} {asset}\n\n"
        f"• Unhedged PnL: ${unhedged_pnl:,.2f}\n"
        f"• Hedge Cost: ${total_hedge_cost:,.2f}\n"
        f"• ➖ Hedged PnL: ${hedged_pnl:,.2f}\n"
    )
    if hedged_pnl > unhedged_pnl:
        msg += f"\n✅ *Hedge Benefit*: Saved ${hedged_pnl - unhedged_pnl:,.2f}"
    else:
        msg += f"\n⚠️ *Hedge Cost*: Lost ${unhedged_pnl - hedged_pnl:,.2f} from hedging"
    await update.message.reply_text(msg, parse_mode="Markdown")

async def stop_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Stop the periodic portfolio summary task for the user.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context.
    """
    user_id = str(update.effective_user.id)
    task = summary_tasks.pop(user_id, None)
    if task:
        task.cancel()
        await update.message.reply_text("✅ Periodic summary stopped.")
    else:
        await update.message.reply_text("⚠️ No periodic summary running.")

async def start_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Start a periodic task that sends portfolio summaries at a fixed interval
    including Greeks, VaR, drawdown, and strategy info.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Requires interval in minutes.

    Usage:
        /start_summary <minutes>
    """
    user_id = str(update.effective_user.id)
    if user_id in summary_tasks:
        await update.message.reply_text("⚠️ Periodic summary is already running.")
        return
    try:
        args = context.args if hasattr(context, "args") else update.message.text.split()[1:]
        interval = float(args[0]) if len(args) > 0 else 1.0
        if interval < 1:
            await update.message.reply_text("⚠️ Interval must be at least 1 minute.")
            return
    except (ValueError, IndexError):
        await update.message.reply_text("⚠️ Invalid interval. Usage: /start_summary <minutes>")
        return
    async def summary_loop(user_id, context, chat_id, interval):
        try:
            while True:
                try:
                    all_data = await asyncio.to_thread(load_data)
                    user_data = all_data.get(user_id, {})
                    asset = user_data.get("asset", "BTC")
                    try:
                        position_size = float(user_data.get("position_size", 1.0))
                    except Exception:
                        position_size = 1.0
                    current_price = await asyncio.to_thread(get_price, asset)
                    if not current_price:
                        raise ValueError(f"Couldn't fetch price for {asset}")
                    current_price = float(current_price)
                    price_history = await asyncio.to_thread(fetch_price_history, asset)
                    if not price_history or len(price_history) < 2:
                        print(f"⚠️ [{asset}] Price history unavailable or too short. Using fallback values.")
                        volatility = 0.6
                        var = 0.0
                        drawdown = 0.0
                    else:
                        volatility = float(estimate_volatility(price_history))
                        position_value = position_size * current_price
                        var = calculate_var(position_value, volatility)
                        drawdown = calculate_max_drawdown(price_history)
                    if current_price <= 0 or volatility <= 0:
                        raise ValueError("Invalid input to Greeks: price or volatility <= 0")
                    greeks = calculate_greeks(
                        option_type="put",
                        S=current_price,
                        K=current_price,
                        T=30 / 365,
                        r=0.01,
                        sigma=volatility
                    )
                    user_data["portfolio_greeks"] = greeks
                    user_data["var"] = var
                    user_data["drawdown"] = drawdown
                    all_data[user_id] = user_data
                    await asyncio.to_thread(save_data, all_data)
                    delta = greeks.get("delta", 0)
                    gamma = greeks.get("gamma", 0)
                    theta = greeks.get("theta", 0)
                    vega = greeks.get("vega", 0)
                    strategy = user_data.get("strategy", "Not Selected")
                    threshold = user_data.get("risk_threshold", "Not Set")
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    summary_msg = (
                        f"📊 *Periodic Portfolio Summary* ({timestamp})\n"
                        f"🔹 Asset: `{asset}` | Position: `{position_size}`\n"
                        f"🔸 Strategy: `{strategy}` | Threshold: `{threshold}`\n\n"
                        f"*Greeks:*\n"
                        f"• Delta: `{delta:.4f}`\n"
                        f"• Gamma: `{gamma:.4f}`\n"
                        f"• Theta: `{theta:.4f}`\n"
                        f"• Vega: `{vega:.4f}`\n\n"
                        f"*Risk Metrics:*\n"
                        f"• VaR: `{var:.2f}`\n"
                        f"• Max Drawdown: `{drawdown:.4f}`"
                    )
                    await context.bot.send_message(
                        chat_id=chat_id,
                        text=summary_msg,
                        parse_mode="Markdown"
                    )
                    await asyncio.sleep(interval * 60)
                except Exception as e:
                    print(f"[ERROR] Error in summary loop: {e}")
                    await context.bot.send_message(
                        chat_id=chat_id,
                        text=f"❌ Error in summary loop:\n`{str(e)}`",
                        parse_mode="Markdown"
                    )
        except asyncio.CancelledError:
            print(f"[SUMMARY] Cancelled summary for user {user_id}")
    task = asyncio.create_task(summary_loop(user_id, context, update.effective_chat.id, interval))
    summary_tasks[user_id] = task
    await update.message.reply_text(f"✅ Started periodic summary every {interval} minutes.")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /start command. Sends a welcome message with inline keyboard
    to monitor BTC or stop monitoring.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    keyboard = [
        [InlineKeyboardButton("Monitor BTC", callback_data='monitor_btc')],
        [InlineKeyboardButton("Stop Monitoring", callback_data='stop')],
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)
    await update.effective_message.reply_text(
        'Welcome to the Spot Hedging Bot! 👋\nChoose an action:',
        reply_markup=reply_markup
    )

async def hedge_now(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Manually execute a hedge based on user-specified percentage.
    Supports both perpetual and protective put strategies with
    risk checks (slippage, cost limits, thresholds).

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): 
            Expects command arguments: <asset> [percentage]

    Usage:
        /hedge_now BTC 50
    """
    try:
        asset = context.args[0].upper()
        percentage = float(context.args[1]) if len(context.args) > 1 else 100.0
        if not 0 < percentage <= 100:
            await update.effective_message.reply_text("⚠️ Enter a valid percentage (1-100).")
            return
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring_data = user_data.get("monitoring")
        portfolio = user_data.get("portfolio", {})
        if not monitoring_data or monitoring_data.get("asset") != asset:
            await update.effective_message.reply_text(f"⚠️ No monitoring data found for {asset}. Use /monitor_risk first.")
            return
        position_size = monitoring_data["position_size"]
        risk_threshold = monitoring_data["risk_threshold"]
        delta_exposure = position_size
        threshold_exposure = risk_threshold * position_size
        hedge_needed = delta_exposure - threshold_exposure
        if hedge_needed <= 0:
            await update.effective_message.reply_text("✅ Delta exposure is within threshold. No hedge required.")
            return
        hedge_amount = hedge_needed * (percentage / 100)
        max_allowed_hedge = MAX_HEDGE_PERCENT * position_size
        hedge_amount = min(hedge_amount, max_allowed_hedge)
        if hedge_amount < MIN_HEDGE_UNIT:
            await update.effective_message.reply_text(
                f"⚠️ Hedge size ({hedge_amount:.4f} {asset}) is below the minimum execution threshold ({MIN_HEDGE_UNIT:.4f}). Skipping hedge."
            )
            return
        price = get_price(asset)
        if not price:
            await update.effective_message.reply_text(f"⚠️ Failed to fetch {asset} price.")
            return
        strategy = user_data.get("strategy", {}).get(asset, "delta_neutral")
        if asset in portfolio:
            portfolio[asset]["strategy"] = strategy
        user_data["portfolio"] = portfolio

        if strategy == "protective_put":
            greeks = calculate_greeks(
            option_type='put',
            S=price,
            K=price,
            T=30 / 365,
            r=0.01,
            sigma=0.6
        )
            option_delta = -0.3
            option_premium = price * 0.02
            contracts_needed = hedge_amount / abs(option_delta)
            total_cost = contracts_needed * option_premium
            hedge_record = {
                'hedged': hedge_amount,
                'price': price,
                'adjusted_price': price,
                'cost': total_cost,
                'method': 'protective_put',
                'option_delta': option_delta,
                'contracts': contracts_needed,
                'premium': option_premium,
                'timestamp': datetime.now().isoformat(),
                'greeks':greeks
            }
            user_data.setdefault('hedge_history', {}).setdefault(asset, []).append(hedge_record)
            all_data[user_id] = user_data
            save_data(all_data)
            await update.effective_message.reply_text(
                f"🛡 Protective Put Executed for {asset} ({percentage:.1f}%):\n"
                f"• Hedged Exposure: {hedge_amount:.4f} {asset}\n"
                f"• Option Delta: {option_delta:.2f}\n"
                f"• Contracts Needed: {contracts_needed:.2f}\n"
                f"• Option Premium: ${option_premium:,.2f}\n"
                f"• Total Cost: ${total_cost:,.2f}\n"
                f"• Greeks:\n"
                f"   ├─ Gamma: {greeks['gamma']:.4f}\n"
                f"   ├─ Theta: {greeks['theta']:.4f}\n"
                f"   └─ Vega:  {greeks['vega']:.4f}"
            )

        else:
            adjusted_price = calculate_adjusted_price(price)
            cost = hedge_amount * adjusted_price
            fee_pct = 0.001
            max_slippage_pct = 1.0
            min_hedge_size = 0.01
            max_cost = 50000
            slippage_pct = abs(adjusted_price - price) / price * 100
            last_hedge = user_data.get("last_hedge")
            print(f"[DEBUG] last_hedge: {last_hedge}")
            if last_hedge and last_hedge.get("asset") == asset:
                prev_price = last_hedge["entry_price"]
                prev_size = last_hedge["size"]
                pnl = (adjusted_price - prev_price) * prev_size
                print(f"[DEBUG] Calculated PnL: {pnl:.4f}, Prev Entry: {prev_price}, New Entry: {adjusted_price}")
                user_data.setdefault("pnl_series", []).append(pnl)
            user_data["last_hedge"] = {
            "asset": asset,
            "size": hedge_amount,
            "entry_price": adjusted_price
            }
            if hedge_amount < min_hedge_size:
                await update.effective_message.reply_text(
                    f"⚠️ Hedge amount {hedge_amount:.4f} {asset} is below the minimum threshold ({min_hedge_size}). Skipping execution."
                )
                return
            if slippage_pct > max_slippage_pct:
                await update.effective_message.reply_text(
                    f"⚠️ Slippage too high ({slippage_pct:.2f}%). Adjusted price ${adjusted_price:,.2f} exceeds threshold. Hedge not executed."
                )
                return
            if cost > max_cost:
                await update.effective_message.reply_text(
                    f"⚠️ Estimated hedge cost ${cost:,.2f} exceeds max allowed cost (${max_cost:,.2f}). Execution skipped."
                )
                return
            fee_cost = cost * fee_pct
            total_cost_with_fees = cost + fee_cost
            hedge_record = {
                'hedged': hedge_amount,
                'price': price,
                'adjusted_price': adjusted_price,
                'cost': cost,
                'fee': fee_cost,
                'total_cost': total_cost_with_fees,
                'method': 'perpetual',
                'timestamp': datetime.now().isoformat()
            }
            user_data.setdefault('hedge_history', {}).setdefault(asset, []).append(hedge_record)
            portfolio_value = 0.0
            for a, data in portfolio.items():
                size = data.get("position_size", 0)
                p = get_price(a)
                if p:
                    portfolio_value += size * p
            user_data.setdefault("value_history", []).append(portfolio_value)
            all_data[user_id] = user_data
            save_data(all_data)
            await update.effective_message.reply_text(
                f"✅ Manual Hedge Executed for {asset} ({percentage:.1f}%):\n"
                f"• Hedged: {hedge_amount:.4f} {asset}\n"
                f"• Entry Price: ${price:,.2f}\n"
                f"• Adjusted Price (incl. slippage): ${adjusted_price:,.2f}\n"
                f"• Slippage: {slippage_pct:.2f}%\n"
                f"• Execution Cost: ${cost:,.2f}\n"
                f"• Fees (0.1%): ${fee_cost:,.2f}\n"
                f"• ✅ Total Cost: ${total_cost_with_fees:,.2f}"
            )
            user_data["last_hedge"] = {
                "asset": asset,
                "size": hedge_amount,
                "entry_price": adjusted_price
            }
    except (IndexError, ValueError):
        await update.effective_message.reply_text("⚠️ Usage:\n/hedge_now <asset> [percentage]")
    except Exception as e:
        print(f"❌ Error in hedge_now: {e}")
        await update.effective_message.reply_text("❌ An unexpected error occurred.")

async def auto_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Set up a basic auto-hedging session using in-memory storage.
    Configures parameters and starts a background monitoring task
    that will call monitor_auto_hedge.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): 
            Expects args: <asset> <position_size> <risk_threshold>

    Usage:
        /auto_hedge BTC 2.0 0.25
    """
    try:
        asset = context.args[0].upper()
        position_size = float(context.args[1])
        risk_threshold = float(context.args[2])
        existing = context.user_data.get("auto_hedge")
        if existing and existing.get("active"):
            await update.effective_message.reply_text(
                f"⚠️ Auto-hedging already active for {existing['asset']}.\n"
                f"Use /stop_auto_hedge before starting a new session."
            )
            return
        context.user_data['auto_hedge'] = {
            'asset': asset,
            'position_size': position_size,
            'risk_threshold': risk_threshold,
            'active': True
        }
        await update.effective_message.reply_text(
            f"🤖 Auto-Hedging Activated for {asset}!\n"
            f"• Position: {position_size} {asset}\n"
            f"• Threshold: {risk_threshold * 100:.1f}%\n"
            f"Monitoring every 30 seconds..."
        )
        task = asyncio.create_task(monitor_auto_hedge(update, context))
        auto_hedge_tasks[str(update.effective_user.id)] = task

    except (IndexError, ValueError):
        await update.effective_message.reply_text(
            "⚠️ Usage:\n/auto_hedge <asset> <position_size> <risk_threshold>\n"
            "Example:\n/auto_hedge BTC 2.0 0.25"
        )

async def start_auto_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Continuously monitor user portfolio and trigger Telegram alerts 
    when risk threshold is exceeded. Offers hedge execution and strategy 
    change via inline buttons.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    user_id = str(update.effective_user.id)
    if user_id in monitor_tasks:
        await update.message.reply_text("⚠️ Auto-hedging is already active.")
        return
    async def monitor_loop():
        while True:
            all_data = load_data()
            user_data = all_data.get(user_id, {})
            monitoring = user_data.get("monitoring", {})
            portfolio = user_data.get("portfolio", {})
            asset = monitoring.get("asset")
            size = monitoring.get("position_size")
            threshold = monitoring.get("risk_threshold")
            if asset and size and threshold:
                price = get_price(asset)
                if not price:
                    await context.bot.send_message(chat_id=update.effective_chat.id, text=f"⚠️ Failed to fetch {asset} price.")
                    await asyncio.sleep(60)
                    continue
                delta_exposure = size
                threshold_exposure = threshold * size
                if delta_exposure > threshold_exposure:
                    hedge_amount = delta_exposure - threshold_exposure
                    est_cost = hedge_amount * price
                    keyboard = [
                        [InlineKeyboardButton("🛡 Hedge Now", callback_data=f"hedge_now {asset}")],
                        [InlineKeyboardButton("♻️ Change Strategy", callback_data=f"change_strategy {asset}")]
                    ]
                    reply_markup = InlineKeyboardMarkup(keyboard)
                    await context.bot.send_message(
                        chat_id=update.effective_chat.id,
                        text=(
                            f"🚨 *Risk Alert: {asset}*\n"
                            f"• Position Size: {size} {asset}\n"
                            f"• Delta Exposure: {delta_exposure:.4f}\n"
                            f"• Threshold: {threshold_exposure:.4f}\n"
                            f"• Price: ${price:,.2f}\n"
                            f"• Recommended Hedge: {hedge_amount:.4f} {asset}\n"
                            f"• Estimated Cost: ${est_cost:,.2f}"
                        ),
                        parse_mode="Markdown",
                        reply_markup=reply_markup
                    )
            await asyncio.sleep(30)
    task = asyncio.create_task(monitor_loop())
    monitor_tasks[user_id] = task
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    user_data["auto_hedge"] = True
    all_data[user_id] = user_data
    save_data(all_data)
    await update.message.reply_text("✅ Auto-hedging started. You will receive alerts when thresholds are exceeded.")

async def monitor_auto_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Continuously monitors delta exposure for the user every 30 seconds.
    Triggers auto-hedge if exposure exceeds the threshold. Stops when deactivated.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    chat_id = update.effective_chat.id
    data = context.user_data.get('auto_hedge')
    total_hedged = 0.0
    while data and data.get('active'):
        asset = data['asset']
        position_size = data['position_size']
        threshold = data['risk_threshold']
        price = get_price(asset)
        if not price:
            await context.bot.send_message(chat_id=chat_id, text=f"⚠️ Failed to fetch price for {asset}. Retrying in 30s.")
            await asyncio.sleep(30)
            continue
        delta_exposure = position_size
        threshold_exposure = threshold * position_size
        hedge_amount = delta_exposure - threshold_exposure
        MIN_HEDGE_SIZE = 0.05
        if hedge_amount < MIN_HEDGE_SIZE:
            await context.bot.send_message(
                chat_id=chat_id,
                text=(
                    f"⚠️ Hedge skipped – required size ({hedge_amount:.4f} BTC) is below "
                    f"minimum trade threshold of {MIN_HEDGE_SIZE} BTC.\n"
                    f"🔁 Checking again in 30s..."
                )
            )
            await asyncio.sleep(30)
            continue
        rounded_hedge = round(hedge_amount * 20) / 20
        adjusted_price = calculate_adjusted_price(price)
        hedge_cost = rounded_hedge * adjusted_price
        context.user_data['hedge'] = {
            'asset': asset,
            'hedged_amount': rounded_hedge,
            'hedge_price': price,
            'adjusted_price': adjusted_price,
            'hedge_cost': hedge_cost
        }
        await context.bot.send_message(
            chat_id=chat_id,
            text=(
                f"⚠️ Auto-Hedge Triggered for {asset}!\n"
                f"• Delta Exposure: {delta_exposure:.4f}\n"
                f"✅ Hedged: {rounded_hedge:.4f} {asset} at ${price:,.2f}\n"
                f"• Adjusted Price: ${adjusted_price:,.2f}\n"
                f"💸 Estimated Cost: ${hedge_cost:,.2f}\n"
                f"🔁 Monitoring will continue..."
            )
        )
        total_hedged += rounded_hedge
        await asyncio.sleep(30)
    await context.bot.send_message(chat_id, "🛑 Auto-Hedge monitoring stopped.")

async def stop_auto_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Stops the auto-hedging monitoring task for the user. Cancels any running task
    and resets stored auto-hedge data.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    user_id = str(update.effective_user.id)
    stopped = False
    if user_id in monitor_tasks:
        monitor_tasks[user_id].cancel()
        del monitor_tasks[user_id]
        stopped = True
    if user_id in auto_hedge_tasks:
        auto_hedge_tasks[user_id].cancel()
        del auto_hedge_tasks[user_id]
        stopped = True
    context.user_data.pop('auto_hedge', None)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    user_data["auto_hedge"] = False
    all_data[user_id] = user_data
    save_data(all_data)
    if stopped:
        await update.message.reply_text("🛑 Auto-hedging stopped.")
    else:
        await update.message.reply_text("ℹ️ No active auto-hedging session found.")

async def partial_hedge(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /partial_hedge command. Executes a hedge for a specific percentage 
    of the delta exposure if it exceeds the risk threshold.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        asset = context.args[0].upper()
        percent = float(context.args[1])
        if not (0 < percent <= 1):
            await update.effective_message.reply_text("⚠️ Percent must be between 0 and 1. Example: 0.25 for 25%")
            return
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring_data = user_data.get("monitoring")
        if not monitoring_data or monitoring_data.get("asset") != asset:
            await update.effective_message.reply_text(f"⚠️ No active monitoring found for {asset}. Use /monitor_risk first.")
            return
        position_size = monitoring_data['position_size']
        risk_threshold = monitoring_data['risk_threshold']
        delta_exposure = position_size
        threshold_exposure = risk_threshold * position_size
        hedge_needed = delta_exposure - threshold_exposure
        partial_amount = hedge_needed * percent
        if partial_amount <= 0:
            await update.effective_message.reply_text(f"✅ Delta exposure is within threshold. No hedge needed.")
            return
        price = get_price(asset)
        if not price:
            await update.effective_message.reply_text(f"❌ Failed to fetch price for {asset}.")
            return
        adjusted_price = calculate_adjusted_price(price)
        cost = partial_amount * adjusted_price
        hedge_record = {
            'hedged': partial_amount,
            'price': price,
            'adjusted_price': adjusted_price,
            'cost': cost,
            'timestamp': datetime.utcnow().isoformat()
        }
        user_data.setdefault('hedge_history', {}).setdefault(asset, []).append(hedge_record)
        all_data[user_id] = user_data
        save_data(all_data)
        await update.effective_message.reply_text(
            f"✅ Partial Hedge Executed for {asset}!\n"
            f"• Hedged: {partial_amount:.4f} {asset} ({percent*100:.1f}% of exposure)\n"
            f"• Entry Price: ${price:,.2f}\n"
            f"• Adjusted Price: ${adjusted_price:,.2f}\n"
            f"• Total Cost: ${cost:,.2f}"
        )
    except (IndexError, ValueError):
        await update.effective_message.reply_text(
            "⚠️ Usage:\n/partial_hedge <asset> <percent>\n"
            "Example: /partial_hedge BTC 0.5"
        )
    except Exception as e:
        print(f"❌ Error in partial_hedge: {e}")
        await update.effective_message.reply_text("❌ An error occurred during partial hedging.")

async def hedge_performance(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /hedge_performance command. Calculates and displays the net P&L,
    total cost, and hedge efficiency for the specified asset.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        hedge_history = user_data.get("hedge_history", {}).get(asset, [])
        if not hedge_history:
            await update.effective_message.reply_text(f"📉 No hedge history for {asset}.")
            return
        current_price = get_price(asset)
        if not current_price:
            await update.effective_message.reply_text(f"⚠️ Failed to fetch {asset} price.")
            return
        total_cost = 0
        total_value = 0
        total_hedged = 0
        for record in hedge_history:
            method = record.get("method", "perpetual")
            cost = record.get("cost", 0)
            hedged = record.get("hedged", 0)
            if method == "perpetual":
                current_value = hedged * current_price
            elif method == "protective_put":
                premium = record.get("premium", current_price * 0.02)
                current_value = record["contracts"] * (current_price * 0.015)
            else:
                current_value = 0
            total_cost += cost
            total_value += current_value
            total_hedged += hedged
        pnl = total_value - total_cost
        efficiency = (total_value / total_cost * 100) if total_cost > 0 else 0
        msg = (
            f"📈 *Hedge Performance for {asset}*\n"
            f"• Total Hedges: {len(hedge_history)}\n"
            f"• Total Hedged: {total_hedged:.4f} {asset}\n"
            f"• Total Cost: ${total_cost:,.2f}\n"
            f"• Current Value: ${total_value:,.2f}\n"
            f"• Net P&L: ${pnl:,.2f}\n"
            f"• Hedge Efficiency: {efficiency:.2f}%"
        )
        await update.effective_message.reply_text(msg, parse_mode="Markdown")
    except (IndexError, ValueError):
        await update.effective_message.reply_text("⚠️ Usage: /hedge_performance <asset>")
    except Exception as e:
        print(f"❌ Error in hedge_performance: {e}")
        await update.effective_message.reply_text("❌ An error occurred calculating hedge performance.")

async def portfolio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /portfolio command. Displays user's current monitored asset,
    last hedge details, portfolio-level Greeks, and Value at Risk.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    monitoring = user_data.get('monitoring')
    hedge_history = user_data.get('hedge_history', {})
    portfolio_data = user_data.get('portfolio', {})
    if not monitoring:
        await update.effective_message.reply_text("📭 You are not monitoring any assets currently.")
        return
    asset = monitoring.get("asset")
    size = monitoring.get("position_size")
    threshold = monitoring.get("risk_threshold")
    price = get_price(asset)
    latest_hedge = hedge_history.get(asset, [])[-1] if hedge_history.get(asset) else None
    greeks = aggregate_portfolio_greeks(
        portfolio=portfolio_data,
        get_price_func=get_price,
        greek_calculator=calculate_greeks
    )
    msg = "📊 *Portfolio Overview:*\n\n"
    msg += f"🪙 *{asset}*\n"
    msg += f"• Size: {size} {asset} | Threshold: {threshold * 100:.1f}%\n"
    msg += f"• Price: ${price:,.2f}\n" if price else "• Price: ❌ Failed to fetch\n"
    if latest_hedge:
        msg += (
            f"• Last Hedge: {latest_hedge['hedged']:.4f} {asset} "
            f"at ${latest_hedge['adjusted_price']:,.2f}\n"
        )
    else:
        msg += "• No hedge history yet.\n"
    msg += "\n📐 *Portfolio Greeks:*\n"
    msg += f"• Δ Delta:  {greeks['delta']:.4f}\n"
    msg += f"• Γ Gamma:  {greeks['gamma']:.4f}\n"
    msg += f"• Θ Theta:  {greeks['theta']:.4f}\n"
    msg += f"• ν Vega:   {greeks['vega']:.4f}\n"
    if price:
        position_value = size * price
        assumed_volatility = 0.02
        var_95 = calculate_var(position_value, assumed_volatility, 0.95)
        var_99 = calculate_var(position_value, assumed_volatility, 0.99)
        msg += f"\n📉 VaR (1-day horizon):\n"
        msg += f"• 95% Confidence: ${var_95:,.2f}\n"
        msg += f"• 99% Confidence: ${var_99:,.2f}\n"
    if price:
        np.random.seed(42)
        simulated_returns = np.random.normal(loc=0, scale=0.02, size=30)  # ~2% daily vol
        simulated_prices = price * np.cumprod(1 + simulated_returns)
        max_dd = calculate_max_drawdown(simulated_prices)
        msg += f"\n📉 Max Drawdown (30-day est.):\n• {max_dd:.2f}%"
    await update.effective_message.reply_text(msg, parse_mode="Markdown")

def aggregate_portfolio_greeks(portfolio, get_price_func, greek_calculator):
    """
    Aggregates Delta, Gamma, Theta, and Vega across all assets in the portfolio
    using the specified strategy (only protective_put is currently supported).

    Args:
        portfolio (dict): Portfolio dictionary containing asset data.
        get_price_func (callable): Function to fetch current asset price.
        greek_calculator (callable): Function to calculate option Greeks.

    Returns:
        dict: Aggregated portfolio Greeks.
    """
    total_delta = total_gamma = total_theta = total_vega = 0.0
    for asset, data in portfolio.items():
        position_size = data.get("position_size", 0)
        strategy = data.get("strategy", "delta_neutral")
        if strategy != "protective_put":
            continue
        price = get_price_func(asset)
        if not price:
            continue
        greeks = greek_calculator(
            option_type='put',
            S=price,
            K=price,
            T=30 / 365,
            r=0.01,
            sigma=0.6
        )
        contracts = position_size / abs(greeks["delta"]) if greeks["delta"] else 0
        total_delta += greeks["delta"] * contracts
        total_gamma += greeks["gamma"] * contracts
        total_theta += greeks["theta"] * contracts
        total_vega += greeks["vega"] * contracts
    return {
        "delta": total_delta,
        "gamma": total_gamma,
        "theta": total_theta,
        "vega": total_vega
    }

async def correlation_matrix(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /correlation_matrix command. Computes and displays the correlation 
    matrix for all assets in the user's portfolio based on 30-day returns.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    portfolio = all_data.get(user_id, {}).get("portfolio", {})
    if not portfolio or len(portfolio) < 2:
        await update.message.reply_text("📉 You need at least 2 assets in your portfolio to compute correlation.")
        return
    assets = list(portfolio.keys())
    corr_matrix = compute_correlation_matrix(assets)
    if corr_matrix is None:
        await update.message.reply_text("⚠️ Failed to compute correlation matrix.")
        return
    msg = "*📊 Correlation Matrix (30-day returns)*\n"
    msg += "```\n"
    msg += corr_matrix.round(2).to_string()
    msg += "\n```"
    await update.message.reply_text(msg, parse_mode="Markdown")

async def hedge_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /hedge_status command. Displays current position, delta exposure,
    threshold, strategy, and last hedge details for a specified asset.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring_data = user_data.get("monitoring", {})
        if not monitoring_data or monitoring_data.get("asset") != asset:
            await update.message.reply_text(f"⚠️ No monitoring data found for {asset}. Use /monitor_risk first.")
            return
        position_size = monitoring_data.get("position_size")
        risk_threshold = monitoring_data.get("risk_threshold")
        if position_size is None or risk_threshold is None:
            await update.message.reply_text("⚠️ Monitoring data incomplete. Use /monitor_risk to reset.")
            return
        portfolio = user_data.get("portfolio", {})
        strategy_map = user_data.get("strategy", {})
        hedge_history = user_data.get("hedge_history", {})
        strategy = strategy_map.get(asset, "Not set")
        price = get_price(asset)
        if not price:
            await update.effective_message.reply_text(f"⚠️ Failed to fetch price for {asset}.")
            return
        delta_exposure = position_size
        threshold_exposure = risk_threshold * position_size
        hedge_msg = "❌ No hedges executed yet."
        if hedge_history.get(asset):
            last = hedge_history[asset][-1]
            hedge_msg = (
                f"✅ Last Hedge:\n"
                f"• Hedged: {last['hedged']:.4f} {asset}\n"
                f"• Method: {strategy}\n"
                f"• Cost: ${last['cost']:,.2f}\n"
                f"• Time: {last['timestamp']}"
            )
        await update.effective_message.reply_text(
            f"📊 Hedge Status for {asset}:\n"
            f"• Strategy: {strategy}\n"
            f"• Position Size: {position_size:.4f} {asset}\n"
            f"• Delta Exposure: {delta_exposure:.4f}\n"
            f"• Threshold: {threshold_exposure:.4f}\n"
            f"• Live Price: ${price:,.2f}\n\n"
            f"{hedge_msg}"
        )
        keyboard = [
            [InlineKeyboardButton("🛡 Hedge Now", callback_data=f"hedge_now {asset}")],
            [InlineKeyboardButton("♻️ Change Strategy", callback_data=f"change_strategy {asset}")]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        await update.effective_message.reply_text("What would you like to do?", reply_markup=reply_markup)
    except (IndexError, ValueError):
        await update.effective_message.reply_text("⚠️ Usage:\n/hedge_status <asset>")
    except Exception as e:
        print(f"❌ Error in hedge_status: {e}")
        await update.effective_message.reply_text("❌ An unexpected error occurred.")

async def hedge_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /hedge_history command. Displays the last 5 hedge records
    for the specified asset, including time, price, and cost.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        if not context.args or len(context.args) < 1:
            raise ValueError("Asset argument missing")
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        history = user_data.get("hedge_history", {}).get(asset, [])
        if not history:
            await update.effective_message.reply_text(f"📉 No hedge history for {asset}.")
            return
        response = f"📜 Hedge History for {asset}:\n"
        for i, record in enumerate(history[-5:], 1):  # Last 5 records
            timestamp = record.get('timestamp')
            time_str = datetime.fromisoformat(timestamp).strftime("%d-%b-%Y %H:%M:%S") if timestamp else "N/A"
            response += (
                f"\n#{i}: Hedged {record['hedged']:.4f} {asset}\n"
                f"• Entry Price: ${record['price']:,.2f}\n"
                f"• Adjusted Price: ${record.get('adjusted_price', record['price']):,.2f}\n"
                f"• Hedge Cost: ${record['cost']:,.2f}\n"
                f"• Time: {time_str}\n"
            )
        await update.effective_message.reply_text(response)
    except Exception as e:
        print(f"⚠️ Error in /hedge_history: {e}")
        await update.effective_message.reply_text(
            "⚠️ Usage: /hedge_history <asset>\nExample: /hedge_history BTC"
        )

async def configure_threshold(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /configure_threshold command. Allows the user to update the risk
    threshold for a monitored asset.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    try:
        asset = context.args[0].upper()
        new_threshold = float(context.args[1])
        monitoring = user_data.get("monitoring")
        if monitoring and monitoring['asset'] == asset:
            monitoring['risk_threshold'] = new_threshold
            user_data['monitoring'] = monitoring
            all_data[user_id] = user_data
            save_data(all_data)
            await update.effective_message.reply_text(
                f"✅ Updated risk threshold for {asset} to {new_threshold * 100:.1f}%"
            )
        else:
            await update.effective_message.reply_text(
                f"⚠️ No active monitoring for {asset}. Start it first using /monitor_risk."
            )
    except (IndexError, ValueError):
        await update.effective_message.reply_text(
            "⚠️ Usage: /configure_threshold <asset> <threshold>\nExample: /configure_threshold BTC 0.25"
        )

async def risk_analytics(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /risk_analytics command. Calculates and displays delta exposure,
    risk threshold, and recommendations based on unhedged exposure.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        monitoring = user_data.get('monitoring')
        if not monitoring or monitoring.get("asset") != asset:
            await update.effective_message.reply_text(f"⚠️ You're not actively monitoring {asset}.")
            return
        position_size = monitoring['position_size']
        threshold = monitoring['risk_threshold']
        price = get_price(asset)
        if not price:
            await update.effective_message.reply_text("❌ Failed to fetch live price. Try again later.")
            return
        delta_exposure = position_size
        threshold_exposure = threshold * position_size
        unhedged_exposure = max(0, delta_exposure - threshold_exposure)
        msg = (
            f"📈 Risk Analytics for {asset}:\n\n"
            f"• Position Size: {position_size:.4f} {asset}\n"
            f"• Current Price: ${price:,.2f}\n"
            f"• Delta Exposure: {delta_exposure:.4f} BTC\n"
            f"• Threshold ({threshold * 100:.1f}%): {threshold_exposure:.4f} BTC\n"
            f"• Unhedged Exposure: {unhedged_exposure:.4f} BTC\n"
        )
        if unhedged_exposure > 0:
            msg += f"\n💡 Recommendation:\n⚠️ Exposure exceeds threshold. Consider hedging {unhedged_exposure:.4f} BTC."
        else:
            msg += "\n✅ Exposure is within safe limits."
        await update.effective_message.reply_text(msg)
    except (IndexError, ValueError):
        await update.effective_message.reply_text("⚠️ Usage: /risk_analytics <asset>")

async def risk_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /risk_summary command. Provides a consolidated overview of 
    portfolio value, Greeks, last hedge per asset, and Value at Risk.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    user_id = str(update.effective_user.id)
    all_data = load_data()
    user_data = all_data.get(user_id, {})
    monitoring = user_data.get("monitoring")
    portfolio = user_data.get("portfolio", {})
    hedge_history = user_data.get("hedge_history", {})
    if not monitoring or not portfolio:
        await update.effective_message.reply_text("📭 No portfolio or monitoring data found.")
        return
    msg = "📊 *Risk Summary*\n\n"
    total_value = 0
    total_delta = 0
    total_gamma = 0
    total_theta = 0
    total_vega = 0
    for asset, data in portfolio.items():
        position_size = data.get("position_size", 0)
        risk_threshold = data.get("risk_threshold", 0)
        strategy = data.get("strategy", "N/A")
        price = get_price(asset)
        if not price:
            continue
        value = position_size * price
        total_value += value
        delta = position_size
        greeks = calculate_greeks('put', S=price, K=price, T=30/365, r=0.01, sigma=0.6)
        gamma = greeks['gamma'] * position_size
        theta = greeks['theta'] * position_size
        vega = greeks['vega'] * position_size
        total_delta += delta
        total_gamma += gamma
        total_theta += theta
        total_vega += vega
        latest = hedge_history.get(asset, [])[-1] if hedge_history.get(asset) else None
        msg += (
            f"🪙 *{escape_markdown(asset, version=2)}*\n"
            f"• Size: {position_size} | Strategy: {escape_markdown(strategy, version=2)}\n"
            f"• Price: ${price:,.2f}\n"
            f"• Delta Exposure: {delta:.4f} | Threshold: {risk_threshold * position_size:.4f}\n"
        )
        if latest:
            msg += (
                f"• Last Hedge: {latest['hedged']:.4f} {asset} at ${latest['adjusted_price']:,.2f}\n"
            )
        msg += "\n"
    portfolio_var = round(0.05 * total_value, 2)
    msg += (
        "📐 *Portfolio Greeks:*\n"
        f"• Δ Delta:  {total_delta:.4f}\n"
        f"• Γ Gamma:  {total_gamma:.4f}\n"
        f"• Θ Theta:  {total_theta:.4f}\n"
        f"• ν Vega:   {total_vega:.4f}\n\n"
        f"📉 *Value at Risk (VaR)*: ${portfolio_var:,.2f}"
    )
    await update.effective_message.reply_text(msg, parse_mode="Markdown")

async def export_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /export_history command. Exports hedge history for the specified
    asset as a CSV file and sends it to the user.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        asset = context.args[0].upper()
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        history = user_data.get("hedge_history", {}).get(asset, [])
        if not history:
            await update.effective_message.reply_text(f"📉 No hedge history for {asset}.")
            return
        string_buffer = StringIO()
        fieldnames = [
            'timestamp', 'hedged', 'price', 'adjusted_price', 'cost',
            'method', 'option_delta', 'contracts', 'premium'
        ]
        writer = csv.DictWriter(string_buffer, fieldnames=fieldnames)
        writer.writeheader()
        for record in history:
            writer.writerow({
                'timestamp': record.get('timestamp', ''),
                'hedged': record.get('hedged', ''),
                'price': record.get('price', ''),
                'adjusted_price': record.get('adjusted_price', ''),
                'cost': record.get('cost', ''),
                'method': record.get('method', ''),
                'option_delta': record.get('option_delta', ''),
                'contracts': record.get('contracts', ''),
                'premium': record.get('premium', '')
            })
        byte_buffer = BytesIO()
        byte_buffer.write(string_buffer.getvalue().encode('utf-8'))
        byte_buffer.seek(0)
        filename = f"{asset}_hedge_history.csv"
        await update.message.reply_document(
            document=byte_buffer,
            filename=filename,
            caption=f"📄 Hedge History for *{asset}*",
            parse_mode="Markdown"
        )
    except (IndexError, ValueError):
        await update.effective_message.reply_text("⚠️ Usage:\n/export_history <asset>")
    except Exception as e:
        print(f"❌ Error in export_history: {e}")
        await update.effective_message.reply_text("❌ Failed to export hedge history.")

async def set_strategy(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle the /strategy command. Sets the hedging strategy for a specific asset
    in the user's portfolio (e.g., delta_neutral, protective_put, collar).

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    try:
        asset = context.args[0].upper()
        strategy = context.args[1].lower()
        if strategy not in ["delta_neutral", "protective_put", "collar"]:
            await update.effective_message.reply_text(
                "⚠️ Invalid strategy. Choose from:\n"
                "`delta_neutral`, `protective_put`, or `collar`", parse_mode="Markdown"
            )
            return
        user_id = str(update.effective_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        portfolio = user_data.get("portfolio", {})
        if asset not in portfolio:
            await update.effective_message.reply_text(f"⚠️ No portfolio entry found for {asset}. Use /monitor_risk first.")
            return
        portfolio[asset]["strategy"] = strategy
        user_data["portfolio"] = portfolio
        all_data[user_id] = user_data
        save_data(all_data)
        await update.effective_message.reply_text(f"✅ Strategy for {asset} set to: `{strategy}`", parse_mode="Markdown")
    except (IndexError, ValueError):
        await update.effective_message.reply_text("⚠️ Usage:\n/strategy <asset> <strategy>\nExample:\n/strategy BTC protective_put")
    except Exception as e:
        print(f"❌ Error in set_strategy: {e}")
        await update.effective_message.reply_text("❌ An unexpected error occurred.")
    query = update.callback_query
    await query.answer()

    if query.data == 'monitor_btc':
        await query.edit_message_text("✅ Monitoring BTC risk metrics...")

    elif query.data == 'stop':
        await query.edit_message_text("🛑 Monitoring stopped.")

    elif query.data == 'hedge_now':
        monitoring_data = context.user_data.get('monitoring')

        if not monitoring_data:
            await query.edit_message_text("⚠️ No active monitoring session.")
            return

        asset = monitoring_data['asset']
        position_size = monitoring_data['position_size']
        risk_threshold = monitoring_data['risk_threshold']

        delta_exposure = position_size
        threshold_exposure = risk_threshold * position_size
        hedge_needed = delta_exposure - threshold_exposure

        price = get_price(asset)
        if not price:
            await query.edit_message_text(f"❌ Failed to fetch price for {asset}.")
            return

        adjusted_price = calculate_adjusted_price(price)
        estimated_cost = hedge_needed * adjusted_price

        hedge_record = {
            'hedged': hedge_needed,
            'price': price,
            'adjusted_price': adjusted_price,
            'cost': estimated_cost,
            'timestamp': datetime.now().isoformat()
        }

        user_id = str(query.from_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        user_data.setdefault('hedge_history', {}).setdefault(asset, []).append(hedge_record)
        all_data[user_id] = user_data
        save_data(all_data)

        context.user_data['hedge'] = hedge_record

        await query.edit_message_text(
            f"✅ Hedge Executed!\n"
            f"• Hedged: {hedge_needed:.4f} {asset}\n"
            f"• Entry Price: ${price:,.2f}\n"
            f"• Adjusted Price (incl. slippage + fee): ${adjusted_price:,.2f}\n"
            f"• Estimated Hedge Cost: ${estimated_cost:,.2f}"
        )

async def handle_callback_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handles inline button callbacks from Telegram. Executes actions based on the
    callback data such as hedging, strategy selection, or stopping monitoring.

    Args:
        update (Update): Telegram update object.
        context (ContextTypes.DEFAULT_TYPE): Telegram context object.
    """
    query = update.callback_query
    await query.answer()
    try:
        data = query.data
        user_id = str(query.from_user.id)
        all_data = load_data()
        user_data = all_data.get(user_id, {})
        if data.startswith("hedge_now "):
            asset = data.split()[1].upper()
            context.args = [asset]
            await hedge_now(update, context)
        elif data == 'monitor_btc':
            await query.edit_message_text("✅ Monitoring BTC risk metrics... (This is just a placeholder action)")
        elif data == 'stop':
            await query.edit_message_text("🛑 Monitoring stopped.")
        elif data.startswith("change_strategy "):
            asset = data.split()[1].upper()
            keyboard = [
                [
                    InlineKeyboardButton("🛡 Delta Neutral", callback_data=f"set_strategy {asset} delta_neutral"),
                    InlineKeyboardButton("📉 Protective Put", callback_data=f"set_strategy {asset} protective_put")
                ],
                [
                    InlineKeyboardButton("📈 Covered Call", callback_data=f"set_strategy {asset} covered_call"),
                    InlineKeyboardButton("🔗 Collar", callback_data=f"set_strategy {asset} collar")
                ]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            await query.edit_message_text(
                f"🧠 Choose new strategy for {asset}:", reply_markup=reply_markup
            )
        elif data.startswith("set_strategy "):
            _, asset, strategy = data.split()
            strategy = strategy.lower()
            user_data.setdefault("strategy", {})[asset] = strategy
            all_data[user_id] = user_data
            save_data(all_data)
            await query.edit_message_text(f"✅ Strategy for {asset} set to: {strategy}")
    except Exception as e:
        print(f"❌ Error in callback handler: {e}")
        await query.edit_message_text("❌ An unexpected error occurred.")

def start_bot():
    """
    Initializes and starts the Telegram bot using ApplicationBuilder. Registers
    all command and callback handlers and begins polling for updates.
    """
    try:
        app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
        app.add_handler(CommandHandler("start", start))
        app.add_handler(CommandHandler("monitor_risk", monitor_risk))
        app.add_handler(CommandHandler("hedge_now", hedge_now))
        app.add_handler(CommandHandler("configure_threshold", configure_threshold))
        app.add_handler(CommandHandler("hedge_status", hedge_status))
        app.add_handler(CommandHandler("hedge_history", hedge_history))
        app.add_handler(CommandHandler("auto_hedge", auto_hedge))
        app.add_handler(CommandHandler("stop_auto_hedge", stop_auto_hedge))
        app.add_handler(CommandHandler("start_auto_hedge", start_auto_hedge))
        app.add_handler(CommandHandler("partial_hedge", partial_hedge))
        app.add_handler(CommandHandler("strategy", set_strategy))
        app.add_handler(CommandHandler("hedge_performance", hedge_performance))
        app.add_handler(CommandHandler("slippage_check", slippage_check))
        app.add_handler(CommandHandler("stress_test", stress_test))
        app.add_handler(CommandHandler("risk_analytics", risk_analytics))
        app.add_handler(CommandHandler("risk_summary", risk_summary))
        app.add_handler(CommandHandler("portfolio", portfolio))
        app.add_handler(CommandHandler("portfolio_chart", portfolio_chart))
        app.add_handler(CommandHandler("drawdown", drawdown))
        app.add_handler(CommandHandler("pnl_report", pnl_report))
        app.add_handler(CommandHandler("start_summary", start_summary))
        app.add_handler(CommandHandler("stop_summary", stop_summary))
        app.add_handler(CommandHandler("portfolio_analytics", portfolio_analytics))
        app.add_handler(CommandHandler("export_history", export_history))
        app.add_handler(CommandHandler("rebalance_check", rebalance_check))
        app.add_handler(CommandHandler("correlation_matrix", correlation_matrix))
        app.add_handler(CallbackQueryHandler(handle_callback_buttons))
        app.add_handler(CommandHandler("portfolio_risk", portfolio_risk))
        app.add_handler(CommandHandler("greeks", greeks_command))
        app.add_handler(CommandHandler("simulate_drawdown", simulate_drawdown))
        print("Telegram bot is running...")
        app.run_polling()
    except Exception as e:
        print(f"Failed to start bot: {e}")
