import math
from scipy.stats import norm

def calculate_greeks(option_type: str, S: float, K: float, T: float, r: float, sigma: float):
    """
    Calculate Delta, Gamma, Theta, Vega for a European option using Black-Scholes model.
    """
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    delta = norm.cdf(d1) if option_type == 'call' else -norm.cdf(-d1)
    gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
    theta = (-S * norm.pdf(d1) * sigma / (2 * math.sqrt(T)) -
             r * K * math.exp(-r * T) * norm.cdf(d2 if option_type == 'call' else -d2))
    vega = S * norm.pdf(d1) * math.sqrt(T)

    return {
        'delta': delta,
        'gamma': gamma,
        'theta': theta,
        'vega': vega / 100  # Standardized (optional)
    }
