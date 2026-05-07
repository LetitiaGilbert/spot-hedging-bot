import requests

def get_price(symbol: str):
    url = f"https://api.bybit.com/v5/market/tickers?category=spot&symbol={symbol}USDT"
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()

        data = response.json()
        result = data.get("result", {}).get("list", [])
        if result:
            return float(result[0]["lastPrice"])
        else:
            print(f"⚠️ Bybit response missing expected data: {data}")
            return None

    except Exception as e:
        print(f"❌ Error fetching Bybit price for {symbol}: {e}")
        return None
