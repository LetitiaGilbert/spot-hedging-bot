from data_fetcher import get_price_bybit

def test_get_price_bybit():
    price = get_price_bybit("BTC")
    assert isinstance(price, float), "Price should be a float"
    assert price > 0, "Price should be positive"

if __name__ == "__main__":
    test_get_price_bybit()
    print("✅ All fetcher tests passed.")
