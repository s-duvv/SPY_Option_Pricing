
'''
FE 620 - Pricing and Hedging 
Author Julian Gutierrez 
Script to gather:
    1. Historical equity prices
    2. Dividend distributions 
    3. Risk-free rates
    4. Option chains 

'''

import yfinance as yf 
import pandas as pd 
import datetime 
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"


def get_prices(ticker: str, start:str, end:str, interval: str = "1d") -> pd.DataFrame:
    asset = yf.Ticker(ticker)

    # actions = True to reqest dividends and stock splits alongside prices 
    # auto_adjust = False -> unadjusted price columns and a separate adjusted close
    data = asset.history(start=start, end=end, interval=interval, auto_adjust=False, actions=True)
    
    if data.empty:
        raise ValueError(f"Getting historical prices for {ticker} from {start} to {end} returned empty")
    
    # moves existing index into a new column, new index 0 to len(data) - 1 
    return data.reset_index()


def get_dividends(prices: pd.DataFrame) -> pd.DataFrame:
    
    dividends = prices.loc[prices["Dividends"] > 0, ["Date", "Dividends"]].copy()

    # we don't really care for the price dataframe index but we keep it incase 
    # rename the old index to price index 
    return dividends.reset_index(names="price_index")
    


# ^IRX	13-week Treasury bill yield
def get_t_rates(start: str, end: str, ticker: str = "^IRX", interval: str = "1d"): 
    # columns are all annualized yield quotes in percentage units
    rates = get_prices(ticker=ticker, start=start, end=end, interval=interval)

    return rates


def get_option_expirations(ticker: str) -> tuple[str, ...]: # returns tuple of many strings 
    asset = yf.Ticker(ticker)

    expirations = asset.options
    print(expirations)
    # tulple has no empty
    if not expirations:
        raise ValueError(f"Returned empty: found no expiration dates for options on {ticker}")

    return expirations

def save_data(data: pd.DataFrame, directory: Path, filename: str) -> None: 
    directory.mkdir(parents=True, exist_ok=True)

    filepath = directory / filename

    data.to_csv(filepath, index=False)

    print(f"Data saved to {filepath}")

def main() -> None:
    pass 


if __name__ == "__main__": 
    start="2025-01-01"
    end="2026-01-01"
    ticker="SPY"

    prices = get_prices(ticker=ticker, start=start, end=end)

    print(prices.head())
    print("\n ------- \n")
    print(prices.columns.to_list())

    dividends = get_dividends(prices)
    print(dividends)

    rates = get_t_rates(start=start, end=end)
    print(rates.head())

    expirations = get_option_expirations("SPY")

    print("\nAvailable option expirations:")
    for expiration in expirations:
        print(expiration)

    # IMPORTANT!!!
    # file with same path already exists to_csv() will ovewrite! 
    save_data(data=prices, directory=RAW_DATA_DIR / "historical_prices", filename="SPY.csv")
    save_data(data=dividends, directory= RAW_DATA_DIR / "dividends", filename="SPY_dividends.csv")
    save_data(data=rates, directory=RAW_DATA_DIR / "treasury_rates", filename="t_rates.csv")
