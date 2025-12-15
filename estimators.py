import pandas as pd
import numpy as np


def garman_klass_volatility(data, window=30, trading_periods=252):
    symbols = data["Close"].columns
    result = pd.DataFrame(index=data.index)
    for symbol in symbols:
        high = data["High"][symbol]
        low = data["Low"][symbol]
        open_ = data["Open"][symbol]
        close = data["Close"][symbol]

        log_hl = (high / low).apply(np.log)
        log_co = (close / open_).apply(np.log)

        rs = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
        result[symbol] = (rs.rolling(window=window).mean() * trading_periods) ** 0.5
        result = result.dropna()

    return result


def realized_volatility(prices, window=30, trading_periods=252, clean=True):
    returns = np.log(prices / prices.shift(1))
    result = returns.rolling(window=window).std() * np.sqrt(trading_periods)
    if clean:
        result = result.dropna()
    return result
