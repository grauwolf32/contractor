def choose(window, top):
    def score(symbol):
        prices = window[symbol]
        return -(prices[-1] / prices[0] - 1), symbol

    return sorted(window, key=score)[:top]
