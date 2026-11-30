"""
lstm_model.py
-------------
LSTM time-series forecaster written from scratch in NumPy, trained with
backpropagation through time (BPTT) and the Adam optimizer.

Design choices
  * The model learns next-day **log returns**, not raw prices. Prices are
    non-stationary (they trend), returns are much closer to stationary, so the
    model generalises better and cannot "cheat" by copying the last price.
  * Returns are standardised with a scaler fitted on the training part only
    (no leakage from the validation period).
  * Time-ordered 80/20 split; the weights with the lowest validation loss are
    kept (early-stopping style).
  * Every metric is compared with a naive baseline (tomorrow's price = today's),
    because daily stock prices are close to a random walk.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class NumpyLSTM:
    """Single-layer LSTM + linear output head, with forward and backward pass.

    Gate equations for each time step t (z = [x_t, h_{t-1}]):
        f = sigmoid(z Wf + bf)      forget gate
        i = sigmoid(z Wi + bi)      input gate
        g = tanh   (z Wg + bg)      candidate cell values
        o = sigmoid(z Wo + bo)      output gate
        c_t = f * c_{t-1} + i * g
        h_t = o * tanh(c_t)
    Prediction: y = h_T Wy + by
    The four gate matrices are stored side by side in one matrix W.
    """

    def __init__(self, input_size: int, hidden_size: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        H, D = hidden_size, input_size
        s = 1.0 / np.sqrt(H)
        self.H, self.D = H, D
        self.params = {
            "W":  rng.uniform(-s, s, (D + H, 4 * H)),
            "b":  np.zeros(4 * H),
            "Wy": rng.uniform(-s, s, (H, 1)),
            "by": np.zeros(1),
        }
        # Forget-gate bias of 1.0 so the cell remembers by default early in training
        self.params["b"][:H] = 1.0

    def forward(self, X):
        """X: (batch, T, D) -> predictions (batch,), plus a cache for backward()."""
        B, T, _ = X.shape
        H = self.H
        W, b = self.params["W"], self.params["b"]
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        cache = []
        for t in range(T):
            z = np.concatenate([X[:, t, :], h], axis=1)
            a = z @ W + b
            f = _sigmoid(a[:, :H])
            i = _sigmoid(a[:, H:2 * H])
            g = np.tanh(a[:, 2 * H:3 * H])
            o = _sigmoid(a[:, 3 * H:])
            c_prev = c
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            cache.append((z, f, i, g, o, c_prev, tc))
        y = (h @ self.params["Wy"] + self.params["by"]).ravel()
        return y, (cache, h)

    def backward(self, dy, cache_all):
        """dy: dLoss/dy, shape (batch,). Returns gradients for every parameter."""
        cache, h_last = cache_all
        D = self.D
        W, Wy = self.params["W"], self.params["Wy"]
        dy = dy.reshape(-1, 1)

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        grads["Wy"] = h_last.T @ dy
        grads["by"] = dy.sum(axis=0)

        dh = dy @ Wy.T
        dc = np.zeros_like(dh)
        for z, f, i, g, o, c_prev, tc in reversed(cache):
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            df = dc * c_prev
            di = dc * g
            dg = dc * i
            da = np.concatenate([
                df * f * (1 - f),
                di * i * (1 - i),
                dg * (1 - g ** 2),
                do * o * (1 - o),
            ], axis=1)
            grads["W"] += z.T @ da
            grads["b"] += da.sum(axis=0)
            dz = da @ W.T
            dh = dz[:, D:]          # gradient flowing to the previous hidden state
            dc = dc * f             # gradient flowing to the previous cell state
        return grads


class Adam:
    def __init__(self, params: dict, lr: float = 0.005, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, clip: float = 5.0):
        # Global gradient-norm clipping protects against exploding gradients
        norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        scale = clip / norm if norm > clip else 1.0
        self.t += 1
        for k in params:
            g = grads[k] * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class LSTMForecaster:
    """Forecast closing prices by predicting next-day log returns with an LSTM.

    Parameters
    ----------
    seq_len    : look-back window in trading days
    hidden     : number of LSTM units
    epochs     : training passes over the training windows
    lr         : Adam learning rate
    batch_size : mini-batch size
    """

    def __init__(self, seq_len: int = 60, hidden: int = 32, epochs: int = 30,
                 lr: float = 0.005, batch_size: int = 32, seed: int = 42):
        self.seq_len = seq_len
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.scaler = StandardScaler()
        self._fitted = False

    # ---------------------------------------------------------------- helpers --
    def _windows(self, series: np.ndarray, start: int, end: int):
        """Windows whose *target* index is in [start, end)."""
        X, y = [], []
        for t in range(max(start, self.seq_len), end):
            X.append(series[t - self.seq_len:t])
            y.append(series[t])
        return np.array(X)[..., None], np.array(y)

    # -------------------------------------------------------------------- fit --
    def fit(self, prices: np.ndarray):
        """Fit on a 1-D array of closing prices (oldest first)."""
        prices = np.asarray(prices, dtype=float).ravel()
        if len(prices) < self.seq_len + 50:
            raise ValueError("Not enough history for the chosen seq_len")
        log_ret = np.diff(np.log(prices))          # log_ret[k] = return from day k to k+1

        n = len(log_ret)
        self._split = int(n * 0.8)
        self.scaler.fit(log_ret[:self._split].reshape(-1, 1))   # train part only
        scaled = self.scaler.transform(log_ret.reshape(-1, 1)).ravel()

        Xtr, ytr = self._windows(scaled, 0, self._split)
        Xva, yva = self._windows(scaled, self._split, n)

        self.net = NumpyLSTM(1, self.hidden, seed=self.seed)
        opt = Adam(self.net.params, lr=self.lr)
        rng = np.random.default_rng(self.seed)

        self._train_losses, self._val_losses = [], []
        best_val, best_params = np.inf, None
        for _ in range(self.epochs):
            order = rng.permutation(len(Xtr))
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                pred, cache = self.net.forward(Xtr[idx])
                dy = 2 * (pred - ytr[idx]) / len(idx)   # derivative of the MSE loss
                grads = self.net.backward(dy, cache)
                opt.step(self.net.params, grads)

            tr_loss = float(np.mean((self.net.forward(Xtr)[0] - ytr) ** 2))
            va_loss = float(np.mean((self.net.forward(Xva)[0] - yva) ** 2))
            self._train_losses.append(round(tr_loss, 5))
            self._val_losses.append(round(va_loss, 5))
            if va_loss < best_val:
                best_val = va_loss
                best_params = {k: v.copy() for k, v in self.net.params.items()}

        self.net.params.update(best_params)       # keep the best-validation weights
        self.best_epoch = int(np.argmin(self._val_losses)) + 1
        self._scaled = scaled
        self._history = prices
        self._Xva, self._yva = Xva, yva
        self._fitted = True
        return self

    # ---------------------------------------------------------------- predict --
    def _to_return(self, scaled_pred) -> np.ndarray:
        return self.scaler.inverse_transform(np.asarray(scaled_pred).reshape(-1, 1)).ravel()

    def predict_sequence(self, n_steps: int = 30):
        """Recursive multi-step forecast.

        Returns forecast prices, 95 % upper bound, 95 % lower bound (each n_steps long).
        Each predicted return is fed back in as the next input, so errors compound;
        the band widens with sqrt(t) like a random walk.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        window = self._scaled[-self.seq_len:].copy()
        price = self._history[-1]
        forecast = []
        for _ in range(n_steps):
            s_pred, _ = self.net.forward(window[None, :, None])
            r = self._to_return(s_pred)[0]
            price = price * np.exp(r)
            forecast.append(price)
            window = np.append(window[1:], s_pred[0])
        forecast = np.array(forecast)

        sigma = np.std(np.diff(np.log(self._history)))          # daily volatility
        t = np.arange(1, n_steps + 1)
        ci_upper = forecast * np.exp(1.96 * sigma * np.sqrt(t))
        ci_lower = forecast * np.exp(-1.96 * sigma * np.sqrt(t))
        return forecast, ci_upper, ci_lower

    # ----------------------------------------------------------- eval metrics --
    def eval_metrics(self) -> dict:
        """One-step-ahead metrics on the held-out 20 %, versus a naive baseline.

        Naive baseline: tomorrow's close = today's close.
        R2 on price levels is high for *both* models because prices are
        autocorrelated, so compare MAE/RMSE with the baseline, not R2 alone.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        pred_ret = self._to_return(self.net.forward(self._Xva)[0])
        # target return index k moves price[k] to price[k+1]
        k = np.arange(len(self._scaled) - len(self._yva), len(self._scaled))
        prev_close = self._history[k]
        actual = self._history[k + 1]
        pred = prev_close * np.exp(pred_ret)
        naive = prev_close

        def _mae(a, p):
            return float(np.mean(np.abs(a - p)))

        def _rmse(a, p):
            return float(np.sqrt(np.mean((a - p) ** 2)))

        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = float(1 - np.sum((actual - pred) ** 2) / ss_tot)
        actual_up = actual > prev_close
        dir_acc = float(np.mean((pred > prev_close) == actual_up))

        return {
            "MAE": round(_mae(actual, pred), 4),
            "RMSE": round(_rmse(actual, pred), 4),
            "R2": round(r2, 4),
            "Directional_Accuracy": round(dir_acc, 4),
            "Naive_MAE": round(_mae(actual, naive), 4),
            "Naive_RMSE": round(_rmse(actual, naive), 4),
            "Up_Day_Rate": round(float(np.mean(actual_up)), 4),  # accuracy of "always predict up"
            "Best_Epoch": self.best_epoch,
            "Val_Samples": int(len(actual)),
        }
