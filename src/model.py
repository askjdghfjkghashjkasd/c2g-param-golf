"""A tiny char-level neural LM in pure numpy, with manual backprop.

Architecture (Bengio-style MLP LM):
    context chars -> embeddings -> concat -> tanh hidden -> logits over vocab

Two knobs matter for "parameter golf":
  * `tie=True` shares the embedding matrix with the output matrix (requires hidden == d).
  * `dropout` / `wd` trade parameters and overfitting.
"""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class CharMLM:
    def __init__(self, vocab, ctx, d, hidden, seed=1337, dropout=0.0, wd=0.0, tie=False):
        self.V, self.C, self.d = vocab, ctx, d
        self.H = d if tie else hidden
        self.tie = tie
        self.dropout = dropout
        self.wd = wd
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.params = {
            "E": r.normal(0.0, 0.1, (vocab, d)),
            "W1": r.normal(0.0, 0.1, (ctx * d, self.H)),
            "b1": np.zeros(self.H),
            "b2": np.zeros(vocab),
        }
        if not tie:
            self.params["W2"] = r.normal(0.0, 0.1, (self.H, vocab))
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0
        self.n_params = int(sum(v.size for v in self.params.values()))
        self.n_params_with_tied_output = self.n_params  # output matrix is not stored twice

    def _w2(self):
        return self.params["E"].T if self.tie else self.params["W2"]

    def forward(self, X, train=False):
        E = self.params["E"]
        emb = E[X]                      # (B, C, d)
        ef = emb.reshape(len(X), -1)    # (B, C*d)
        z1 = ef @ self.params["W1"] + self.params["b1"]
        h = np.tanh(z1)
        mask = None
        if train and self.dropout > 0.0:
            mask = (self.rng.random(h.shape) > self.dropout) / (1.0 - self.dropout)
            h = h * mask
        logits = h @ self._w2() + self.params["b2"]
        return softmax(logits), {"X": X, "ef": ef, "h": h, "mask": mask}

    def loss_and_grads(self, X, Y, train=True):
        probs, cache = self.forward(X, train=train)
        B = len(Y)
        rows = np.arange(B)
        loss = float(-np.log(probs[rows, Y] + 1e-12).mean())

        dlogits = probs.copy()
        dlogits[rows, Y] -= 1.0
        dlogits /= B

        grads = {}
        dE = np.zeros_like(self.params["E"])
        if self.tie:
            dE += dlogits.T @ cache["h"]
            dh = dlogits @ self.params["E"]          # d/dh of h @ E^T
        else:
            grads["W2"] = cache["h"].T @ dlogits
            dh = dlogits @ self.params["W2"].T
        grads["b2"] = dlogits.sum(axis=0)

        if cache["mask"] is not None:
            dh = dh * cache["mask"]
        dz1 = dh * (1.0 - cache["h"] ** 2)
        grads["W1"] = cache["ef"].T @ dz1
        grads["b1"] = dz1.sum(axis=0)

        d_ef = dz1 @ self.params["W1"].T
        dE_local = np.zeros_like(self.params["E"])
        np.add.at(dE_local, cache["X"].reshape(-1), d_ef.reshape(-1, self.d))
        grads["E"] = dE + dE_local
        return loss, grads

    def adam_step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            if self.wd > 0.0:
                g = g + self.wd * self.params[k]
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g * g)
            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def save(self, path, meta=None):
        payload = {f"p_{k}": v for k, v in self.params.items()}
        payload["meta_json"] = np.array([
            f'{{"V":{self.V},"C":{self.C},"d":{self.d},"H":{self.H},'
            f'"tie":{str(self.tie).lower()},"extra":{meta if meta else "{}"}}}'
        ])
        np.savez(path, **payload)
