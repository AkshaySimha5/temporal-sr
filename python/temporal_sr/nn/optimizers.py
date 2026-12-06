import numpy as np


class Adam:
    def __init__(
        self,
        params_and_grads_fn,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params_and_grads_fn = params_and_grads_fn
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m: dict[int, np.ndarray] = {}
        self.v: dict[int, np.ndarray] = {}

    def step(self) -> None:
        self.t += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)

        for param, grad in self.params_and_grads_fn():
            pid = id(param)
            if pid not in self.m:
                self.m[pid] = np.zeros_like(param)
                self.v[pid] = np.zeros_like(param)

            g = grad + self.weight_decay * param if self.weight_decay > 0.0 else grad

            self.m[pid] = self.beta1 * self.m[pid] + (1.0 - self.beta1) * g
            self.v[pid] = self.beta2 * self.v[pid] + (1.0 - self.beta2) * (g * g)

            m_hat = self.m[pid] / bc1
            v_hat = self.v[pid] / bc2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)