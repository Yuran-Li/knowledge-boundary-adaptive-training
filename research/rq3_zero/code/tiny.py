from contextlib import contextmanager
from types import SimpleNamespace
import torch, math
import tools as trainer


class Tiny(torch.nn.Module):
    def __init__(self, drop=0.05):
        super().__init__()
        self.base = torch.nn.Embedding(157, 9).requires_grad_(False)
        self.head = torch.nn.Linear(9, 157, bias=False).requires_grad_(False)
        self.lora_A = torch.nn.Parameter(torch.randn(9, 3) * 0.35)
        self.lora_B = torch.nn.Parameter(torch.zeros(3, 9))
        self.drop = torch.nn.Dropout(drop)
        self.enabled = True
        self.fault = False

    def get_output_embeddings(self):
        return self.head

    def get_base_model(self):
        return self

    @contextmanager
    def disable_adapter(self):
        previous = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = previous

    def model(self, input_ids, use_cache):
        assert not use_cache
        u = self.base(input_ids).cumsum(1)
        if self.enabled:
            u = u + self.drop(u) @ self.lora_A @ self.lora_B
        else:
            assert not self.training and not torch.is_grad_enabled()
            if self.fault:
                torch.rand(10)
                raise RuntimeError("teacher interruption")
        return SimpleNamespace(last_hidden_state=u)


class Network(Tiny):
    def __init__(self, drop=0.05):
        trainer.seed()
        super().__init__(drop)
        self.calls = []
        with torch.no_grad():
            # The student prompt prefers y=0, Frontier prefers a=1.
            for i, (py, pa) in enumerate(((0.80, 0.15), (0.02, 0.95))):
                tail = torch.linspace(1, 2, 155, dtype=torch.double)
                self.head.weight[:, i] = torch.cat(
                    [
                        torch.tensor([py, pa], dtype=torch.double),
                        tail * (1 - py - pa) / tail.sum(),
                    ]
                ).log()
            q = math.exp(-0.1)
            self.head.weight[:, 2] = math.log((1 - q) / 156)
            self.head.weight[2, 2] = math.log(q)

    def model(self, input_ids, use_cache):
        assert not use_cache
        self.calls.append((self.enabled, self.training, input_ids.tolist()))
        # Causal state with controlled decisions and a learnable low-rank residual.
        idx = torch.where(
            (input_ids == 1) | (input_ids == 2),
            2,
            torch.where(input_ids[:, 0:1] == 4, 1, 0),
        )
        h = torch.nn.functional.one_hot(idx, 9).float()
        if self.enabled:
            h = h + self.drop(h) @ self.lora_A @ self.lora_B
        else:
            assert not self.training and not torch.is_grad_enabled()
        return SimpleNamespace(last_hidden_state=h)


def same(x, y):
    if torch.is_tensor(x):
        return torch.equal(x, y)
    if type(x) != type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def reject(fn):
    try:
        fn()
    except (ValueError, AssertionError, RuntimeError, KeyError, TypeError):
        return
    raise AssertionError("fault not caught")
