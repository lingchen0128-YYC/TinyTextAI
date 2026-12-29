from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class TinyCharMLP:
    """Character-level MLP language model with a learned character embedding."""

    def __init__(
        self,
        vocab: list[str],
        context_size: int = 32,
        embedding_dim: int = 24,
        hidden1: int = 256,
        hidden2: int = 192,
        seed: int = 42,
    ) -> None:
        if not vocab:
            raise ValueError("A szókészlet nem lehet üres.")
        self.vocab = list(vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = self.vocab
        self.context_size = int(context_size)
        self.embedding_dim = int(embedding_dim)
        self.hidden1 = int(hidden1)
        self.hidden2 = int(hidden2)
        self.pad_id = self.stoi.get(" ", 0)
        self.rng = np.random.default_rng(seed)

        v = len(self.vocab)
        fan_in = self.context_size * self.embedding_dim
        self.params: dict[str, np.ndarray] = {
            "E": self.rng.normal(0.0, 0.08, (v, self.embedding_dim)).astype(np.float32),
            "W1": self.rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, self.hidden1)).astype(np.float32),
            "b1": np.zeros((self.hidden1,), dtype=np.float32),
            "W2": self.rng.normal(0.0, np.sqrt(2.0 / self.hidden1), (self.hidden1, self.hidden2)).astype(np.float32),
            "b2": np.zeros((self.hidden2,), dtype=np.float32),
            "W3": self.rng.normal(0.0, 0.04, (self.hidden2, v)).astype(np.float32),
            "b3": np.zeros((v,), dtype=np.float32),
        }
        self.adam_m = {k: np.zeros_like(vv) for k, vv in self.params.items()}
        self.adam_v = {k: np.zeros_like(vv) for k, vv in self.params.items()}
        self.optimizer_step = 0

    @property
    def parameter_count(self) -> int:
        return int(sum(value.size for value in self.params.values()))

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
        embedded = self.params["E"][x]
        flat = embedded.reshape(x.shape[0], -1)
        z1 = flat @ self.params["W1"] + self.params["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ self.params["W2"] + self.params["b2"]
        h2 = np.maximum(z2, 0.0)
        logits = h2 @ self.params["W3"] + self.params["b3"]
        return logits, (x, flat, z1, h1, z2, h2)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.maximum(exp_values.sum(axis=1, keepdims=True), 1e-12)

    def train_batch(self, x: np.ndarray, targets: np.ndarray, learning_rate: float) -> float:
        logits, cache = self._forward(x)
        probs = self._softmax(logits)
        batch = x.shape[0]
        row_ids = np.arange(batch)
        loss = float(-np.log(np.maximum(probs[row_ids, targets], 1e-12)).mean())

        dlogits = probs
        dlogits[row_ids, targets] -= 1.0
        dlogits /= batch

        _, flat, z1, h1, z2, h2 = cache
        grads: dict[str, np.ndarray] = {}
        grads["W3"] = h2.T @ dlogits
        grads["b3"] = dlogits.sum(axis=0)
        dh2 = dlogits @ self.params["W3"].T
        dz2 = dh2 * (z2 > 0.0)
        grads["W2"] = h1.T @ dz2
        grads["b2"] = dz2.sum(axis=0)
        dh1 = dz2 @ self.params["W2"].T
        dz1 = dh1 * (z1 > 0.0)
        grads["W1"] = flat.T @ dz1
        grads["b1"] = dz1.sum(axis=0)
        dembedded = (dz1 @ self.params["W1"].T).reshape(batch, self.context_size, self.embedding_dim)
        grad_e = np.zeros_like(self.params["E"])
        np.add.at(grad_e, x.reshape(-1), dembedded.reshape(-1, self.embedding_dim))
        grads["E"] = grad_e

        # Global gradient clipping makes CPU training more stable.
        norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        if norm > 1.0:
            scale = 1.0 / norm
            for key in grads:
                grads[key] *= scale

        self.optimizer_step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = self.optimizer_step
        for key, grad in grads.items():
            self.adam_m[key] = beta1 * self.adam_m[key] + (1.0 - beta1) * grad
            self.adam_v[key] = beta2 * self.adam_v[key] + (1.0 - beta2) * (grad * grad)
            m_hat = self.adam_m[key] / (1.0 - beta1 ** t)
            v_hat = self.adam_v[key] / (1.0 - beta2 ** t)
            self.params[key] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        return loss

    def evaluate_batch(self, x: np.ndarray, targets: np.ndarray) -> float:
        logits, _ = self._forward(x)
        probs = self._softmax(logits)
        return float(-np.log(np.maximum(probs[np.arange(x.shape[0]), targets], 1e-12)).mean())

    def next_probabilities(self, context_ids: list[int]) -> np.ndarray:
        ids = [self.pad_id] * self.context_size + context_ids
        x = np.asarray([ids[-self.context_size:]], dtype=np.int32)
        logits, _ = self._forward(x)
        return self._softmax(logits)[0]

    def generate(
        self,
        prompt: str,
        max_new_chars: int = 240,
        temperature: float = 0.85,
        top_k: int = 12,
        seed: int | None = None,
    ) -> str:
        if not prompt:
            prompt = " "
        unknown_count = sum(1 for ch in prompt if ch not in self.stoi)
        ids = [self.stoi.get(ch, self.pad_id) for ch in prompt]
        rng = np.random.default_rng(seed)
        output = prompt
        for _ in range(max(0, int(max_new_chars))):
            probs = self.next_probabilities(ids)
            temp = max(float(temperature), 0.05)
            logits = np.log(np.maximum(probs, 1e-12)) / temp
            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= probs.sum()
            if top_k > 0 and top_k < len(probs):
                keep = np.argpartition(probs, -top_k)[-top_k:]
                filtered = np.zeros_like(probs)
                filtered[keep] = probs[keep]
                probs = filtered / filtered.sum()
            next_id = int(rng.choice(len(self.vocab), p=probs))
            ch = self.itos[next_id]
            output += ch
            ids.append(next_id)
        if unknown_count:
            # Keep the generated text unchanged; the GUI displays a note about unknown prompt characters.
            pass
        return output

    def save(self, path: str | Path, history: list[dict[str, Any]] | None = None) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "vocab": self.vocab,
            "context_size": self.context_size,
            "embedding_dim": self.embedding_dim,
            "hidden1": self.hidden1,
            "hidden2": self.hidden2,
            "optimizer_step": self.optimizer_step,
            "history": history or [],
            "format_version": 1,
        }
        arrays: dict[str, Any] = {"metadata": np.asarray(json.dumps(metadata, ensure_ascii=False))}
        for key, value in self.params.items():
            arrays[f"p_{key}"] = value
            arrays[f"m_{key}"] = self.adam_m[key]
            arrays[f"v_{key}"] = self.adam_v[key]
        np.savez_compressed(target, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> tuple["TinyCharMLP", list[dict[str, Any]]]:
        with np.load(Path(path), allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            model = cls(
                vocab=metadata["vocab"],
                context_size=metadata["context_size"],
                embedding_dim=metadata["embedding_dim"],
                hidden1=metadata["hidden1"],
                hidden2=metadata["hidden2"],
            )
            for key in model.params:
                model.params[key] = archive[f"p_{key}"].astype(np.float32, copy=True)
                model.adam_m[key] = archive[f"m_{key}"].astype(np.float32, copy=True)
                model.adam_v[key] = archive[f"v_{key}"].astype(np.float32, copy=True)
            model.optimizer_step = int(metadata.get("optimizer_step", 0))
            history = metadata.get("history", [])
        return model, history
