from __future__ import annotations

from pathlib import Path

import numpy as np


def read_text_files(data_dir: str | Path) -> tuple[list[str], list[Path]]:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    documents: list[str] = []
    paths: list[Path] = []
    for path in sorted(root.rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = path.read_text(encoding="cp1250")
            except UnicodeDecodeError:
                text = path.read_text(encoding="latin-1", errors="replace")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if text.strip():
            documents.append(text)
            paths.append(path)
    return documents, paths


def split_documents(documents: list[str], validation_ratio: float = 0.1) -> tuple[list[str], list[str]]:
    if not documents:
        return [], []
    if len(documents) == 1:
        text = documents[0]
        split_at = int(len(text) * (1.0 - validation_ratio))
        if split_at >= 2 and len(text) - split_at >= 2:
            return [text[:split_at]], [text[split_at:]]
        return [text], [text]

    rng = np.random.default_rng(2026)
    indices = rng.permutation(len(documents)).tolist()
    valid_count = max(1, int(round(len(documents) * validation_ratio)))
    valid_count = min(valid_count, len(documents) - 1)
    valid_indices = set(indices[:valid_count])
    train_docs = [doc for i, doc in enumerate(documents) if i not in valid_indices]
    valid_docs = [doc for i, doc in enumerate(documents) if i in valid_indices]
    return train_docs, valid_docs


def build_vocabulary(documents: list[str]) -> list[str]:
    chars = set("".join(documents))
    chars.discard(" ")
    return [" "] + sorted(chars)


def encode_documents(documents: list[str], stoi: dict[str, int]) -> list[np.ndarray]:
    encoded: list[np.ndarray] = []
    for text in documents:
        ids = [stoi[ch] for ch in text if ch in stoi]
        if ids:
            encoded.append(np.asarray(ids, dtype=np.int32))
    return encoded


def sample_batch(
    encoded_docs: list[np.ndarray],
    batch_size: int,
    context_size: int,
    pad_id: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if not encoded_docs:
        raise ValueError("Nincs tanítható szöveg a DATA mappában.")
    x = np.full((batch_size, context_size), pad_id, dtype=np.int32)
    y = np.empty((batch_size,), dtype=np.int32)
    for row in range(batch_size):
        doc = encoded_docs[int(rng.integers(0, len(encoded_docs)))]
        pos = int(rng.integers(0, len(doc)))
        y[row] = doc[pos]
        start = max(0, pos - context_size)
        past = doc[start:pos]
        if len(past):
            x[row, -len(past):] = past
    return x, y
