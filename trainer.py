from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import numpy as np

from data import sample_batch
from model import TinyCharMLP


def train_model(
    model: TinyCharMLP,
    train_docs: list[np.ndarray],
    valid_docs: list[np.ndarray],
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    learning_rate: float,
    checkpoint_path: str | Path,
    history: list[dict],
    stop_event: threading.Event,
    callback: Callable[[dict], None],
) -> list[dict]:
    rng = np.random.default_rng()
    total_steps = max(1, epochs * steps_per_epoch)
    completed_this_run = 0

    for epoch in range(1, epochs + 1):
        losses: list[float] = []
        for step in range(1, steps_per_epoch + 1):
            if stop_event.is_set():
                break
            x, y = sample_batch(train_docs, batch_size, model.context_size, model.pad_id, rng)
            loss = model.train_batch(x, y, learning_rate)
            losses.append(loss)
            completed_this_run += 1

            if completed_this_run % 10 == 0 or step == steps_per_epoch:
                callback({
                    "type": "progress",
                    "epoch": epoch,
                    "epochs": epochs,
                    "step": step,
                    "steps_per_epoch": steps_per_epoch,
                    "completed": completed_this_run,
                    "total": total_steps,
                    "loss": float(np.mean(losses[-10:])),
                    "global_step": model.optimizer_step,
                })

            if model.optimizer_step % 50 == 0:
                model.save(checkpoint_path, history)

        if stop_event.is_set():
            break

        val_losses: list[float] = []
        for _ in range(20):
            vx, vy = sample_batch(valid_docs or train_docs, batch_size, model.context_size, model.pad_id, rng)
            val_losses.append(model.evaluate_batch(vx, vy))
        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_loss = float(np.mean(val_losses))
        history.append({
            "step": model.optimizer_step,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })
        model.save(checkpoint_path, history)
        callback({
            "type": "epoch_done",
            "epoch": epoch,
            "epochs": epochs,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "global_step": model.optimizer_step,
            "history": history[-30:],
        })

    model.save(checkpoint_path, history)
    callback({"type": "finished", "stopped": stop_event.is_set(), "global_step": model.optimizer_step})
    return history
