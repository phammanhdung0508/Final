from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from rating_lstm.models import RatingRegressor, make_model

CHECKPOINT_FILENAME = "rating_lstm.pt"
FORMAT_VERSION = 1


def save_lstm_checkpoint(
    path: Path,
    model: RatingRegressor,
    *,
    user_ids: list[str],
    item_ids: list[str],
    model_config: dict[str, object],
    target_mean: float,
    max_history: int,
    selection: dict[str, object],
) -> None:
    if (
        model.variant != "lstm"
        or len(user_ids) != model.user_bias.num_embeddings
        or len(item_ids) != model.num_items
    ):
        raise ValueError("Checkpoint model and training vocabularies do not match")
    payload = {
        "format_version": FORMAT_VERSION,
        "variant": "lstm",
        "user_ids": user_ids,
        "item_ids": item_ids,
        "model_config": model_config,
        "target_mean": target_mean,
        "max_history": max_history,
        "timestamp_unit": "milliseconds",
        "selection": selection,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as file:
            torch.save(payload, file)
    except Exception:
        path.unlink()
        raise


@dataclass(frozen=True, slots=True)
class HistoryRating:
    parent_asin: str
    rating: int
    timestamp: int


def _vocabulary(values: object) -> dict[str, int]:
    if not isinstance(values, list) or not values or any(type(value) is not str or not value for value in values):
        raise ValueError("Invalid checkpoint vocabulary")
    index = {value: i for i, value in enumerate(values)}
    if len(index) != len(values):
        raise ValueError("Duplicate ID in checkpoint vocabulary")
    return index


class RatingPredictor:
    def __init__(self, checkpoint_path: str | Path, *, device: str = "cpu") -> None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != FORMAT_VERSION
            or payload.get("variant") != "lstm"
            or payload.get("timestamp_unit") != "milliseconds"
        ):
            raise ValueError("Unsupported rating LSTM checkpoint format")
        self._users = _vocabulary(payload["user_ids"])
        self._items = _vocabulary(payload["item_ids"])
        self._max_history = payload["max_history"]
        if type(self._max_history) is not int or self._max_history < 1:
            raise ValueError("Invalid checkpoint history limit")
        self.selection = payload["selection"]
        self._device = torch.device(device)
        self._model = make_model(
            "lstm", len(self._users), len(self._items), payload["target_mean"], payload["model_config"]
        )
        self._model.load_state_dict(payload["state_dict"], strict=True)
        self._model.to(self._device).eval()

    @torch.inference_mode()
    def predict(
        self,
        user_id: str,
        parent_asin: str,
        *,
        as_of_timestamp: int,
        history: Iterable[HistoryRating],
    ) -> float:
        """Score one known user/item; history must belong to this user, in input order for ties."""
        if user_id not in self._users:
            raise ValueError("Unknown user_id; this checkpoint only supports warm-start users")
        if parent_asin not in self._items:
            raise ValueError("Unknown parent_asin; this checkpoint only supports warm-start items")
        if type(as_of_timestamp) is not int:
            raise ValueError("Prediction timestamp must be an integer in milliseconds")
        earlier: list[HistoryRating] = []
        for event in history:
            if type(event.timestamp) is not int:
                raise ValueError("History timestamps must be integers in milliseconds")
            if event.timestamp < as_of_timestamp:
                earlier.append(event)
        earlier.sort(key=lambda event: event.timestamp)
        recent = earlier[-self._max_history:]
        items, ratings = [], []
        for event in recent:
            if event.parent_asin not in self._items:
                raise ValueError("History contains a parent_asin outside the training vocabulary")
            if type(event.rating) is not int or not 1 <= event.rating <= 5:
                raise ValueError("History ratings must be integers from 1 to 5")
            items.append(self._items[event.parent_asin])
            ratings.append(event.rating - 1)
        inputs = (
            [self._users[user_id]],
            [self._items[parent_asin]],
            [items or [len(self._items)]],
            [ratings or [5]],
            [len(recent)],
        )
        score = self._model(*(torch.tensor(x, dtype=torch.long, device=self._device) for x in inputs)).item()
        if not math.isfinite(score) or not 1 <= score <= 5:
            raise RuntimeError("Checkpoint did not return a valid rating")
        return score
