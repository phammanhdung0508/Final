from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class RatingRegressor(nn.Module):
    def __init__(
        self,
        variant: str,
        num_users: int,
        num_items: int,
        target_mean: float,
        item_embedding_dim: int = 64,
        rating_embedding_dim: int = 16,
        hidden_dim: int = 64,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.2,
        head_hidden_dim: int = 128,
        head_dropout: float = 0.2,
        rating_min: float = 1.0,
        rating_max: float = 5.0,
        embedding_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if variant not in {"pooled", "lstm"}:
            raise ValueError("variant must be 'pooled' or 'lstm'")
        if min(num_users, num_items, item_embedding_dim, rating_embedding_dim, hidden_dim) < 1:
            raise ValueError("Embedding and vocabulary sizes must be positive")
        if hidden_dim != item_embedding_dim:
            raise ValueError("hidden_dim must equal item_embedding_dim for the interaction head")
        self.variant = variant
        self.num_items = num_items
        self.item_embedding = nn.Embedding(
            num_items + 1, item_embedding_dim, padding_idx=num_items
        )
        self.rating_embedding = nn.Embedding(6, rating_embedding_dim, padding_idx=5)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.empty_history = nn.Parameter(torch.zeros(hidden_dim))
        self.history_dropout = nn.Dropout(lstm_dropout)
        input_dim = item_embedding_dim + rating_embedding_dim
        if variant == "lstm":
            self.encoder = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=lstm_layers,
                batch_first=True,
                dropout=lstm_dropout if lstm_layers > 1 else 0.0,
            )
            self.history_projection = None
        else:
            self.encoder = None
            self.history_projection = nn.Linear(input_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, head_hidden_dim),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden_dim, 1),
        )
        if rating_max <= rating_min or not rating_min <= target_mean <= rating_max:
            raise ValueError("Rating bounds must contain the training mean")
        self.rating_min = rating_min
        self.rating_max = rating_max
        probability = min(
            max((target_mean - rating_min) / (rating_max - rating_min), 1e-4), 1 - 1e-4
        )
        self.global_logit = nn.Parameter(torch.tensor(math.log(probability / (1 - probability))))
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.item_embedding.weight[:-1], mean=0.0, std=embedding_init_std)
        nn.init.zeros_(self.item_embedding.weight[-1])
        nn.init.normal_(self.rating_embedding.weight[:-1], mean=0.0, std=embedding_init_std)
        nn.init.zeros_(self.rating_embedding.weight[-1])

    def encode_history(
        self,
        history_items: torch.Tensor,
        history_ratings: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        item_vectors = self.item_embedding(history_items)
        rating_vectors = self.rating_embedding(history_ratings)
        steps = torch.cat((item_vectors, rating_vectors), dim=-1)
        nonempty = lengths > 0
        if self.variant == "lstm":
            if self.encoder is None:
                raise AssertionError("LSTM encoder was not created")
            packed = pack_padded_sequence(
                steps,
                lengths.clamp(min=1).to(device="cpu"),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, _) = self.encoder(packed)
            encoded = hidden[-1]
        else:
            mask = torch.arange(steps.shape[1], device=steps.device)[None, :] < lengths[:, None]
            pooled = (steps * mask.unsqueeze(-1)).sum(dim=1)
            pooled = pooled / lengths.clamp(min=1).to(steps.dtype).unsqueeze(-1)
            if self.history_projection is None:
                raise AssertionError("Pooled projection was not created")
            encoded = self.history_projection(pooled)
        encoded = self.history_dropout(encoded)
        empty = self.history_dropout(self.empty_history).unsqueeze(0).expand(len(lengths), -1)
        return torch.where(nonempty.unsqueeze(-1), encoded, empty)

    def forward(
        self,
        users: torch.Tensor,
        target_items: torch.Tensor,
        history_items: torch.Tensor,
        history_ratings: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        history = self.encode_history(history_items, history_ratings, lengths)
        target = self.item_embedding(target_items)
        features = torch.cat((history, target, history * target), dim=-1)
        logits = (
            self.global_logit
            + self.user_bias(users).squeeze(-1)
            + self.item_bias(target_items).squeeze(-1)
            + self.head(features).squeeze(-1)
        )
        return self.rating_min + (self.rating_max - self.rating_min) * torch.sigmoid(logits)


def make_model(
    variant: str,
    num_users: int,
    num_items: int,
    target_mean: float,
    config: dict[str, object],
) -> RatingRegressor:
    return RatingRegressor(
        variant=variant,
        num_users=num_users,
        num_items=num_items,
        target_mean=target_mean,
        item_embedding_dim=int(config["item_embedding_dim"]),
        rating_embedding_dim=int(config["rating_embedding_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        lstm_layers=int(config["lstm_layers"]),
        lstm_dropout=float(config["lstm_dropout"]),
        head_hidden_dim=int(config["head_hidden_dim"]),
        head_dropout=float(config["head_dropout"]),
        rating_min=float(config["rating_min"]),
        rating_max=float(config["rating_max"]),
        embedding_init_std=float(config["embedding_init_std"]),
    )
