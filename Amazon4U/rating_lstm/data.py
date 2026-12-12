from __future__ import annotations

import csv
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

FIELDS = ("user_id", "parent_asin", "rating", "timestamp")
TRAIN_VALID_SPLITS = ("train", "valid")
SPLITS = (*TRAIN_VALID_SPLITS, "test")
SPLIT_IDS = {name: index for index, name in enumerate(SPLITS)}


@dataclass(frozen=True, slots=True)
class Interaction:
    split: str
    source_row: int
    user_id: str
    item_id: str
    rating: float
    timestamp: int


def load_splits(
    data_dir: Path | str, category: str, *, include_test: bool = True
) -> dict[str, list[Interaction]]:
    root = Path(data_dir)
    splits: dict[str, list[Interaction]] = {}
    for split in SPLITS if include_test else TRAIN_VALID_SPLITS:
        path = root / f"{category}.{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split} split: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(
                    f"{path} must have exactly {FIELDS}, found {reader.fieldnames!r}"
                )
            parsed: list[Interaction] = []
            for row_index, row in enumerate(reader):
                line = row_index + 2
                user_id = row["user_id"].strip()
                item_id = row["parent_asin"].strip()
                if not user_id or not item_id:
                    raise ValueError(f"Blank user_id or parent_asin at {path}:{line}")
                try:
                    rating = float(row["rating"])
                    timestamp = int(row["timestamp"])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid rating or timestamp at {path}:{line}") from error
                if not math.isfinite(rating) or rating not in (1, 2, 3, 4, 5):
                    raise ValueError(f"Rating must be an integer from 1 to 5 at {path}:{line}")
                parsed.append(
                    Interaction(split, row_index, user_id, item_id, rating, timestamp)
                )
        splits[split] = parsed
    return splits


@dataclass(slots=True)
class SequenceSet:
    name: str
    user_ids: np.ndarray
    item_ids: np.ndarray
    targets: np.ndarray
    timestamps: np.ndarray
    target_event_ids: np.ndarray
    history_offsets: np.ndarray
    history_item_ids: np.ndarray
    history_rating_ids: np.ndarray
    history_event_ids: np.ndarray
    history_timestamps: np.ndarray
    history_split_ids: np.ndarray

    def __len__(self) -> int:
        return len(self.targets)

    @property
    def history_lengths(self) -> np.ndarray:
        return np.diff(self.history_offsets)

    def collate(self, indices: np.ndarray, item_padding_id: int) -> dict[str, np.ndarray]:
        batch_indices = np.asarray(indices, dtype=np.int64)
        lengths = self.history_offsets[batch_indices + 1] - self.history_offsets[batch_indices]
        width = max(1, int(lengths.max(initial=0)))
        positions = self.history_offsets[batch_indices, None] + np.arange(width)[None, :]
        mask = np.arange(width)[None, :] < lengths[:, None]
        items = np.full((len(batch_indices), width), item_padding_id, dtype=np.int64)
        ratings = np.full((len(batch_indices), width), 5, dtype=np.int64)
        if mask.any():
            items[mask] = self.history_item_ids[positions[mask]]
            ratings[mask] = self.history_rating_ids[positions[mask]]
        return {
            "users": self.user_ids[batch_indices],
            "items": self.item_ids[batch_indices],
            "targets": self.targets[batch_indices],
            "lengths": lengths,
            "history_items": items,
            "history_ratings": ratings,
        }

    def shuffled_histories(self, seed: int) -> SequenceSet:
        rng = np.random.default_rng(seed)
        offsets = [0]
        fields: dict[str, list[int]] = {
            "items": [],
            "ratings": [],
            "events": [],
            "timestamps": [],
            "splits": [],
        }
        source_fields = {
            "items": self.history_item_ids,
            "ratings": self.history_rating_ids,
            "events": self.history_event_ids,
            "timestamps": self.history_timestamps,
            "splits": self.history_split_ids,
        }
        for start, end in zip(self.history_offsets[:-1], self.history_offsets[1:]):
            order = rng.permutation(int(end - start)) + int(start)
            for name, values in source_fields.items():
                fields[name].extend(values[order].tolist())
            offsets.append(len(fields["items"]))
        return SequenceSet(
            name=self.name,
            user_ids=self.user_ids,
            item_ids=self.item_ids,
            targets=self.targets,
            timestamps=self.timestamps,
            target_event_ids=self.target_event_ids,
            history_offsets=np.asarray(offsets, dtype=np.int64),
            history_item_ids=np.asarray(fields["items"], dtype=np.int64),
            history_rating_ids=np.asarray(fields["ratings"], dtype=np.int64),
            history_event_ids=np.asarray(fields["events"], dtype=np.int64),
            history_timestamps=np.asarray(fields["timestamps"], dtype=np.int64),
            history_split_ids=np.asarray(fields["splits"], dtype=np.int8),
        )


def _duplicate_summary(rows: Iterable[Interaction]) -> dict[str, int]:
    counts = Counter((row.user_id, row.item_id) for row in rows)
    return {
        "repeated_pairs": sum(count > 1 for count in counts.values()),
        "extra_rows": sum(count - 1 for count in counts.values() if count > 1),
    }


def audit_splits(
    splits: Mapping[str, list[Interaction]], data_dir: Path | str, category: str
) -> dict[str, object]:
    root = Path(data_dir)
    split_report: dict[str, object] = {}
    pair_counts: dict[str, Counter[tuple[str, str]]] = {}
    train_times: dict[str, list[int]] = defaultdict(list)
    train_users: set[str] = set()
    train_items: set[str] = set()

    for split in SPLITS:
        rows = splits[split]
        pair_counts[split] = Counter((row.user_id, row.item_id) for row in rows)
        timestamp_ties = Counter((row.user_id, row.timestamp) for row in rows)
        timestamps = [row.timestamp for row in rows]
        units = {
            "seconds_like": sum(1_000_000_000 <= value < 100_000_000_000 for value in timestamps),
            "milliseconds_like": sum(100_000_000_000 <= value < 100_000_000_000_000 for value in timestamps),
            "other": sum(
                not (1_000_000_000 <= value < 100_000_000_000_000)
                for value in timestamps
            ),
        }
        split_report[split] = {
            "path": str((root / f"{category}.{split}.csv").resolve()),
            "format": "CSV",
            "columns": list(FIELDS),
            "bytes": (root / f"{category}.{split}.csv").stat().st_size,
            "rows": len(rows),
            "users": len({row.user_id for row in rows}),
            "items": len({row.item_id for row in rows}),
            "ratings": {str(rating): count for rating, count in sorted(Counter(row.rating for row in rows).items())},
            "timestamp_range": [min(timestamps), max(timestamps)] if timestamps else [],
            "timestamp_unit_counts": units,
            "timestamp_ties": {
                "groups": sum(count > 1 for count in timestamp_ties.values()),
                "extra_rows": sum(count - 1 for count in timestamp_ties.values() if count > 1),
            },
            "duplicate_user_item_pairs": _duplicate_summary(rows),
            "null_or_empty_fields": {field: 0 for field in FIELDS},
        }
        if split == "train":
            for row in rows:
                train_times[row.user_id].append(row.timestamp)
                train_users.add(row.user_id)
                train_items.add(row.item_id)

    train_times_sorted = {user: sorted(values) for user, values in train_times.items()}
    chronology: dict[str, object] = {}
    warm_start: dict[str, object] = {}
    for split in ("valid", "test"):
        violations = []
        no_train_user = 0
        warm_rows = 0
        warm_empty_history = 0
        for row in splits[split]:
            user_times = train_times_sorted.get(row.user_id)
            if user_times is None:
                no_train_user += 1
            elif row.timestamp <= user_times[-1]:
                violations.append(
                    {
                        "user_id": row.user_id,
                        "target_timestamp": row.timestamp,
                        "max_train_timestamp": user_times[-1],
                    }
                )
            if row.user_id in train_users and row.item_id in train_items:
                warm_rows += 1
                if user_times is not None and bisect_left(user_times, row.timestamp) == 0:
                    warm_empty_history += 1
        row_count = len(splits[split])
        excluded = row_count - warm_rows
        chronology[split] = {
            "rows_with_train_user": row_count - no_train_user,
            "users_without_train": no_train_user,
            "timestamp_not_after_max_train": len(violations),
            "violations": violations,
        }
        warm_start[split] = {
            "rows": row_count,
            "eligible_rows": warm_rows,
            "excluded_rows": excluded,
            "excluded_percent": 100 * excluded / row_count if row_count else 0.0,
            "eligible_rows_with_empty_strict_history": warm_empty_history,
        }

    cross_split_pairs: dict[str, dict[str, int]] = {}
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = set(pair_counts[left]) & set(pair_counts[right])
            cross_split_pairs[f"{left}/{right}"] = {
                "distinct_pairs": len(overlap),
                "left_rows": sum(pair_counts[left][pair] for pair in overlap),
                "right_rows": sum(pair_counts[right][pair] for pair in overlap),
            }

    empty_train_histories = 0
    for row in splits["train"]:
        if bisect_left(train_times_sorted[row.user_id], row.timestamp) == 0:
            empty_train_histories += 1

    timestamp_units = Counter(
        unit
        for details in split_report.values()
        for unit, count in details["timestamp_unit_counts"].items()
        for _ in range(count)
    )
    timestamp_unit = (
        "milliseconds"
        if timestamp_units["milliseconds_like"] and not timestamp_units["seconds_like"] and not timestamp_units["other"]
        else "seconds"
        if timestamp_units["seconds_like"] and not timestamp_units["milliseconds_like"] and not timestamp_units["other"]
        else "mixed_or_unrecognized"
    )
    return {
        "category": category,
        "input_paths": [split_report[split] for split in SPLITS],
        "timestamp_unit": timestamp_unit,
        "splits": split_report,
        "chronology_vs_train": chronology,
        "warm_start": warm_start,
        "cross_split_duplicate_user_item_pairs": cross_split_pairs,
        "training_targets_with_empty_strict_history": empty_train_histories,
        "empty_history_policy": "Use a learned empty-history vector; retain all training targets.",
    }


def render_audit_markdown(report: Mapping[str, object]) -> str:
    splits = report["splits"]
    lines = [
        f"# {report['category']} data audit",
        "",
        "The input is the published train, valid, and test split. The pipeline does not reshuffle or re-split rows.",
        "",
        f"Timestamp unit: **{report['timestamp_unit']}**.",
        "",
        "## Files and split counts",
        "",
        "| Split | File | Format | Rows | Users | Items | Rating counts |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for name in SPLITS:
        values = splits[name]
        distribution = ", ".join(f"{key}: {count:,}" for key, count in values["ratings"].items())
        lines.append(
            f"| {name} | `{values['path']}` | {values['format']} | {values['rows']:,} | {values['users']:,} | {values['items']:,} | {distribution} |"
        )
    lines.extend(["", "## Timestamp checks", ""])
    lines.append("All rows have non-empty values in the four required fields.")
    for name in SPLITS:
        values = splits[name]
        ties = values["timestamp_ties"]
        lo, hi = values["timestamp_range"]
        lines.append(
            f"- {name}: range `{lo}` to `{hi}`; same-user timestamp ties in {ties['groups']:,} groups ({ties['extra_rows']:,} extra rows)."
        )
    for name in ("valid", "test"):
        values = report["chronology_vs_train"][name]
        lines.append(
            f"- {name} timestamps not later than that user's maximum train timestamp: {values['timestamp_not_after_max_train']:,}; users without train rows: {values['users_without_train']:,}."
        )
        for violation in values["violations"]:
            lines.append(
                f"  - User `{violation['user_id']}`: target `{violation['target_timestamp']}`, maximum train timestamp `{violation['max_train_timestamp']}`."
            )
    lines.extend(["", "## Duplicate user-item pairs", ""])
    for name in SPLITS:
        duplicate = splits[name]["duplicate_user_item_pairs"]
        lines.append(
            f"- {name}: {duplicate['repeated_pairs']:,} repeated pairs and {duplicate['extra_rows']:,} extra rows."
        )
    for pair, values in report["cross_split_duplicate_user_item_pairs"].items():
        lines.append(f"- {pair}: {values['distinct_pairs']:,} shared pairs.")
    lines.extend(["", "## Warm-start evaluation scope", ""])
    for name in ("valid", "test"):
        values = report["warm_start"][name]
        lines.append(
            f"- {name}: keep {values['eligible_rows']:,} of {values['rows']:,}; exclude {values['excluded_rows']:,} ({values['excluded_percent']:.2f}%)."
        )
    lines.extend(
        [
            "",
            f"Training targets with no strictly earlier train rating: {report['training_targets_with_empty_strict_history']:,}.",
            report["empty_history_policy"],
            "",
        ]
    )
    return "\n".join(lines)


def _write_report_once(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to replace existing report: {path}")
        return
    path.write_text(content, encoding="utf-8")


def write_audit_report(report: Mapping[str, object], output_dir: Path | str) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    _write_report_once(
        directory / "audit.json",
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    _write_report_once(directory / "audit.md", render_audit_markdown(report))


def training_vocabularies(rows: list[Interaction]) -> tuple[list[str], list[str]]:
    return sorted({row.user_id for row in rows}), sorted({row.item_id for row in rows})


def build_sequence_sets(
    splits: Mapping[str, list[Interaction]],
    max_history: int,
    sanity_user_fraction: float | None = None,
    sanity_seed: int = 101,
) -> tuple[dict[str, SequenceSet], dict[str, object]]:
    if max_history < 1:
        raise ValueError("max_history must be at least 1")
    if set(splits) not in (set(TRAIN_VALID_SPLITS), set(SPLITS)):
        raise ValueError("Expected train and validation, with optional test")
    train_users_all = sorted({row.user_id for row in splits["train"]})
    if sanity_user_fraction is not None:
        if not 0 < sanity_user_fraction <= 1:
            raise ValueError("sanity_user_fraction must be in (0, 1]")
        count = max(1, math.ceil(len(train_users_all) * sanity_user_fraction))
        rng = np.random.default_rng(sanity_seed)
        chosen = rng.choice(len(train_users_all), size=count, replace=False)
        selected_users = {train_users_all[int(index)] for index in chosen}
    else:
        selected_users = set(train_users_all)

    train_rows = [row for row in splits["train"] if row.user_id in selected_users]
    users, items = training_vocabularies(train_rows)
    user_to_index = {value: index for index, value in enumerate(users)}
    item_to_index = {value: index for index, value in enumerate(items)}
    bases = {
        "train": 0,
        "valid": len(splits["train"]),
        "test": len(splits["train"]) + len(splits["valid"]),
    }
    history_by_user: dict[str, list[tuple[int, int, int, int, int, int]]] = defaultdict(list)
    for row in train_rows:
        history_by_user[row.user_id].append(
            (
                row.timestamp,
                row.source_row,
                bases["train"] + row.source_row,
                item_to_index[row.item_id],
                int(row.rating) - 1,
                SPLIT_IDS["train"],
            )
        )
    history_times: dict[str, list[int]] = {}
    for user_id, events in history_by_user.items():
        events.sort(key=lambda event: (event[0], event[1]))
        history_times[user_id] = [event[0] for event in events]

    datasets: dict[str, SequenceSet] = {}
    counts: dict[str, object] = {
        "selected_users": len(selected_users),
        "training_users": len(user_to_index),
        "training_items": len(item_to_index),
        "warm_start": {},
    }
    for split in SPLITS:
        if split not in splits:
            continue
        target_users: list[int] = []
        target_items: list[int] = []
        target_ratings: list[float] = []
        target_timestamps: list[int] = []
        target_event_ids: list[int] = []
        offsets = [0]
        flat_items: list[int] = []
        flat_ratings: list[int] = []
        flat_event_ids: list[int] = []
        flat_timestamps: list[int] = []
        flat_split_ids: list[int] = []
        considered = eligible = empty_histories = 0
        for row in splits[split]:
            if row.user_id not in selected_users:
                continue
            considered += 1
            if row.user_id not in user_to_index or row.item_id not in item_to_index:
                continue
            eligible += 1
            event_id = bases[split] + row.source_row
            user_events = history_by_user[row.user_id]
            end = bisect_left(history_times[row.user_id], row.timestamp)
            start = max(0, end - max_history)
            history = user_events[start:end]
            if any(event[0] >= row.timestamp for event in history):
                raise AssertionError(f"Non-earlier history timestamp in {split} row {row.source_row}")
            if any(event[2] == event_id for event in history):
                raise AssertionError(f"Target event leaked into {split} row {row.source_row}")
            if any(event[5] != SPLIT_IDS["train"] for event in history):
                raise AssertionError(f"Non-training event leaked into {split} history")
            if split != "train" and any(event[2] == event_id for event in history):
                raise AssertionError(f"Held-out target leaked into {split} history")
            if not history:
                empty_histories += 1
            target_users.append(user_to_index[row.user_id])
            target_items.append(item_to_index[row.item_id])
            target_ratings.append(row.rating)
            target_timestamps.append(row.timestamp)
            target_event_ids.append(event_id)
            for event in history:
                flat_items.append(event[3])
                flat_ratings.append(event[4])
                flat_event_ids.append(event[2])
                flat_timestamps.append(event[0])
                flat_split_ids.append(event[5])
            offsets.append(len(flat_items))
        datasets[split] = SequenceSet(
            name=split,
            user_ids=np.asarray(target_users, dtype=np.int64),
            item_ids=np.asarray(target_items, dtype=np.int64),
            targets=np.asarray(target_ratings, dtype=np.float32),
            timestamps=np.asarray(target_timestamps, dtype=np.int64),
            target_event_ids=np.asarray(target_event_ids, dtype=np.int64),
            history_offsets=np.asarray(offsets, dtype=np.int64),
            history_item_ids=np.asarray(flat_items, dtype=np.int64),
            history_rating_ids=np.asarray(flat_ratings, dtype=np.int64),
            history_event_ids=np.asarray(flat_event_ids, dtype=np.int64),
            history_timestamps=np.asarray(flat_timestamps, dtype=np.int64),
            history_split_ids=np.asarray(flat_split_ids, dtype=np.int8),
        )
        counts["warm_start"][split] = {
            "considered_rows": considered,
            "eligible_rows": eligible,
            "excluded_rows": considered - eligible,
            "empty_history_rows": empty_histories,
        }
    if any(len(dataset) == 0 for dataset in datasets.values()):
        raise ValueError("Training and all requested warm-start evaluation sets must be non-empty")
    return datasets, counts
