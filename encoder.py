"""Record encoder and exact token-span tracker for decision schemas."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from transformers import PreTrainedTokenizerBase

KIND_TO_ID: dict[str, int] = {
    "noul": 0,
    "choice": 1,
    "score": 2,
}


@dataclass
class EncodedRecord:
    record_id: str
    input_ids: list[int]
    question_spans: list[tuple[int, int]]
    question_types: list[int]
    option_spans: list[list[tuple[int, int]]]
    option_labels: list[list[str]]
    targets: list[list[float]] | None = None


def encode_questions_record(
    state: str,
    questions: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    record_id: str = "",
    shuffle_questions: bool = False,
    shuffle_options: bool = False,
    max_length: int = 2048,
    rng: random.Random | None = None,
) -> EncodedRecord:
    """Serialize a state and its questions into ChatML token IDs with token spans."""
    rand = rng if rng is not None else random

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    question_items = [dict(q) for q in questions]
    if shuffle_questions and len(question_items) > 1:
        rand.shuffle(question_items)

    # Build schema suffix first so truncation only trims `state`, never questions or options.
    schema_ids: list[int] = encode("\n\nSCHEMA FIELDS:\n")
    rel_question_spans: list[tuple[int, int]] = []
    question_types: list[int] = []
    rel_option_spans: list[list[tuple[int, int]]] = []
    option_labels_all: list[list[str]] = []
    targets_all: list[list[float]] = []
    has_targets = all(q.get("target") is not None for q in question_items)

    for question_idx, item in enumerate(question_items, start=1):
        kind = item["kind"]
        if kind not in KIND_TO_ID:
            raise ValueError(f"Unknown kind {kind!r}; expected one of {list(KIND_TO_ID)}")
        question_types.append(KIND_TO_ID[kind])

        options = list(item["options"])
        target = list(item["target"]) if has_targets else None
        if target is not None and len(target) != len(options):
            raise ValueError(
                f"Record {record_id!r}: {len(options)} options != {len(target)} targets"
            )

        # Shuffle unordered option types alongside their targets, keeping score options ordered.
        if shuffle_options and kind in ("choice", "noul") and len(options) > 1:
            perm = list(range(len(options)))
            rand.shuffle(perm)
            options = [options[i] for i in perm]
            if target is not None:
                target = [target[i] for i in perm]

        if target is not None:
            total_prob = sum(target)
            if total_prob > 0:
                target = [p / total_prob for p in target]

        schema_ids.extend(encode(f"FIELD {question_idx} ({kind}): "))
        q_start = len(schema_ids)
        question_tokens = encode(str(item["question"]).strip()) or encode("Decide.")
        schema_ids.extend(question_tokens)
        rel_question_spans.append((q_start, len(schema_ids)))

        schema_ids.extend(encode("\nALLOWED OPTIONS:\n"))
        q_opt_spans: list[tuple[int, int]] = []
        for option_idx, opt_text in enumerate(options, start=1):
            schema_ids.extend(encode(f"OPTION {option_idx}: "))
            opt_start = len(schema_ids)
            option_tokens = encode(str(opt_text).strip()) or encode(f"option_{option_idx}")
            schema_ids.extend(option_tokens)
            q_opt_spans.append((opt_start, len(schema_ids)))
            schema_ids.extend(encode("\n"))

        rel_option_spans.append(q_opt_spans)
        option_labels_all.append(options)
        if target is not None:
            targets_all.append(target)

    # The final token attends to the full state and schema and provides global_summary.
    schema_ids.extend(encode("<|im_end|>\n<|im_start|>assistant\nJOINT SCHEMA DECISIONS:"))

    prefix_ids = encode(
        "<|im_start|>system\n"
        "Read the state and schema. Decide every field jointly."
        "<|im_end|>\n"
        "<|im_start|>user\n"
        "STATE:\n"
    )

    state_ids = encode(str(state))
    max_state_tokens = max_length - len(prefix_ids) - len(schema_ids)
    if max_state_tokens < 1:
        raise ValueError(
            f"Schema ({len(prefix_ids) + len(schema_ids)} tokens) exceeds max_length={max_length}"
        )
    state_ids = state_ids[:max_state_tokens]

    offset = len(prefix_ids) + len(state_ids)
    return EncodedRecord(
        record_id=record_id,
        input_ids=prefix_ids + state_ids + schema_ids,
        question_spans=[(s + offset, e + offset) for s, e in rel_question_spans],
        question_types=question_types,
        option_spans=[[(s + offset, e + offset) for s, e in spans] for spans in rel_option_spans],
        option_labels=option_labels_all,
        targets=targets_all if has_targets else None,
    )


def encode_jev_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    shuffle_options: bool = False,
    max_length: int = 2048,
    rng: random.Random | None = None,
) -> EncodedRecord:
    """Encode a single decision row into an EncodedRecord."""
    return encode_questions_record(
        state=row["state"],
        questions=[
            {
                "kind": row["kind"],
                "question": row["question"],
                "options": row["options"],
                "target": row.get("target"),
            }
        ],
        tokenizer=tokenizer,
        record_id=str(row.get("id", "")),
        shuffle_options=shuffle_options,
        max_length=max_length,
        rng=rng,
    )
