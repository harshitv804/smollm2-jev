"""Download BEV Decision, Open-Jev, and Jev Distill Corpus v3 and save them
as one HuggingFace dataset on disk with separate Arrow splits.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Iterator

from datasets import Dataset, DatasetDict, load_dataset
import pyarrow as pa

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "data" / "decision_corpus"
BATCH_SIZE = 2048

SPLIT_ORDER = ("train", "validation", "calibration", "test", "ood", "test_set_30k")

BEV_DATASET = "avbiswas/bev-decision"
BEV_CONFIG = "all"  # Includes all five BEV Decision subsets.

OPEN_JEV_DATASET = "ZefanCai/Open-Jev"
# browser-drone-expansion already contains release-v2-redistributable, so it is omitted.
OPEN_JEV_CONFIGS = (
    "browser-drone-expansion-v1-redistributable",
    "citation-control-v1",
    "entity-alignment-control-v1",
    "amount-extraction-control-v1",
    "email-selection-control-v1",
    "phone-extraction-control-v1",
    "context-retention-control-v1",
    "sponsor-segment-control-v1",
    "silent-failure-control-v1",
    "ir-control-v1",
    "mailroom-control-v1",
)

JEV_DATASET = "SargeDev/jev-distill-corpus-v3"
JEV_CONFIG = "default"

ARROW_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("state", pa.string(), nullable=False),
        pa.field("question", pa.string(), nullable=False),
        pa.field("options", pa.list_(pa.string()), nullable=False),
        pa.field("target", pa.list_(pa.float64()), nullable=False),
    ]
)


def _one_hot(size: int, index: int, *, row_id: str) -> list[float]:
    if not 0 <= index < size:
        raise ValueError(f"{row_id}: label index {index} out of range for {size} options")
    target = [0.0] * size
    target[index] = 1.0
    return target


def _validated_target(values: list[float], num_options: int, *, row_id: str) -> list[float]:
    if len(values) != num_options:
        raise ValueError(
            f"{row_id}: got {len(values)} targets for {num_options} options"
        )
    target = [float(value) for value in values]
    if not target or any(not math.isfinite(value) or value < 0.0 for value in target):
        raise ValueError(f"{row_id}: target must contain finite non-negative values")
    if abs(sum(target) - 1.0) > 1e-3:
        raise ValueError(f"{row_id}: target sums to {sum(target)}, expected 1.0")
    return target


def _decode_state(value: str) -> str:
    state = json.loads(value)
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def _iter_bev() -> Iterator[tuple[str, dict[str, Any]]]:
    dataset = load_dataset(BEV_DATASET, BEV_CONFIG)

    for split, split_dataset in dataset.items():
        for row_index, row in enumerate(split_dataset):
            state = str(row["state"])
            questions = json.loads(row["questions_json"])

            for question_key, question_data in questions.items():
                row_id = f"bev-decision:{BEV_CONFIG}:{split}:{row_index}:{question_key}"
                kind = question_data["type"]
                question = str(question_data["instructions"])
                label = question_data["label"]

                if kind == "choice":
                    criteria = question_data["criteria"]
                    option_keys = list(criteria.keys())
                    if label not in criteria:
                        raise ValueError(f"{row_id}: label {label!r} missing from criteria")
                    options = [
                        f"{key}: {criteria[key]}" if str(criteria[key]) else str(key)
                        for key in option_keys
                    ]
                    target = _one_hot(len(options), option_keys.index(label), row_id=row_id)
                elif kind == "noul":
                    if not isinstance(label, bool):
                        raise ValueError(f"{row_id}: noul label must be bool, got {label!r}")
                    options = ["false", "true"]
                    target = [0.0, 1.0] if label else [1.0, 0.0]
                elif kind == "score":
                    criteria = question_data["criteria"]
                    if not isinstance(criteria, list) or not criteria:
                        raise ValueError(f"{row_id}: score criteria must be a non-empty list")
                    if isinstance(label, bool) or not isinstance(label, int):
                        raise ValueError(f"{row_id}: score label must be an integer")
                    options = [str(level) for level in criteria]
                    target = _one_hot(len(options), label, row_id=row_id)
                else:
                    raise ValueError(f"{row_id}: unsupported question type {kind!r}")

                yield split, {
                    "id": row_id,
                    "source": BEV_DATASET,
                    "kind": kind,
                    "state": state,
                    "question": question,
                    "options": options,
                    "target": target,
                }


def _iter_standard_config(
    dataset_name: str,
    config: str,
    id_prefix: str,
    extract_state: Callable[[dict[str, Any]], str],
) -> Iterator[tuple[str, dict[str, Any]]]:
    dataset = load_dataset(dataset_name, config)

    for split, split_dataset in dataset.items():
        for row in split_dataset:
            row_id = f"{id_prefix}:{row['id']}"
            options = [str(option) for option in row["options"]]
            target = _validated_target(row["target"], len(options), row_id=row_id)

            yield split, {
                "id": row_id,
                "source": dataset_name,
                "kind": str(row["kind"]),
                "state": extract_state(row),
                "question": str(row["question"]),
                "options": options,
                "target": target,
            }


def _iter_rows() -> Iterator[tuple[str, dict[str, Any]]]:
    yield from _iter_bev()
    for config in OPEN_JEV_CONFIGS:
        yield from _iter_standard_config(
            OPEN_JEV_DATASET,
            config,
            f"open-jev:{config}",
            lambda row: _decode_state(row["state_json"]),
        )
    yield from _iter_standard_config(
        JEV_DATASET,
        JEV_CONFIG,
        "jev-v3",
        lambda row: str(row["state"]),
    )


def _write_split_streams(temp_dir: Path) -> tuple[dict[str, Path], Counter[tuple[str, str]]]:
    write_options = pa.ipc.IpcWriteOptions(compression="zstd")
    split_paths: dict[str, Path] = {}
    streams: dict[str, tuple[pa.OSFile, pa.ipc.RecordBatchStreamWriter]] = {}
    buffers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts: Counter[tuple[str, str]] = Counter()

    def flush(split: str) -> None:
        buffer = buffers[split]
        if not buffer:
            return
        writer = streams[split][1]
        writer.write_batch(pa.RecordBatch.from_pylist(buffer, schema=ARROW_SCHEMA))
        buffer.clear()

    try:
        for split, row in _iter_rows():
            if split not in streams:
                path = temp_dir / f"{split}.arrow"
                sink = pa.OSFile(str(path), "wb")
                writer = pa.ipc.new_stream(sink, ARROW_SCHEMA, options=write_options)
                streams[split] = (sink, writer)
                split_paths[split] = path

            buffers[split].append(row)
            counts[(row["source"], split)] += 1
            if len(buffers[split]) >= BATCH_SIZE:
                flush(split)

        for split in streams:
            flush(split)
    finally:
        for sink, writer in streams.values():
            writer.close()
            sink.close()

    return split_paths, counts


def build_dataset(output_dir: Path = OUTPUT_DIR) -> Counter[tuple[str, str]]:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.tmp"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    with tempfile.TemporaryDirectory(prefix="decision-splits-") as temp:
        split_paths, counts = _write_split_streams(Path(temp))
        split_names = [split for split in SPLIT_ORDER if split in split_paths]
        split_names += [split for split in split_paths if split not in SPLIT_ORDER]
        dataset_dict = DatasetDict(
            {split: Dataset.from_file(str(split_paths[split])) for split in split_names}
        )
        dataset_dict.save_to_disk(str(staging_dir))

    if output_dir.exists():
        if output_dir.is_dir():
            shutil.rmtree(output_dir)
        else:
            output_dir.unlink()
    staging_dir.rename(output_dir)
    return counts


def main() -> None:
    counts = build_dataset()
    total_rows = sum(counts.values())

    print(f"Saved {total_rows:,} rows to {OUTPUT_DIR}")
    for source in (BEV_DATASET, OPEN_JEV_DATASET, JEV_DATASET):
        source_total = sum(count for (name, _), count in counts.items() if name == source)
        print(f"  {source}: {source_total:,} rows")
        for (name, split), count in counts.items():
            if name == source:
                print(f"    {split}: {count:,}")


if __name__ == "__main__":
    main()
