"""Dataset, batch collation, and DataLoader builder."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import random
from typing import Any, Iterator

from datasets import load_dataset, load_from_disk
import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import PreTrainedTokenizerBase

from config import DataConfig
from encoder import EncodedRecord, encode_jev_row


def collate_records(records: list[EncodedRecord], pad_token_id: int) -> dict[str, Any]:
    """Right-pad token sequences so span start and end indices stay valid."""
    batch_size = len(records)
    max_seq_len = max(len(rec.input_ids) for rec in records)

    input_ids = torch.full((batch_size, max_seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)

    for batch_idx, record in enumerate(records):
        seq_len = len(record.input_ids)
        input_ids[batch_idx, :seq_len] = torch.tensor(record.input_ids, dtype=torch.long)
        attention_mask[batch_idx, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "records": records,
    }


class JevDecisionDataset(IterableDataset):
    """Stream and encode rows from a HuggingFace Hub dataset or a local dataset on disk."""

    def __init__(
        self,
        dataset_name: str,
        split: str,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 1024,
        shuffle_options: bool = False,
        seed: int = 42,
        max_examples: int | None = None,
        infinite: bool = False,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.split = split
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.shuffle_options = shuffle_options
        self.seed = seed
        self.max_examples = max_examples
        self.infinite = infinite

    def _load_rows(self) -> Iterator[dict[str, Any]]:
        local_path = Path(self.dataset_name)
        if local_path.exists():
            dataset = load_from_disk(str(local_path))
            if not hasattr(dataset, "keys") or self.split not in dataset:
                available = list(dataset.keys()) if hasattr(dataset, "keys") else []
                raise ValueError(
                    f"Split {self.split!r} not found in {local_path}; available: {available}"
                )
            yield from dataset[self.split]
        else:
            yield from load_dataset(self.dataset_name, split=self.split, streaming=True)

    def __iter__(self) -> Iterator[EncodedRecord]:
        epoch = 0
        yielded = 0

        while True:
            rng = random.Random(self.seed + epoch)
            epoch_yielded = 0
            for row in self._load_rows():
                try:
                    encoded = encode_jev_row(
                        row=row,
                        tokenizer=self.tokenizer,
                        shuffle_options=self.shuffle_options,
                        max_length=self.max_length,
                        rng=rng,
                    )
                except ValueError:
                    continue

                yield encoded
                yielded += 1
                epoch_yielded += 1
                if self.max_examples is not None and yielded >= self.max_examples:
                    return

            if not self.infinite or epoch_yielded == 0:
                return
            epoch += 1


def build_dataloader(
    tokenizer: PreTrainedTokenizerBase,
    data_cfg: DataConfig,
    split: str,
    is_train: bool,
    seed: int = 42,
    max_examples: int | None = None,
) -> DataLoader:
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    dataset = JevDecisionDataset(
        dataset_name=data_cfg.dataset_name,
        split=split,
        tokenizer=tokenizer,
        max_length=data_cfg.max_length,
        shuffle_options=data_cfg.shuffle_options_train if is_train else False,
        seed=seed,
        max_examples=max_examples,
        infinite=is_train,
    )

    return DataLoader(
        dataset,
        batch_size=data_cfg.batch_size if is_train else data_cfg.eval_batch_size,
        collate_fn=partial(collate_records, pad_token_id=pad_token_id),
        num_workers=data_cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
