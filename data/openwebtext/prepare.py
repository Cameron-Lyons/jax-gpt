"""
Prepare the OpenWebText dataset for GPT-2 training.
Downloads OpenWebText and tokenizes it with the GPT-2 BPE encoding.
Writes train.bin and val.bin next to this script, with token ids stored as raw uint16 values.
"""

import importlib
import os
from typing import Any

import numpy as np


def _load_data_dependency(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            "OpenWebText data prep requires the 'data' extra: pip install -e '.[data]'"
        ) from exc


num_proc = 8
num_proc_load_dataset = num_proc

if __name__ == "__main__":
    load_dataset = _load_data_dependency("datasets").load_dataset
    tiktoken = _load_data_dependency("tiktoken")

    dataset = load_dataset("openwebtext", num_proc=num_proc_load_dataset)

    split_dataset = dataset["train"].train_test_split(test_size=0.0005, seed=2357, shuffle=True)
    split_dataset["val"] = split_dataset.pop("test")

    enc = tiktoken.get_encoding("gpt2")

    def process(example):
        ids = enc.encode_ordinary(example["text"])
        ids.append(enc.eot_token)
        out = {"ids": ids, "len": len(ids)}
        return out

    tokenized = split_dataset.map(
        process,
        remove_columns=["text"],
        desc="tokenizing the splits",
        num_proc=num_proc,
    )

    for split, dset in tokenized.items():
        arr_len = np.sum(dset["len"], dtype=np.uint64)
        filename = os.path.join(os.path.dirname(__file__), f"{split}.bin")
        dtype = np.uint16
        arr = np.memmap(filename, dtype=dtype, mode="w+", shape=(arr_len,))
        total_batches = 1024

        idx = 0
        for batch_idx in range(total_batches):
            batch = dset.shard(
                num_shards=total_batches, index=batch_idx, contiguous=True
            ).with_format("numpy")
            arr_batch = np.concatenate(batch["ids"])
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()

    print("OpenWebText data preparation complete!")
    print(f"Files saved to {os.path.dirname(__file__)}")
