"""
Prepare the tiny Shakespeare dataset with GPT-2 BPE tokens for finetuning pretrained GPT-2.
The shakespeare_char dataset uses character-level tokens instead.
Writes train.bin and val.bin next to this script.
"""

import importlib
import os
from typing import Any
from urllib.request import urlopen

import numpy as np


def _load_data_dependency(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            "Shakespeare data prep requires the 'tokenization' extra: "
            "pip install -e '.[tokenization]'"
        ) from exc


# download the tiny shakespeare dataset
input_file_path = os.path.join(os.path.dirname(__file__), "input.txt")
if not os.path.exists(input_file_path):
    data_url = (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    )
    with urlopen(data_url) as response:
        text = response.read().decode("utf-8")
    with open(input_file_path, "w", encoding="utf-8") as f:
        f.write(text)

with open(input_file_path, "r", encoding="utf-8") as f:
    data = f.read()
n = len(data)
train_data = data[: int(n * 0.9)]
val_data = data[int(n * 0.9) :]

# encode with tiktoken gpt2 bpe
tiktoken = _load_data_dependency("tiktoken")
enc = tiktoken.get_encoding("gpt2")
train_ids = enc.encode_ordinary(train_data)
val_ids = enc.encode_ordinary(val_data)
print(f"train has {len(train_ids):,} tokens")
print(f"val has {len(val_ids):,} tokens")

# export to bin files
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)
train_ids.tofile(os.path.join(os.path.dirname(__file__), "train.bin"))
val_ids.tofile(os.path.join(os.path.dirname(__file__), "val.bin"))

print(f"Shakespeare data (BPE tokenized) prepared and saved to {os.path.dirname(__file__)}")
