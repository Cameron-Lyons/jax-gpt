# jax-gpt

Train, finetune, benchmark, and sample GPT-style language models with JAX/Flax.

The layout follows nanoGPT, with config files in `config/` and dataset preparation
scripts in `data/`. Configs are typed dataclasses, training and sampling can be called
from Python, and checkpoints include optimizer state so a run can resume.

## install

Dependencies are declared in `pyproject.toml`. Install the package in editable mode:

```bash
pip install -e .
```

Add extras only for the features you need:

```bash
pip install -e ".[data]"
pip install -e ".[pretrained]"
```

- `.[tokenization]`: GPT-2 BPE tokenization with tiktoken, without `datasets` or `transformers`
- `.[data]`: dataset download and preprocessing scripts
- `.[pretrained]`: loading Hugging Face GPT-2 weights to initialize training or sampling

For a full development environment:

```bash
pip install -e ".[all,dev]"
```

`requirements.txt` is the only pin file: exact versions of the same runtime, extra and
dev dependencies. CI installs with `-c requirements.txt`. Do not add a `uv.lock`; a
second lockfile drifted from these pins while Dependabot kept updating both.

For GPU support, install a JAX build that matches your CUDA setup.

## quick start

The character-level Shakespeare script only needs the base installation. Install
`.[tokenization]` for Shakespeare BPE preparation or `.[data]` for OpenWebText.

Shakespeare downloads use Python's `urllib.request` with the system's trusted CA
certificates and the `http_proxy`, `https_proxy`, and `no_proxy` environment variables.
For a custom CA bundle, set `SSL_CERT_FILE`. The scripts do not read `REQUESTS_CA_BUNDLE`.
HTTP errors stop preparation without caching the error response as `input.txt`.

Prepare the tiny Shakespeare character dataset and train on it:

```bash
python data/shakespeare_char/prepare.py
python -m jax_gpt.train config/train_shakespeare_char.py
```

You can also use the installed console script:

```bash
jax-gpt-train config/train_shakespeare_char.py
```

Sample from the latest checkpoint:

```bash
python -m jax_gpt.sample --out_dir=out-shakespeare-char --start="To be"
```

## training

Train GPT-2 124M on OpenWebText:

```bash
python data/openwebtext/prepare.py
python -m jax_gpt.train config/train_gpt2.py
```

Finetune from pretrained GPT-2 weights:

```bash
python data/shakespeare/prepare.py
python -m jax_gpt.train config/finetune_shakespeare.py
```

Resume a previous run with optimizer state intact:

```bash
python -m jax_gpt.train --init_from=resume --out_dir=out-shakespeare-char
```

## sampling

Sample from a local checkpoint:

```bash
python -m jax_gpt.sample --init_from=resume --out_dir=out-shakespeare-char --start="FILE:prompt.txt"
```

Sample from pretrained GPT-2 variants:

```bash
python -m jax_gpt.sample --init_from=gpt2 --start="The future of AI is"
python -m jax_gpt.sample --init_from=gpt2-medium
python -m jax_gpt.sample --init_from=gpt2-large
python -m jax_gpt.sample --init_from=gpt2-xl
```

`jax_gpt.sample` supports `top_k` and `top_p` filtering:

```bash
python -m jax_gpt.sample --init_from=gpt2 --top_k=None --top_p=0.9 --temperature=0.7
```

## configuration

`jax_gpt.train` and `jax_gpt.sample` accept:

1. A config file as the first argument.
2. `--key=value` overrides after that.

Examples:

```bash
python -m jax_gpt.train config/train_shakespeare_char.py --batch_size=32 --learning_rate=1e-4
python -m jax_gpt.sample config/eval_gpt2.py --top_p=0.95
```

Supported config file types:

- `.py` files with simple assignments and literal arithmetic like `5 * 8`
- `.json` files

The loader parses `.py` config files with `ast` instead of running them with `exec`.
Imports, function calls and other unsupported code raise `ValueError`.

## benchmarking

Run the benchmark suite:

```bash
python -m jax_gpt.benchmark --model_size 124M --device cpu --use_synthetic_data --no_save
```

Or with the installed console script:

```bash
jax-gpt-benchmark --model_size 124M --device cpu --use_synthetic_data --no_save
```

Without `--use_synthetic_data`, the benchmark reads tokens from
`data/openwebtext/train.bin` or `data/train.bin`. If neither file exists, it uses
synthetic data.

## python api

The scripts are also importable:

```python
from jax_gpt.config import SampleConfig, TrainConfig
from jax_gpt.sample import sample_texts
from jax_gpt.train import train

summary = train(TrainConfig(dataset="shakespeare_char", out_dir="out-shakespeare-char"))
samples = sample_texts(SampleConfig(out_dir="out-shakespeare-char", start="Hello"))
```

## project layout

```text
.
├── config/
├── data/
├── jax_gpt/
├── tests/
└── README.md
```

## testing

```bash
ruff check --fix
ruff format
ty check
pytest
```

## model sizes

| Model | Parameters | Layers | Heads | Embedding dimension |
|-------|------------|--------|-------|---------------------|
| 124M  | 124M       | 12     | 12    | 768                 |
| 355M  | 355M       | 24     | 16    | 1024                |
| 774M  | 774M       | 36     | 20    | 1280                |
| 1558M | 1558M      | 48     | 25    | 1600                |

## license

MIT
