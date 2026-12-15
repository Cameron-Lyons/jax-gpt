"""Parameter conversion between functional (gpt2.py) and Flax (model.py) formats."""

from typing import Any, Dict

import jax
import jax.numpy as jnp

from .model import GPT, GPTConfig


def _convert_linear(layer: Dict[str, Any], *, to_flax: bool) -> Dict[str, Any]:
    if to_flax:
        return {"kernel": layer["w"], "bias": layer["b"]}
    return {"w": layer["kernel"], "b": layer["bias"]}


def _convert_ln(layer: Dict[str, Any], *, to_flax: bool) -> Dict[str, Any]:
    if to_flax:
        return {"scale": layer["g"], "bias": layer["b"]}
    return {"g": layer["scale"], "b": layer["bias"]}


def _convert_block(block: Dict[str, Any], *, to_flax: bool) -> Dict[str, Any]:
    return {
        "attn": {
            "c_attn": _convert_linear(block["attn"]["c_attn"], to_flax=to_flax),
            "c_proj": _convert_linear(block["attn"]["c_proj"], to_flax=to_flax),
        },
        "mlp": {
            "c_fc": _convert_linear(block["mlp"]["c_fc"], to_flax=to_flax),
            "c_proj": _convert_linear(block["mlp"]["c_proj"], to_flax=to_flax),
        },
        "ln_1": _convert_ln(block["ln_1"], to_flax=to_flax),
        "ln_2": _convert_ln(block["ln_2"], to_flax=to_flax),
    }


def convert_functional_to_flax_params(
    functional_params: Dict[str, Any],
    config: GPTConfig,
) -> Dict[str, Any]:
    """Convert parameters from functional gpt2.py format to model.py GPT Flax format.

    The functional format (from utils.load_encoder_hparams_and_params) uses:
      wte: (vocab_size, n_embd)
      wpe: (block_size, n_embd)
      blocks[i].attn.c_attn.w/b, where w has shape (n_embd, 3*n_embd)
      blocks[i].attn.c_proj.w/b
      blocks[i].mlp.c_fc.w/b
      blocks[i].mlp.c_proj.w/b
      blocks[i].ln_1.g/b
      blocks[i].ln_2.g/b
      ln_f.g/b

    The Flax format (model.py GPT) uses:
      wte/embedding: (vocab_size, n_embd)
      wpe/embedding: (block_size, n_embd)
      h_{i}/attn/c_attn/kernel|bias
      h_{i}/attn/c_proj/kernel|bias
      h_{i}/mlp/c_fc/kernel|bias
      h_{i}/mlp/c_proj/kernel|bias
      h_{i}/ln_1/scale|bias
      h_{i}/ln_2/scale|bias
      ln_f/scale|bias
    """
    flax_params: Dict[str, Any] = {
        "wte": {"embedding": functional_params["wte"]},
        "wpe": {"embedding": functional_params["wpe"]},
    }

    for i, block in enumerate(functional_params["blocks"]):
        flax_params[f"h_{i}"] = _convert_block(block, to_flax=True)

    flax_params["ln_f"] = _convert_ln(functional_params["ln_f"], to_flax=True)

    if not config.tie_word_embeddings:
        flax_params["lm_head"] = {"kernel": functional_params["wte"].T}

    return flax_params


def convert_flax_to_functional_params(
    flax_params: Dict[str, Any],
    config: GPTConfig,
) -> Dict[str, Any]:
    """Convert parameters from Flax (model.py GPT) format to functional (gpt2.py) format."""
    return {
        "wte": flax_params["wte"]["embedding"],
        "wpe": flax_params["wpe"]["embedding"],
        "blocks": [
            _convert_block(flax_params[f"h_{i}"], to_flax=False) for i in range(config.n_layer)
        ],
        "ln_f": _convert_ln(flax_params["ln_f"], to_flax=False),
    }


def verify_parameter_conversion(
    functional_params: Dict[str, Any],
    flax_params: Dict[str, Any],
    config: GPTConfig,
    dummy_input: jax.Array,
    n_head: int,
) -> bool:
    """Return True if both formats produce outputs within 1e-4 of each other."""
    from .gpt2 import gpt2 as gpt2_fn

    functional_output = gpt2_fn(dummy_input, **functional_params, n_head=n_head)

    model = GPT(config)
    flax_output, _, _ = model.apply({"params": flax_params}, dummy_input[None], training=False)  # ty: ignore[invalid-assignment]
    flax_output = flax_output[0]

    diff = jnp.abs(functional_output - flax_output).max()
    return float(diff) < 1e-4
