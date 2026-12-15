"""Tests for the generation/sampling pipeline using model.py's GPT."""

import jax.numpy as jnp
import pytest
from jax import random

from jax_gpt.model import GPT, GPTConfig, generate


@pytest.fixture
def tiny_model():
    config = GPTConfig(
        n_layer=1,
        n_head=2,
        n_embd=32,
        vocab_size=64,
        block_size=16,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
        attn_pdrop=0.0,
        dtype="float32",
    )
    model = GPT(config)
    rng = random.PRNGKey(0)
    dummy = jnp.ones((1, 16), dtype=jnp.int32)
    variables = model.init(rng, dummy)
    return model, variables, config


class TestAutoregressive:
    def test_generate_rejects_context_overflow(self, tiny_model):
        model, variables, config = tiny_model
        prompt = jnp.ones((1, config.block_size - 1), dtype=jnp.int32)

        with pytest.raises(ValueError):
            generate(model, variables, prompt, max_new_tokens=2, temperature=0.0)
