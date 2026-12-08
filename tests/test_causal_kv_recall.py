import jax
import jax.numpy as jnp

from src.jax.v5_model import (
    ModelConfigV5 as JAXConfigV5,
    PRESETS_V5,
    generate_tri_stream_jax,
    init_params_v5,
)


class DummyTokenizer:
    """Minimal mock tokenizer for testing generation without external tokenizers."""

    def __init__(self, vocab_size=500):
        self.vocab_size = vocab_size
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [10, 20, 30]

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(f"tok_{t}" for t in token_ids)


def test_jax_phased_thinking_scratchpad_cross_referencing():
    """Verifies that JAX tri-stream generation supports phased thinking scratchpad and dynamic KV buffer append."""
    cfg = dict(PRESETS_V5["v5_small"])
    cfg["vocab_size"] = 256
    cfg["num_shells"] = 4
    cfg["surface_dim"] = 64
    cfg["num_heads"] = 4
    config = JAXConfigV5(**cfg)

    key = jax.random.PRNGKey(123)
    params, buffers = init_params_v5(key, config)

    # Force temporal decision bias to trigger thinking and answering in JAX
    params["motor.temporal_router.bias"] = jnp.array([2.0, -2.0, 2.0])

    tok = DummyTokenizer(vocab_size=256)

    res = generate_tri_stream_jax(
        params=params,
        buffers=buffers,
        config=config,
        prompt="Solve math problem",
        tokenizer=tok,
        max_new_tokens=8,
        temperature=0.5,
        phased=True,
    )

    assert "thinking" in res
    assert "answer" in res
    assert "temporal_decisions" in res
    assert res["temporal_decisions"]["think"] is True
    assert res["temporal_decisions"]["answer"] is True
