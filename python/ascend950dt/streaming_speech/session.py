"""Session and final-unit hooks for standard FC duplex."""

from functools import wraps
from pathlib import Path


def reuse_tts(model, checkpoint, stats):
    """Keep duplex initialization from replacing the accelerated tokenizer."""
    expected = Path(checkpoint).resolve()
    tokenizer = model.tts.audio_tokenizer
    stats["tts_reuses"] = 0

    def reuse(model_dir=None, enable_float16=False, n_timesteps=None, **kwargs):
        if model_dir and Path(model_dir).resolve() != expected:
            raise ValueError("Use a separate model instance for a different vocoder")
        if n_timesteps is not None and n_timesteps != tokenizer.n_timesteps:
            raise ValueError("Conflicting Flow step count")
        stats["tts_reuses"] += 1
        return tokenizer

    model.init_tts = reuse


def wrap_synthesis(synthesize):
    """Wrap the FC duplex synthesis function once at service startup."""

    @wraps(synthesize)
    def finish_turn(host, *args, **opts):
        if opts.get("end_of_turn") and opts.get("max_new_token") == 26:
            opts["max_new_token"] = 76
        return synthesize(host, *args, **opts)

    return finish_turn
