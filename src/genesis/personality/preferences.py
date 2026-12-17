"""Deterministic, latent priors for explicit interaction-style preferences."""
import hashlib
import random

PREFERENCE_SCALE_MIN = 1
PREFERENCE_SCALE_MAX = 4
MAX_PREFERENCE_KEY_LENGTH = 120
MAX_PREFERENCE_SEED = (1 << 64) - 1


def normalize_style_preference_key(key: str) -> tuple[str, str]:
    if not isinstance(key, str):
        raise TypeError("preference key must be text.")
    display_key = " ".join(key.split())
    normalized_key = display_key.casefold()
    if not display_key or len(display_key) > MAX_PREFERENCE_KEY_LENGTH:
        raise ValueError(
            f"preference key must contain 1 to {MAX_PREFERENCE_KEY_LENGTH} characters."
        )
    return display_key, normalized_key


def seeded_style_preference_value(
    seed: int,
    normalized_key: str,
    *,
    minimum: int = PREFERENCE_SCALE_MIN,
    maximum: int = PREFERENCE_SCALE_MAX,
) -> int:
    if type(seed) is not int or not 0 <= seed <= MAX_PREFERENCE_SEED:
        raise ValueError("preference seed must be an unsigned 64-bit integer.")
    if (
        type(minimum) is not int
        or type(maximum) is not int
        or not PREFERENCE_SCALE_MIN <= minimum < maximum <= PREFERENCE_SCALE_MAX
    ):
        raise ValueError("preference scale must be within 1 to 4.")
    digest = hashlib.sha256(
        seed.to_bytes(8, byteorder="big") + b"\0" + normalized_key.encode("utf-8")
    ).digest()
    derived_seed = int.from_bytes(digest[:8], byteorder="big")
    return random.Random(derived_seed).randint(minimum, maximum)
