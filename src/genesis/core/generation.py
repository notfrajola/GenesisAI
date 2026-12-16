"""Bounded greedy generation of UTF-8 byte continuations."""
import torch

from genesis.core.neural_network import GenesisNetwork, encode_text

MAX_GENERATED_BYTES = 128
CONTROLLED_GENERATION_SUITE = "controlled_generation_v1"


def generate_text(
    model: GenesisNetwork,
    prompt: str,
    *,
    max_new_bytes: int = 32,
) -> str:
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a nonempty string.")
    if type(max_new_bytes) is not int or not 1 <= max_new_bytes <= MAX_GENERATED_BYTES:
        raise ValueError(f"max_new_bytes must be between 1 and {MAX_GENERATED_BYTES}.")

    prompt_ids = encode_text(prompt)
    if not prompt_ids:
        raise ValueError("prompt must contain at least one UTF-8 byte.")
    context = list(prompt_ids[-model.config.context_bytes :])
    generated: list[int] = []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_new_bytes):
                input_ids = torch.tensor(
                    [context[-model.config.context_bytes :]],
                    dtype=torch.long,
                    device=next(model.parameters()).device,
                )
                logits = model(input_ids)[0, -1]
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Generation stopped because logits are not finite.")
                next_byte = int(torch.argmax(logits).item())
                generated.append(next_byte)
                context.append(next_byte)
    finally:
        model.train(was_training)

    return bytes(generated).decode("utf-8", errors="replace")
