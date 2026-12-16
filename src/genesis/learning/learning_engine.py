"""Offline next-byte training and reproducible scoring of a single example."""
import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from genesis.core.neural_network import GenesisNetwork, encode_text


@dataclass(frozen=True, slots=True)
class LearningMetrics:
    loss_before: float
    loss_after: float
    steps: int


def make_example(model: GenesisNetwork, text: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids = encode_text(text)
    if not 2 <= len(ids) <= model.config.context_bytes + 1:
        raise ValueError(f'Use de 2 a {model.config.context_bytes + 1} bytes UTF-8.')
    device = next(model.parameters()).device
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    return tokens[:, :-1], tokens[:, 1:]


def loss_tensor(model: GenesisNetwork, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))


@torch.inference_mode()
def measure_loss(model: GenesisNetwork, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    was_training = model.training
    model.eval()
    try:
        score = float(loss_tensor(model, inputs, targets).item())
        if not math.isfinite(score):
            raise ValueError('A perda nao e finita.')
        return score
    finally:
        model.train(was_training)


def train_example(model: GenesisNetwork, text: str, steps: int = 40) -> LearningMetrics:
    if type(steps) is not int or not 1 <= steps <= 500:
        raise ValueError('Use entre 1 e 500 passos.')
    inputs, targets = make_example(model, text)
    before = measure_loss(model, inputs, targets)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    was_training = model.training
    model.train()
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_tensor(model, inputs, targets)
            if not bool(torch.isfinite(loss).item()):
                raise ValueError('Treino interrompido: perda nao finita.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        after = measure_loss(model, inputs, targets)
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    return LearningMetrics(before, after, steps)


def train_examples(model: GenesisNetwork, texts: list[str], steps: int = 40) -> LearningMetrics:
    """Train several equal-length or padded byte sequences in a balanced batch."""
    if not texts:
        raise ValueError("Use pelo menos um texto.")
    if type(steps) is not int or not 1 <= steps <= 500:
        raise ValueError("Use entre 1 e 500 passos.")
    encoded = [encode_text(text) for text in texts]
    if any(len(ids) < 2 or len(ids) > model.config.context_bytes + 1 for ids in encoded):
        raise ValueError(
            f"Use textos de 2 a {model.config.context_bytes + 1} bytes UTF-8."
        )
    length = max(len(ids) for ids in encoded)
    device = next(model.parameters()).device
    tokens = torch.full((len(encoded), length), 0, dtype=torch.long, device=device)
    for row, ids in enumerate(encoded):
        tokens[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    # Padding is followed by actual targets only; byte 0 is not a padding token.
    targets = tokens[:, 1:]
    valid_targets = torch.arange(1, length, device=device).unsqueeze(0) < torch.tensor(
        [len(ids) for ids in encoded], dtype=torch.long, device=device
    ).unsqueeze(1)
    inputs = tokens[:, :-1]

    def batch_loss() -> torch.Tensor:
        logits = model(inputs)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).reshape(len(encoded), -1)
        per_example = losses.masked_fill(~valid_targets, 0).sum(dim=1)
        per_example = per_example / valid_targets.sum(dim=1)
        return per_example.mean()

    def measure() -> float:
        was_training = model.training
        model.eval()
        try:
            loss = float(batch_loss().item())
            if not math.isfinite(loss):
                raise ValueError("A perda nao e finita.")
            return loss
        finally:
            model.train(was_training)

    before = measure()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    was_training = model.training
    model.train()
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss()
            if not bool(torch.isfinite(loss).item()):
                raise ValueError("Treino interrompido: perda nao finita.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        after = measure()
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    return LearningMetrics(before, after, steps)
