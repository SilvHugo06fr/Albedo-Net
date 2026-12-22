"""Fonction de masquage requise à l'import de l'encodeur ; inutilisée en inférence."""

from __future__ import annotations

import torch


def make_mask(
    batch_size: int,
    strategy: str = "grid",
    num_tokens: int = 64,
    mask_ratio: float = 0.75,
    device: str = "cpu",
) -> torch.BoolTensor:
    raise NotImplementedError(
        "make_mask() n'est pas implémenté dans ce projet d'inférence — "
        "il ne devrait jamais être appelé (mask_override est toujours fourni)."
    )
