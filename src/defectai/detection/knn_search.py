"""Recherche du plus proche voisin dans la banque de patchs (k = 1)."""

import torch


def nearest_neighbor_distances(queries: torch.Tensor, bank: torch.Tensor,
                               chunk_size: int = 20000) -> torch.Tensor:
    """Distance euclidienne de chaque requête à son plus proche voisin.

    queries : (Q, C)  patchs de l'image testée
    bank    : (N, C)  banque de patchs normaux
    retourne: (Q,)    un score par requête
    """
    q_sq = (queries ** 2).sum(dim=1, keepdim=True)        # (Q, 1)
    best = torch.full((queries.shape[0],), float("inf"))  # (Q,)

    for start in range(0, bank.shape[0], chunk_size):
        chunk = bank[start:start + chunk_size]            # (n, C)
        c_sq = (chunk ** 2).sum(dim=1)                    # (n,)
        # carré de la distance : ||q||² + ||c||² - 2 q·c
        dist_sq = q_sq + c_sq.unsqueeze(0) - 2.0 * queries @ chunk.T   # (Q, n)
        best = torch.minimum(best, dist_sq.min(dim=1).values)

    return best.clamp(min=0).sqrt()