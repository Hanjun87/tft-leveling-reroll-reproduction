"""Exact one-refresh target probability from a shared cost-tier pool."""

from math import comb, fsum


def choose(n: int, k: int) -> int:
    return comb(n, k) if 0 <= k <= n else 0


def hit_probability(shop_size: int, tier_odds: float,
                    target_copies: int, other_copies: int) -> float:
    if shop_size <= 0 or target_copies <= 0 or other_copies < 0:
        raise ValueError("Shop and target pool must be positive")
    if target_copies + other_copies < shop_size:
        raise ValueError("Pool must cover a whole shop")
    if not 0 <= tier_odds <= 1:
        raise ValueError("Tier odds must be in [0, 1]")
    total = target_copies + other_copies
    no_hit = fsum(
        choose(shop_size, k) * tier_odds ** k * (1 - tier_odds) ** (shop_size-k)
        * choose(other_copies, k) / choose(total, k)
        for k in range(shop_size + 1)
    )
    return 1 - no_hit
