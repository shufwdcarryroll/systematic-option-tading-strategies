"""
Execution layer: turns abstract orders into fills with slippage + commissions.

Models:
    - Slippage = `slippage_pct_of_spread` of the bid-ask spread, applied
      against the trader (cross more of the spread on entry, ditto exit).
    - Commission = `commission_per_contract` per leg per side, plus
      a fixed `regulatory_fee_per_contract` on sells.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExecutionConfig:
    slippage_pct_of_spread: float = 0.5  # 0.5 = pay half the spread on top of mid
    commission_per_contract: float = 0.65
    regulatory_fee_per_contract: float = 0.04  # ORF + SEC + TAF approx
    min_ticket_fee: float = 0.0


@dataclass
class Fill:
    price: float
    commission: float
    slippage_dollars: float


def fill_buy(bid: float, ask: float, contracts: int, cfg: ExecutionConfig) -> Fill:
    mid = 0.5 * (bid + ask)
    spread = max(ask - bid, 0.0)
    px = mid + cfg.slippage_pct_of_spread * spread / 2.0
    px = min(px, ask)  # never pay above ask
    px = max(px, 0.01)
    slip = (px - mid) * contracts * 100.0
    comm = cfg.commission_per_contract * contracts
    return Fill(price=round(px, 2), commission=comm, slippage_dollars=slip)


def fill_sell(bid: float, ask: float, contracts: int, cfg: ExecutionConfig) -> Fill:
    mid = 0.5 * (bid + ask)
    spread = max(ask - bid, 0.0)
    px = mid - cfg.slippage_pct_of_spread * spread / 2.0
    px = max(px, bid)  # never sell below bid
    px = max(px, 0.01)
    slip = (mid - px) * contracts * 100.0
    comm = cfg.commission_per_contract * contracts + cfg.regulatory_fee_per_contract * contracts
    return Fill(price=round(px, 2), commission=comm, slippage_dollars=slip)
