"""Strategy registry + factory."""

from __future__ import annotations

from typing import Any

from .base import BaseStrategy, StrategyConfig
from .credit_spread import CreditSpreadConfig, CreditSpreadStrategy
from .gamma_scalping import GammaScalpingConfig, GammaScalpingStrategy
from .iron_condor import IronCondorConfig, IronCondorStrategy
from .orb_overlay import ORBConfig, ORBOverlayStrategy
from .straddle import StraddleConfig, StraddleStrategy

REGISTRY: dict[str, tuple[type[BaseStrategy], type[StrategyConfig]]] = {
    "iron_condor":     (IronCondorStrategy,    IronCondorConfig),
    "credit_spread":   (CreditSpreadStrategy,  CreditSpreadConfig),
    "straddle":        (StraddleStrategy,      StraddleConfig),
    "gamma_scalping":  (GammaScalpingStrategy, GammaScalpingConfig),
    "orb_overlay":     (ORBOverlayStrategy,    ORBConfig),
}


def build_strategy(name: str, params: dict[str, Any]) -> BaseStrategy:
    if name not in REGISTRY:
        raise KeyError(f"Unknown strategy: {name}. Options: {list(REGISTRY)}")
    strat_cls, cfg_cls = REGISTRY[name]
    # Filter params to fields the dataclass accepts
    valid_fields = set(cfg_cls.__dataclass_fields__.keys())
    filtered = {k: v for k, v in params.items() if k in valid_fields}
    return strat_cls(cfg_cls(**filtered))


__all__ = [
    "BaseStrategy", "StrategyConfig", "build_strategy", "REGISTRY",
    "IronCondorStrategy", "IronCondorConfig",
    "CreditSpreadStrategy", "CreditSpreadConfig",
    "StraddleStrategy", "StraddleConfig",
    "GammaScalpingStrategy", "GammaScalpingConfig",
    "ORBOverlayStrategy", "ORBConfig",
]
