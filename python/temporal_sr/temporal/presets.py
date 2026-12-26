"""
Named accumulator settings used in the Phase 3 benchmark.

Parameters were chosen on the Phase 2 training trajectories, not on the
benchmark scenes. The three textbook variants share one alpha so that they
differ only in how they reject stale history.
"""

from temporal_sr.temporal.accumulation import AccumulationConfig

NAIVE_EMA = AccumulationConfig(alpha=0.4)
TAAU = AccumulationConfig(alpha=0.4, clamp_history=True)
MASK_EMA = AccumulationConfig(alpha=0.4, use_valid_mask=True)
CONFIDENCE_TAAU = AccumulationConfig(
    alpha=0.1,
    progressive=True,
    use_valid_mask=True,
    clamp_history=True,
    confidence_sigma=0.15,
    history_filter="bicubic",
)

PRESETS = {
    "naive_ema": NAIVE_EMA,
    "taau_clamp": TAAU,
    "mask_ema": MASK_EMA,
    "confidence_taau": CONFIDENCE_TAAU,
}
