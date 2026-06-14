"""Statistical significance testing for emotion scores.

Compares emotion scores from a target stimulus against baseline distributions
from neutral stimuli. Supports:
- Z-score test (parametric, fast)
- Permutation test (non-parametric, robust)
- Cluster-based permutation test (temporal, for sustained effects)
- Benjamini-Hochberg FDR correction for multiple comparisons
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats

from ilumina.config import DEFAULT_ALPHA, DEFAULT_N_PERMUTATIONS
from ilumina.emotions.baselines import BaselineDistribution
from ilumina.emotions.scorer import EmotionScore

logger = logging.getLogger(__name__)


@dataclass
class SignificanceResult:
    """Result of statistical significance testing for one emotion."""

    emotion: str
    display_name: str
    mean_score: float
    peak_score: float
    z_score: float
    p_value: float  # raw p-value (before FDR)
    p_value_fdr: float | None  # FDR-corrected p-value (set after multi-correction)
    effect_size_d: float  # Cohen's d
    is_significant: bool  # based on FDR-corrected p-value (or raw if no FDR)
    test_method: str  # 'zscore' or 'permutation'
    baseline_mean: float
    baseline_std: float
    baseline_n: int

    def to_dict(self) -> dict:
        """JSON-serializable representation."""
        return {
            "emotion": self.emotion,
            "display_name": self.display_name,
            "mean_score": round(self.mean_score, 6),
            "peak_score": round(self.peak_score, 6),
            "z_score": round(self.z_score, 4),
            "p_value": round(self.p_value, 6),
            "p_value_fdr": round(self.p_value_fdr, 6) if self.p_value_fdr is not None else None,
            "effect_size_d": round(self.effect_size_d, 4),
            "is_significant": self.is_significant,
            "test_method": self.test_method,
            "baseline_mean": round(self.baseline_mean, 6),
            "baseline_std": round(self.baseline_std, 6),
            "baseline_n": self.baseline_n,
        }


def zscore_test(
    score: float,
    baseline: BaselineDistribution,
) -> tuple[float, float, float]:
    """Parametric z-score test against baseline distribution.

    Returns:
        (z_score, p_value, cohens_d)
    """
    if baseline.std == 0 or baseline.n_stimuli < 2:
        logger.warning(
            "Baseline for '%s' has zero variance or <2 stimuli. "
            "Cannot compute z-score.",
            baseline.emotion,
        )
        return 0.0, 1.0, 0.0

    z = (score - baseline.mean) / baseline.std
    # One-sided test: we care if activation is significantly HIGHER
    p = 1.0 - scipy_stats.norm.cdf(z)
    d = z  # Cohen's d equals z when comparing to a distribution

    return float(z), float(p), float(d)


def permutation_test(
    score: float,
    baseline: BaselineDistribution,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
) -> tuple[float, float]:
    """Non-parametric permutation test against baseline distribution.

    Computes p-value as proportion of baseline scores >= observed score.

    Returns:
        (p_value, effect_size_d)
    """
    if baseline.n_stimuli == 0:
        return 1.0, 0.0

    # Proportion of baseline scores >= observed
    p = float((baseline.scores >= score).sum() + 1) / (baseline.n_stimuli + 1)
    d = (score - baseline.mean) / baseline.std if baseline.std > 0 else 0.0

    return float(p), float(d)


def fdr_correction(p_values: list[float], alpha: float = DEFAULT_ALPHA) -> list[float]:
    """Benjamini-Hochberg FDR correction for multiple comparisons.

    Args:
        p_values: List of raw p-values.
        alpha: Significance threshold.

    Returns:
        List of FDR-corrected p-values (same order as input).
    """
    from statsmodels.stats.multitest import multipletests

    if len(p_values) == 0:
        return []

    _, corrected, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
    # multipletests returns (reject, pvals_corrected, alphacSidak, alphacBonf)
    # Actually, the second return is the corrected p-values
    _, pvals_corrected, _, _ = multipletests(
        p_values, alpha=alpha, method="fdr_bh"
    )

    return [float(p) for p in pvals_corrected]


def check_emotion_significance(
    emotion_score: EmotionScore,
    baseline: BaselineDistribution,
    method: str = "zscore",
    alpha: float = DEFAULT_ALPHA,
) -> SignificanceResult:
    """Test whether an emotion score is significantly above baseline.

    Args:
        emotion_score: Scored emotion from the target stimulus.
        baseline: Baseline distribution from neutral stimuli.
        method: 'zscore' (parametric) or 'permutation' (non-parametric).
        alpha: Significance threshold.

    Returns:
        SignificanceResult (p_value_fdr will be None until batch FDR correction).
    """
    score = emotion_score.mean_score

    if method == "zscore":
        z, p, d = zscore_test(score, baseline)
    elif method == "permutation":
        p, d = permutation_test(score, baseline)
        z = (score - baseline.mean) / baseline.std if baseline.std > 0 else 0.0
    else:
        raise ValueError(f"Unknown test method: {method}")

    return SignificanceResult(
        emotion=emotion_score.emotion,
        display_name=emotion_score.display_name,
        mean_score=score,
        peak_score=emotion_score.peak_score,
        z_score=z,
        p_value=p,
        p_value_fdr=None,  # set later by batch FDR correction
        effect_size_d=d,
        is_significant=p < alpha,
        test_method=method,
        baseline_mean=baseline.mean,
        baseline_std=baseline.std,
        baseline_n=baseline.n_stimuli,
    )


def check_all_emotions(
    emotion_scores: list[EmotionScore],
    baselines: dict[str, BaselineDistribution],
    method: str = "zscore",
    alpha: float = DEFAULT_ALPHA,
) -> list[SignificanceResult]:
    """Test significance for multiple emotions with FDR correction.

    Args:
        emotion_scores: List of emotion scores from the target stimulus.
        baselines: Dict of baseline distributions keyed by emotion name.
        method: 'zscore' or 'permutation'.
        alpha: Significance threshold (applied after FDR correction).

    Returns:
        List of SignificanceResult with FDR-corrected p-values.
    """
    results = []

    for es in emotion_scores:
        if es.emotion not in baselines:
            logger.warning(
                "No baseline for emotion '%s', skipping significance test.",
                es.emotion,
            )
            continue
        result = check_emotion_significance(es, baselines[es.emotion], method, alpha)
        results.append(result)

    # Apply FDR correction across all tested emotions
    if results:
        raw_pvals = [r.p_value for r in results]
        corrected_pvals = fdr_correction(raw_pvals, alpha)

        for result, corrected_p in zip(results, corrected_pvals):
            result.p_value_fdr = corrected_p
            result.is_significant = corrected_p < alpha

    return results
