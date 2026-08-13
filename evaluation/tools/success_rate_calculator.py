# Copyright 2024 THU-BPM MarkLLM / evaluate-code-watermark.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ==========================================================
# success_rate_calculator.py
# Description: Calculate success rate of watermark detection
# ==========================================================

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn import metrics as sk_metrics

from exceptions.exceptions import TypeMismatchException, ConfigurationError


def find_code_start(tokenized_prefix, tokenized_code, n: int = 10) -> int:
    """Locate where generated code begins inside a longer tokenized prefix.

    Adapted from code-watermark ``src/utils.py``. Returns the start index in
    ``tokenized_prefix``, or ``-1`` if no match of the first ``n`` code tokens.
    """
    prefix_tokens = (
        tokenized_prefix.tolist()
        if hasattr(tokenized_prefix, "tolist")
        else list(tokenized_prefix)
    )
    code_tokens = (
        tokenized_code.tolist()
        if hasattr(tokenized_code, "tolist")
        else list(tokenized_code)
    )
    if len(code_tokens) < n or len(prefix_tokens) < n:
        return -1
    for i in range(len(prefix_tokens) - n + 1):
        if prefix_tokens[i : i + n] == code_tokens[:n]:
            return i
    return -1


def get_roc_auc(
    human_z: Sequence[float], machine_z: Sequence[float]
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """ROC-AUC with human (unWM) as negative and machine (WM) as positive.

    Adapted from code-watermark ``src/utils.py``. Higher scores = positive.
    Lengths need not match (unlike the original assert).
    """
    baseline_z_scores = np.asarray(human_z, dtype=float)
    watermark_z_scores = np.asarray(machine_z, dtype=float)
    all_scores = np.concatenate([baseline_z_scores, watermark_z_scores])
    all_labels = np.concatenate(
        [
            np.zeros_like(baseline_z_scores),
            np.ones_like(watermark_z_scores),
        ]
    )
    fpr, tpr, thresholds = sk_metrics.roc_curve(all_labels, all_scores, pos_label=1)
    roc_auc = float(sk_metrics.auc(fpr, tpr))
    return roc_auc, fpr, tpr, thresholds


def get_tpr(fpr: Sequence[float], tpr: Sequence[float], error_rate: float) -> float:
    """TPR at the largest ROC point with FPR ≤ ``error_rate``.

    Adapted from code-watermark ``src/utils.py``.
    """
    assert len(fpr) == len(tpr)
    value: Optional[float] = None
    for f, t in zip(fpr, tpr):
        if f <= error_rate:
            value = float(t)
        else:
            if value is None:
                return 0.0
            return value
    if value is None:
        return 0.0
    return value


def _threshold_at_target_fpr(
    fpr: np.ndarray, thresholds: np.ndarray, target_fpr: float
) -> float:
    """Score threshold (higher-is-positive) for the last ROC point with FPR ≤ target.

    ``sklearn.roc_curve``: ``thresholds[i]`` corresponds to ``(fpr[i+1], tpr[i+1])``.
    """
    idx: Optional[int] = None
    for i, f in enumerate(fpr):
        if f <= target_fpr:
            idx = i
        else:
            break
    if idx is None:
        # No point with FPR ≤ target: reject everything (above max score).
        return float("inf")
    if idx == 0:
        # Only the (0,0)-style start point: no sample scored positive yet.
        return float(thresholds[0]) if len(thresholds) else float("inf")
    thr_i = min(idx - 1, len(thresholds) - 1)
    return float(thresholds[thr_i])


def auroc(wm_scores: List[float], unwm_scores: List[float]) -> float:
    """AUROC; higher score = more likely watermarked."""
    if not wm_scores or not unwm_scores:
        return 0.5
    roc, _, _, _ = get_roc_auc(unwm_scores, wm_scores)
    return roc


def compute_rq2_metrics(
    wm_scores: List[float],
    unwm_scores: List[float],
    wm_decisions: List[bool],
    unwm_decisions: List[bool],
    *,
    target_fpr: float = 0.01,
    fixed_threshold: Optional[float] = None,
    fixed_threshold_source: str = "config",
    reverse: bool = False,
) -> Dict[str, Any]:
    """Bundle primary RQ2 metrics.

    - ``at_target_fpr``: TPR at empirical FPR ≤ target_fpr (ROC / code-watermark)
    - ``at_fixed_threshold``: native config decision (bools) or score cut
    - ``at_best_f1``: in-sample F1-maximizing oracle (reference only)
    - ``auroc``: threshold-free ranking quality
    """
    labels = ["TPR", "F1", "FPR", "ACC"]
    target_calc = DynamicThresholdSuccessRateCalculator(
        labels=labels, rule="target_fpr", target_fpr=target_fpr, reverse=reverse
    )
    best_calc = DynamicThresholdSuccessRateCalculator(
        labels=labels, rule="best", reverse=reverse
    )
    at_target = target_calc.calculate(wm_scores, unwm_scores)
    at_best = best_calc.calculate(wm_scores, unwm_scores)
    at_best["note"] = "in-sample oracle; not primary"

    fund = FundamentalSuccessRateCalculator(labels=labels, reverse=False)
    at_fixed = fund.calculate(wm_decisions, unwm_decisions)
    at_fixed_block: Dict[str, Any] = {
        "threshold_source": fixed_threshold_source,
        **at_fixed,
    }
    if fixed_threshold is not None:
        at_fixed_block["threshold"] = float(fixed_threshold)

    wm_for_auc = [-s for s in wm_scores] if reverse else wm_scores
    un_for_auc = [-s for s in unwm_scores] if reverse else unwm_scores

    return {
        "score_polarity": (
            "lower_is_watermarked" if reverse else "higher_is_watermarked"
        ),
        "auroc": auroc(wm_for_auc, un_for_auc),
        "at_target_fpr": {
            "target_fpr": float(target_fpr),
            **at_target,
        },
        "at_fixed_threshold": at_fixed_block,
        "at_best_f1": at_best,
    }


class DetectionResult:
    """Detection result."""

    def __init__(self, gold_label: bool, detect_result: Union[bool, float]) -> None:
        """
            Initialize the detection result.

            Parameters:
                gold_label (bool): The expected watermark presence.
                detect_result (Union[bool, float]): The detection result.
        """
        self.gold_label = gold_label
        self.detect_result = detect_result


class BaseSuccessRateCalculator:
    """Base class for success rate calculator."""
    def __init__(self, labels: List[str] = ['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC']) -> None:
        """
            Initialize the success rate calculator.

            Parameters:
                labels (List[str]): The list of metric labels to include in the output.
        """
        self.labels = labels
    
    def _check_instance(self, data: List[Union[bool, float]], expected_type: type):
        """Check if the data is an instance of the expected type."""
        for d in data:
            if not isinstance(d, expected_type):
                raise TypeMismatchException(expected_type, type(d))
    
    def _filter_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """Filter metrics based on the provided labels."""
        return {label: metrics[label] for label in self.labels if label in metrics}
    
    def calculate(self, watermarked_result: List[Union[bool, float]], non_watermarked_result: List[Union[bool, float]]) -> Dict[str, float]:
        """Calculate success rates based on provided results."""
        pass


class FundamentalSuccessRateCalculator(BaseSuccessRateCalculator):
    """
        Calculator for fundamental success rates of watermark detection.

        Handles fixed boolean decisions and score+threshold cuts (with optional
        ``reverse`` polarity: lower scores are positive / watermarked).
    """

    def __init__(
        self,
        labels: List[str] = ['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC'],
        reverse: bool = False,
    ) -> None:
        """
            Initialize the fundamental success rate calculator.

            Parameters:
                labels (List[str]): The list of metric labels to include in the output.
                reverse (bool): If True, scores ≤ threshold count as positive
                    (watermarked). If False, scores ≥ threshold are positive.
        """
        super().__init__(labels)
        self.reverse = reverse

    def _compute_metrics(
        self,
        inputs: List[DetectionResult],
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute TPR/FPR/… from boolean decisions or score+threshold cuts."""
        if threshold is None:
            TP = sum(1 for d in inputs if d.detect_result and d.gold_label)
            TN = sum(1 for d in inputs if not d.detect_result and not d.gold_label)
            FP = sum(1 for d in inputs if d.detect_result and not d.gold_label)
            FN = sum(1 for d in inputs if not d.detect_result and d.gold_label)
        elif not self.reverse:
            TP = sum(1 for x in inputs if x.detect_result >= threshold and x.gold_label)
            FP = sum(1 for x in inputs if x.detect_result >= threshold and not x.gold_label)
            TN = sum(1 for x in inputs if x.detect_result < threshold and not x.gold_label)
            FN = sum(1 for x in inputs if x.detect_result < threshold and x.gold_label)
        else:
            TP = sum(1 for x in inputs if x.detect_result <= threshold and x.gold_label)
            FP = sum(1 for x in inputs if x.detect_result <= threshold and not x.gold_label)
            TN = sum(1 for x in inputs if x.detect_result > threshold and not x.gold_label)
            FN = sum(1 for x in inputs if x.detect_result > threshold and x.gold_label)

        TPR = TP / (TP + FN) if TP + FN else 0.0
        FPR = FP / (FP + TN) if FP + TN else 0.0
        TNR = TN / (TN + FP) if TN + FP else 0.0
        FNR = FN / (FN + TP) if FN + TP else 0.0
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / (TP + FN) if TP + FN else 0.0
        F1 = 2 * (P * R) / (P + R) if P + R else 0.0
        ACC = (TP + TN) / (len(inputs)) if inputs else 0.0

        return {
            'TPR': TPR, 'TNR': TNR, 'FPR': FPR, 'FNR': FNR,
            'P': P, 'R': R, 'F1': F1, 'ACC': ACC
        }

    def calculate(
        self,
        watermarked_result: List[Union[bool, float]],
        non_watermarked_result: List[Union[bool, float]],
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """Calculate success rates.

        - ``threshold is None``: expect booleans (fixed detector decisions).
        - ``threshold`` set: expect floats and apply the cut (respects ``reverse``).
        """
        if threshold is None:
            self._check_instance(watermarked_result, bool)
            self._check_instance(non_watermarked_result, bool)
        else:
            self._check_instance(watermarked_result + non_watermarked_result, float)

        inputs = (
            [DetectionResult(True, x) for x in watermarked_result]
            + [DetectionResult(False, x) for x in non_watermarked_result]
        )
        metrics = self._compute_metrics(inputs, threshold=threshold)
        return self._filter_metrics(metrics)


class DynamicThresholdSuccessRateCalculator(BaseSuccessRateCalculator):
    """
        Dynamic thresholding for watermark detection metrics.

        ``rule='target_fpr'`` uses sklearn ROC + code-watermark ``get_tpr``
        (TPR at FPR ≤ target). ``rule='best'`` maximizes in-sample F1.
        Score/threshold TPR–FPR accounting (including ``reverse``) is delegated
        to :class:`FundamentalSuccessRateCalculator`.
    """

    def __init__(self, 
                 labels: List[str] = ['TPR', 'TNR', 'FPR', 'FNR', 'P', 'R', 'F1', 'ACC'], 
                 rule='best', 
                 target_fpr=None,
                 reverse=False) -> None:
        """
            Initialize the dynamic threshold success rate calculator.

            Parameters:
                labels (List[str]): The list of metric labels to include in the output.
                rule (str): The rule for determining the threshold. Choose from 'best' or 'target_fpr'.
                target_fpr (float): The target false positive rate to achieve.
                reverse (bool): Whether to reverse the sorting order of the detection results.
                                False: higher values are considered positive.
                                True: lower values are considered positive.
        """
        super().__init__(labels)
        self.rule = rule
        self.target_fpr = target_fpr
        self.reverse = reverse
        self._fund = FundamentalSuccessRateCalculator(labels=labels, reverse=reverse)
        
        # Validate rule configuration
        if self.rule not in ['best', 'target_fpr']:
            raise ConfigurationError(f"Invalid rule specified: {self.rule}. Choose from 'best' or 'target_fpr'.")

        # Validate target_fpr configuration based on the rule
        if self.rule == 'target_fpr':
            if self.target_fpr is None:
                raise ConfigurationError("target_fpr must be set when rule is 'target_fpr'.")
            if not isinstance(self.target_fpr, (float, int)) or not (0 <= self.target_fpr <= 1):
                raise ConfigurationError("target_fpr must be a float or int within the range [0, 1].")

    def _compute_metrics(self, inputs: List[DetectionResult], threshold: float) -> Dict[str, float]:
        """Delegate score+threshold metrics (incl. reverse) to Fundamental."""
        return self._fund._compute_metrics(inputs, threshold=threshold)

    def _find_best_threshold(self, inputs: List[DetectionResult]) -> float:
        """Find the best threshold that maximizes F1 (in-sample oracle)."""
        best_threshold = 0
        best_metrics = None
        for i in range(len(inputs) - 1):
            threshold = (inputs[i].detect_result + inputs[i + 1].detect_result) / 2
            metrics = self._compute_metrics(inputs, threshold)
            if best_metrics is None or metrics['F1'] > best_metrics['F1']:
                best_threshold = threshold
                best_metrics = metrics
        return best_threshold

    def _scores_for_roc(
        self, wm: List[float], unwm: List[float]
    ) -> Tuple[List[float], List[float]]:
        """Map to higher-is-positive scores for sklearn ROC."""
        if not self.reverse:
            return list(wm), list(unwm)
        return [-s for s in wm], [-s for s in unwm]

    def _find_threshold_by_fpr(self, wm: List[float], unwm: List[float]) -> float:
        """Threshold from ROC at FPR ≤ ``target_fpr`` (code-watermark ``get_tpr``)."""
        wm_roc, un_roc = self._scores_for_roc(wm, unwm)
        _auc, fpr, tpr, thresholds = get_roc_auc(un_roc, wm_roc)
        thr_pos = _threshold_at_target_fpr(fpr, thresholds, float(self.target_fpr))
        # Convert back to original score space when reverse.
        if self.reverse:
            if thr_pos == float("inf"):
                return float("-inf")
            return -float(thr_pos)
        return float(thr_pos)

    def _find_threshold(self, inputs: List[DetectionResult]) -> float:
        """Find the threshold based on the specified rule (``best`` only)."""
        sorted_inputs = sorted(inputs, key=lambda x: x.detect_result, reverse=self.reverse)
        return self._find_best_threshold(sorted_inputs)

    def calculate(self, watermarked_result: List[float], non_watermarked_result: List[float]) -> Dict[str, float]:
        """Calculate success rates based on provided results.

        Always includes ``threshold`` (the chosen cut) in the returned dict.
        For ``target_fpr``, also includes ``roc_auc`` (sklearn).
        """
        self._check_instance(watermarked_result + non_watermarked_result, float)

        inputs = (
            [DetectionResult(True, x) for x in watermarked_result]
            + [DetectionResult(False, x) for x in non_watermarked_result]
        )

        extra: Dict[str, float] = {}
        if self.rule == "target_fpr":
            wm_roc, un_roc = self._scores_for_roc(
                watermarked_result, non_watermarked_result
            )
            roc_auc, fpr, tpr, thresholds = get_roc_auc(un_roc, wm_roc)
            tpr_at = get_tpr(fpr, tpr, float(self.target_fpr))
            threshold = self._find_threshold_by_fpr(
                watermarked_result, non_watermarked_result
            )
            metrics = self._compute_metrics(inputs, threshold)
            # Prefer ROC TPR (code-watermark); keep FPR/ACC/F1 from the cut.
            metrics = dict(metrics)
            metrics["TPR"] = float(tpr_at)
            # Empirical FPR at the chosen cut should already be ≤ target; clamp report
            # to the ROC operating-point FPR for consistency with get_tpr.
            idx = None
            for i, f in enumerate(fpr):
                if f <= float(self.target_fpr):
                    idx = i
                else:
                    break
            if idx is not None:
                metrics["FPR"] = float(fpr[idx])
            extra["roc_auc"] = float(roc_auc)
        else:
            threshold = self._find_threshold(inputs)
            metrics = self._compute_metrics(inputs, threshold)

        out = self._filter_metrics(metrics)
        out["threshold"] = float(threshold)
        out.update(extra)
        return out
