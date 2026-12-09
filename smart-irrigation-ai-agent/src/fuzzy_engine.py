"""Mamdani Fuzzy Inference System (FIS) for crop irrigation urgency scoring."""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from src.config import CropProfile


def _trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Trapezoidal membership function."""
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / max(1e-9, b - a)
    return (d - x) / max(1e-9, d - c)


def _trimf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if a < x < b:
        return (x - a) / max(1e-9, b - a)
    return (c - x) / max(1e-9, c - b)


@dataclass
class FuzzyEvaluation:
    """Result of fuzzy inference with membership degrees, fired rules, and defuzzified urgency."""

    urgency_score: float
    urgency_label: str
    moisture_memberships: Dict[str, float]
    evap_memberships: Dict[str, float]
    rain_memberships: Dict[str, float]
    fired_rules: List[Dict[str, Any]] if False else List[Dict[str, object]]


class FuzzyIrrigationEngine:
    """Evaluates irrigation urgency (0-100) using crop-normalized fuzzy linguistic variables."""

    # Universe of discourse for output urgency [0..100]
    _OUTPUT_UNIVERSE = np.linspace(0.0, 100.0, 101)

    def _fuzzify_moisture(self, moisture: float, crop: CropProfile) -> Dict[str, float]:
        """Normalize moisture against crop-specific wilting point and optimal range."""
        span = max(5.0, crop.optimal_max - crop.optimal_min)
        # Normalized index: 0 = wilting_point, 50 = optimal_min, 80 = optimal_max, 100 = field_capacity
        if moisture <= crop.wilting_point:
            norm = 0.0
        elif moisture <= crop.optimal_min:
            norm = 50.0 * (moisture - crop.wilting_point) / max(1.0, crop.optimal_min - crop.wilting_point)
        elif moisture <= crop.optimal_max:
            norm = 50.0 + 30.0 * (moisture - crop.optimal_min) / span
        else:
            norm = 80.0 + 20.0 * min(1.0, (moisture - crop.optimal_max) / max(2.0, crop.field_capacity - crop.optimal_max))

        return {
            "CRITICAL_DRY": round(_trapmf(norm, -10.0, 0.0, 15.0, 35.0), 3),
            "LOW": round(_trimf(norm, 20.0, 42.0, 58.0), 3),
            "OPTIMAL": round(_trapmf(norm, 48.0, 58.0, 78.0, 88.0), 3),
            "SURPLUS": round(_trapmf(norm, 78.0, 88.0, 100.0, 110.0), 3),
        }

    def _fuzzify_evap_demand(self, etc_mm_hr: float) -> Dict[str, float]:
        """Fuzzify crop evapotranspiration demand (mm/hr)."""
        return {
            "LOW": round(_trapmf(etc_mm_hr, -0.1, 0.0, 0.15, 0.35), 3),
            "MODERATE": round(_trimf(etc_mm_hr, 0.22, 0.45, 0.72), 3),
            "HIGH": round(_trapmf(etc_mm_hr, 0.55, 0.78, 1.4, 2.0), 3),
        }

    def _fuzzify_rain(self, rain_prob: float) -> Dict[str, float]:
        """Fuzzify meteorological rain probability [0..1]."""
        p = rain_prob * 100.0
        return {
            "UNLIKELY": round(_trapmf(p, -10.0, 0.0, 20.0, 45.0), 3),
            "POSSIBLE": round(_trimf(p, 30.0, 52.0, 72.0), 3),
            "LIKELY": round(_trapmf(p, 58.0, 75.0, 100.0, 110.0), 3),
        }

    def _output_membership(self, label: str, x: np.ndarray) -> np.ndarray:
        """Triangular/trapezoidal output membership curves over urgency [0..100]."""
        if label == "NONE":
            return np.array([_trapmf(float(v), -5.0, 0.0, 8.0, 22.0) for v in x])
        if label == "LOW":
            return np.array([_trimf(float(v), 12.0, 28.0, 45.0) for v in x])
        if label == "MEDIUM":
            return np.array([_trimf(float(v), 35.0, 54.0, 72.0) for v in x])
        if label == "HIGH":
            return np.array([_trimf(float(v), 62.0, 78.0, 92.0) for v in x])
        # CRITICAL
        return np.array([_trapmf(float(v), 82.0, 92.0, 100.0, 110.0) for v in x])

    def evaluate(
        self,
        moisture: float,
        crop: CropProfile,
        etc_mm_hr: float,
        rain_prob: float,
    ) -> FuzzyEvaluation:
        """Run Mamdani rule evaluation and centroid defuzzification."""
        m_deg = self._fuzzify_moisture(moisture, crop)
        e_deg = self._fuzzify_evap_demand(etc_mm_hr)
        r_deg = self._fuzzify_rain(rain_prob)

        # Rule base: (rule_name, antecedent_strength, consequent_label)
        rules = [
            ("R1: Critical moisture deficit -> CRITICAL urgency", m_deg["CRITICAL_DRY"], "CRITICAL"),
            ("R2: Low moisture + High ETc + Rain unlikely -> HIGH urgency", min(m_deg["LOW"], e_deg["HIGH"], r_deg["UNLIKELY"]), "HIGH"),
            ("R3: Low moisture + Moderate ETc + Rain unlikely -> MEDIUM urgency", min(m_deg["LOW"], e_deg["MODERATE"], r_deg["UNLIKELY"]), "MEDIUM"),
            ("R4: Low moisture + Low ETc + Rain unlikely -> LOW urgency", min(m_deg["LOW"], e_deg["LOW"], r_deg["UNLIKELY"]), "LOW"),
            ("R5: Low moisture + Rain possible -> LOW urgency (defer)", min(m_deg["LOW"], r_deg["POSSIBLE"]), "LOW"),
            ("R6: Low moisture + Rain likely -> NONE (rain harvesting)", min(m_deg["LOW"], r_deg["LIKELY"]), "NONE"),
            ("R7: Optimal moisture + High ETc + Rain unlikely -> LOW top-up", min(m_deg["OPTIMAL"], e_deg["HIGH"], r_deg["UNLIKELY"]), "LOW"),
            ("R8: Optimal moisture + Low/Mod ETc -> NONE", min(m_deg["OPTIMAL"], max(e_deg["LOW"], e_deg["MODERATE"])), "NONE"),
            ("R9: Surplus moisture -> NONE (prevent runoff)", m_deg["SURPLUS"], "NONE"),
        ]

        aggregated = np.zeros_like(self._OUTPUT_UNIVERSE)
        fired_rules: List[Dict[str, object]] = []

        for desc, strength, consequent in rules:
            if strength > 0.02:
                clipped = np.minimum(strength, self._output_membership(consequent, self._OUTPUT_UNIVERSE))
                aggregated = np.maximum(aggregated, clipped)
                fired_rules.append({
                    "rule": desc,
                    "strength": round(float(strength), 3),
                    "consequent": consequent,
                })

        total_area = float(np.sum(aggregated))
        if total_area <= 1e-6:
            urgency = 0.0
        else:
            urgency = float(np.sum(self._OUTPUT_UNIVERSE * aggregated) / total_area)

        urgency = round(max(0.0, min(100.0, urgency)), 2)

        if urgency >= 78:
            label = "CRITICAL"
        elif urgency >= 58:
            label = "HIGH"
        elif urgency >= 36:
            label = "MEDIUM"
        elif urgency >= 16:
            label = "LOW"
        else:
            label = "NONE"

        fired_rules.sort(key=lambda r: float(r["strength"]), reverse=True)

        return FuzzyEvaluation(
            urgency_score=urgency,
            urgency_label=label,
            moisture_memberships=m_deg,
            evap_memberships=e_deg,
            rain_memberships=r_deg,
            fired_rules=fired_rules[:5],
        )
