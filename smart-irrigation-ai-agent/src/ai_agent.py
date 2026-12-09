"""Hybrid Model-Based, Utility-Based & Learning Smart Irrigation AI Agent (AquaMind)."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from src.config import CROP_PROFILES, IRRIGATION_ACTIONS, SOIL_PROFILES
from src.environment import MM_TO_MOISTURE_PCT, SensorReading
from src.fuzzy_engine import FuzzyIrrigationEngine
from src.ml_forecaster import MoistureForecaster


@dataclass
class ActionUtilityBreakdown:
    """Multi-objective utility breakdown for a candidate irrigation action."""

    action_code: str
    action_label: str
    water_liters_per_sqm: float
    expected_moisture_1h: float
    total_utility: float
    moisture_score: float
    water_penalty: float
    energy_penalty: float
    heat_bonus: float
    fuzzy_alignment: float


@dataclass
class DecisionTrace:
    """Full Explainable AI (XAI) reasoning trace for a single zone decision."""

    zone_id: str
    zone_name: str
    crop_type: str
    growth_stage: str
    day: int
    hour: int
    selected_action: str
    selected_label: str
    water_liters_per_sqm: float
    fuzzy_urgency: float
    fuzzy_label: str
    ml_predicted_delta_1h: float
    ml_projected_6h: float
    depletion_risk: str
    adaptive_bias: float
    confidence: float
    reasoning_summary: str
    fired_rules: List[Dict[str, object]]
    utility_rankings: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SmartIrrigationAgent:
    """Intelligent AI Agent combining ML Forecasting, Fuzzy Inference, Utility Optimization & Online Learning."""

    def __init__(self, forecaster: MoistureForecaster) -> None:
        self.forecaster = forecaster
        self.fuzzy_engine = FuzzyIrrigationEngine()
        # Online adaptive learning state: tracks prediction error bias per zone
        self.zone_bias: Dict[str, float] = {}
        self.last_predictions: Dict[str, float] = {}
        self.learning_rate = 0.25
        self.calibration_updates = 0

    def reset_learning(self) -> None:
        """Reset online adaptive calibration state."""
        self.zone_bias.clear()
        self.last_predictions.clear()
        self.calibration_updates = 0

    def observe_outcome(self, zone_id: str, observed_moisture: float) -> float:
        """Learning step: update per-zone residual bias from actual vs predicted moisture."""
        if zone_id not in self.last_predictions:
            return 0.0
        predicted = self.last_predictions[zone_id]
        error = observed_moisture - predicted
        # Clamp extreme outliers (e.g., surprise rainstorm) so bias stays physically bounded
        clamped_err = max(-2.5, min(2.5, error))
        prev_bias = self.zone_bias.get(zone_id, 0.0)
        new_bias = round(max(-1.5, min(1.5, (1.0 - self.learning_rate) * prev_bias + self.learning_rate * clamped_err)), 4)
        self.zone_bias[zone_id] = new_bias
        self.calibration_updates += 1
        return new_bias

    def _score_action_utility(
        self,
        action_code: str,
        reading: SensorReading,
        ml_delta_1h: float,
        fuzzy_urgency: float,
    ) -> ActionUtilityBreakdown:
        """Evaluate expected multi-objective utility U(a | state, forecast, fuzzy_urgency)."""
        action = IRRIGATION_ACTIONS[action_code]
        crop = CROP_PROFILES[reading.crop_type]
        soil = SOIL_PROFILES[reading.soil_type]

        # Expected 1-hour moisture after applying this action
        irrig_gain_pct = action.water_liters_per_sqm * soil.infiltration_efficiency * MM_TO_MOISTURE_PCT
        expected_m = reading.soil_moisture + ml_delta_1h + irrig_gain_pct
        if expected_m > crop.field_capacity:
            expected_m -= (expected_m - crop.field_capacity) * soil.drainage_rate
        expected_m = round(max(5.0, min(98.0, expected_m)), 2)

        # Target sweet spot: slightly below midpoint of optimal range to preserve rain headroom
        target_m = crop.optimal_min + 0.42 * (crop.optimal_max - crop.optimal_min)

        # 1. Moisture health reward / penalty
        if expected_m < crop.wilting_point:
            deficit = crop.wilting_point - expected_m
            moisture_score = -45.0 - 3.5 * deficit
        elif expected_m < crop.optimal_min:
            deficit = crop.optimal_min - expected_m
            moisture_score = 45.0 - 2.4 * deficit
        elif expected_m <= crop.optimal_max:
            dist = abs(expected_m - target_m)
            moisture_score = 92.0 - 0.65 * dist
        elif expected_m <= crop.field_capacity:
            surplus = expected_m - crop.optimal_max
            moisture_score = 78.0 - 1.4 * surplus
        else:
            runoff = expected_m - crop.field_capacity
            moisture_score = 45.0 - 3.2 * runoff

        # 2. Water conservation penalty (amplified if rain is likely!)
        rain_multiplier = 1.0 + (1.6 * reading.rain_forecast_prob if reading.rain_forecast_prob >= 0.45 else 0.0)
        water_penalty = round(action.water_liters_per_sqm * 1.15 * rain_multiplier, 2)

        # 3. Pumping energy penalty
        energy_penalty = round(action.energy_cost_kwh * 12.0, 2)

        # 4. Heat stress mitigation bonus (rewards cooling mist during heatwaves)
        heat_bonus = 0.0
        if reading.air_temp_c > crop.heat_threshold_c and action.cooling_effect_c > 0:
            excess_heat = reading.air_temp_c - crop.heat_threshold_c
            heat_bonus = round(min(18.0, action.cooling_effect_c * (1.8 + 0.35 * excess_heat)), 2)

        # 5. Fuzzy urgency alignment (maps action water intensity to fuzzy urgency score)
        action_intensity = {
            "NONE": 5.0,
            "COOLING_MIST": 24.0,
            "LIGHT_DRIP": 38.0,
            "MODERATE_DRIP": 62.0,
            "DEEP_IRRIGATION": 88.0,
        }[action_code]
        fuzzy_alignment = round(14.0 - 0.22 * abs(fuzzy_urgency - action_intensity), 2)

        total_utility = round(
            moisture_score + heat_bonus + fuzzy_alignment - water_penalty - energy_penalty,
            2,
        )

        return ActionUtilityBreakdown(
            action_code=action_code,
            action_label=action.label,
            water_liters_per_sqm=action.water_liters_per_sqm,
            expected_moisture_1h=expected_m,
            total_utility=total_utility,
            moisture_score=round(moisture_score, 2),
            water_penalty=water_penalty,
            energy_penalty=energy_penalty,
            heat_bonus=heat_bonus,
            fuzzy_alignment=fuzzy_alignment,
        )

    def decide_for_zone(self, reading: SensorReading, record_prediction: bool = True) -> DecisionTrace:
        """Execute Sense -> Predict -> Fuzzify -> Optimize Utility -> Act cycle for one zone."""
        crop = CROP_PROFILES[reading.crop_type]
        bias = self.zone_bias.get(reading.zone_id, 0.0)

        # Step 1: Machine Learning Forecast
        forecast = self.forecaster.forecast_horizon(reading, horizon_hours=6, adaptive_bias=bias)
        ml_delta_1h = forecast["predicted_delta_1h"]
        etc_mm_hr = round(reading.et0_mm_hr * reading.kc, 4)

        # Step 2: Fuzzy Inference System
        fuzzy_eval = self.fuzzy_engine.evaluate(
            moisture=reading.soil_moisture,
            crop=crop,
            etc_mm_hr=etc_mm_hr,
            rain_prob=reading.rain_forecast_prob,
        )

        # Step 3: Utility-Based Action Selection
        evaluations = [
            self._score_action_utility(code, reading, ml_delta_1h, fuzzy_eval.urgency_score)
            for code in IRRIGATION_ACTIONS
        ]
        evaluations.sort(key=lambda e: e.total_utility, reverse=True)
        best = evaluations[0]

        if record_prediction:
            self.last_predictions[reading.zone_id] = best.expected_moisture_1h

        # Confidence margin between best and second-best action utility
        margin = best.total_utility - evaluations[1].total_utility if len(evaluations) > 1 else 10.0
        confidence = round(min(0.99, max(0.55, 0.62 + margin / 35.0)), 2)

        # Step 4: Generate Human-Readable XAI Reasoning Summary
        reasoning_parts = [
            f"Moisture is {reading.soil_moisture:.1f}% (optimal {crop.optimal_min:.0f}-{crop.optimal_max:.0f}%).",
            f"ML forecasts {ml_delta_1h:+.2f}%/hr drift (6h proj: {forecast['projected_moisture_6h']:.1f}%).",
            f"Fuzzy urgency = {fuzzy_eval.urgency_score:.1f}/100 ({fuzzy_eval.urgency_label}).",
        ]
        if reading.rain_forecast_prob >= 0.55:
            reasoning_parts.append(
                f"High rain probability ({int(reading.rain_forecast_prob * 100)}%, ~{reading.expected_rain_mm:.1f}mm) penalizes unnecessary pumping."
            )
        if reading.air_temp_c > crop.heat_threshold_c:
            reasoning_parts.append(
                f"Air temp {reading.air_temp_c:.1f}C exceeds {crop.name} heat threshold ({crop.heat_threshold_c:.0f}C)."
            )
        reasoning_parts.append(
            f"Selected '{best.action_label}' (Utility {best.total_utility:+.1f}, target {best.expected_moisture_1h:.1f}%)."
        )

        return DecisionTrace(
            zone_id=reading.zone_id,
            zone_name=reading.zone_name,
            crop_type=reading.crop_type,
            growth_stage=reading.growth_stage,
            day=reading.day,
            hour=reading.hour_of_day,
            selected_action=best.action_code,
            selected_label=best.action_label,
            water_liters_per_sqm=best.water_liters_per_sqm,
            fuzzy_urgency=fuzzy_eval.urgency_score,
            fuzzy_label=fuzzy_eval.urgency_label,
            ml_predicted_delta_1h=ml_delta_1h,
            ml_projected_6h=forecast["projected_moisture_6h"],
            depletion_risk=forecast["depletion_risk"],
            adaptive_bias=bias,
            confidence=confidence,
            reasoning_summary=" ".join(reasoning_parts),
            fired_rules=fuzzy_eval.fired_rules,
            utility_rankings=[asdict(e) for e in evaluations],
        )

    def decide_all(self, readings: List[SensorReading]) -> Dict[str, DecisionTrace]:
        """Make optimal irrigation decisions across all farm zones."""
        return {r.zone_id: self.decide_for_zone(r) for r in readings}
