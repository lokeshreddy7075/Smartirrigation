"""Simulation manager orchestrating the Environment, ML Forecaster, and AI Agent."""

from pathlib import Path
from typing import Any, Dict, List

from src.ai_agent import DecisionTrace, SmartIrrigationAgent
from src.config import CROP_PROFILES, PEAS_SPEC
from src.environment import FarmEnvironment, SensorReading, compute_et0_mm_hr
from src.ml_forecaster import MoistureForecaster


class SimulationManager:
    """Coordinates closed-loop Sense-Think-Act-Learn cycles and telemetry for UI/CLI."""

    def __init__(self, model_path: Path | None = None, seed: int = 42) -> None:
        self.seed = seed
        self.env = FarmEnvironment(seed=seed)
        self.forecaster = MoistureForecaster(model_path=model_path)
        self.agent = SmartIrrigationAgent(self.forecaster)
        self.decision_log: List[Dict[str, Any]] = []
        self.latest_decisions: Dict[str, DecisionTrace] = {}
        # Run initial perception/decision preview without advancing clock
        self._refresh_initial_decisions()

    def _refresh_initial_decisions(self) -> None:
        readings = self.env.get_sensor_readings()
        self.latest_decisions = {
            r.zone_id: self.agent.decide_for_zone(r, record_prediction=False)
            for r in readings
        }

    def reset(self, seed: int | None = None) -> Dict[str, Any]:
        """Reset farm environment and online learning state."""
        self.env = FarmEnvironment(seed=seed or self.seed)
        self.agent.reset_learning()
        self.decision_log.clear()
        self._refresh_initial_decisions()
        return self.get_dashboard_state()

    def step_hours(self, hours: int = 1) -> Dict[str, Any]:
        """Execute N hourly Sense-Think-Act-Learn cycles."""
        hours = max(1, min(168, int(hours)))
        last_step_info: Dict[str, Any] = {}

        for _ in range(hours):
            readings = self.env.get_sensor_readings()
            decisions = self.agent.decide_all(readings)
            self.latest_decisions = decisions

            actions = {zid: trace.selected_action for zid, trace in decisions.items()}
            last_step_info = self.env.step(actions)

            # Online learning feedback: compare predicted moisture vs observed moisture
            for zid, outcome in last_step_info["zone_outcomes"].items():
                self.agent.observe_outcome(zid, outcome["observed_moisture"])

            # Append compact explainability records to log
            for zid, trace in decisions.items():
                self.decision_log.append({
                    "step": last_step_info["step"],
                    "day": trace.day,
                    "hour": trace.hour,
                    "zone_id": zid,
                    "zone_name": trace.zone_name,
                    "action": trace.selected_action,
                    "action_label": trace.selected_label,
                    "water_l_sqm": trace.water_liters_per_sqm,
                    "fuzzy_urgency": trace.fuzzy_urgency,
                    "ml_delta_1h": trace.ml_predicted_delta_1h,
                    "rain_mm": last_step_info["actual_rain_mm"],
                    "reasoning": trace.reasoning_summary,
                })

        if len(self.decision_log) > 200:
            self.decision_log = self.decision_log[-200:]

        return self.get_dashboard_state()

    def evaluate_custom_scenario(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a user-specified What-If sensor reading without mutating the live farm."""
        crop_type = str(payload.get("crop_type", "Tomato"))
        growth_stage = str(payload.get("growth_stage", "flowering"))
        soil_type = str(payload.get("soil_type", "Loamy"))
        moisture = float(payload.get("soil_moisture", 38.0))
        air_temp = float(payload.get("air_temp_c", 31.0))
        humidity = float(payload.get("humidity", 45.0))
        solar = float(payload.get("solar_radiation", 650.0))
        rain_prob = float(payload.get("rain_forecast_prob", 0.15))

        from src.config import SOIL_PROFILES
        crop = CROP_PROFILES[crop_type]
        soil = SOIL_PROFILES[soil_type]
        et0 = compute_et0_mm_hr(air_temp, humidity, solar)
        exp_rain = round(rain_prob * (7.5 if rain_prob >= 0.55 else 1.5), 1)

        reading = SensorReading(
            zone_id="what_if",
            zone_name="Custom What-If Scenario",
            crop_type=crop_type,
            growth_stage=growth_stage,
            soil_type=soil_type,
            hour_of_day=13,
            day=1,
            soil_moisture=moisture,
            soil_temp_c=round(air_temp - 2.0, 1),
            air_temp_c=air_temp,
            humidity=humidity,
            solar_radiation=solar,
            et0_mm_hr=et0,
            rain_forecast_prob=rain_prob,
            expected_rain_mm=exp_rain,
            kc=crop.kc_by_stage[growth_stage],
            retention_factor=soil.retention_factor,
        )
        trace = self.agent.decide_for_zone(reading, record_prediction=False)
        return {
            "reading": reading.to_dict(),
            "decision": trace.to_dict(),
            "crop_bounds": {
                "wilting_point": crop.wilting_point,
                "optimal_min": crop.optimal_min,
                "optimal_max": crop.optimal_max,
                "field_capacity": crop.field_capacity,
            },
        }

    def get_dashboard_state(self) -> Dict[str, Any]:
        """Serialize complete farm telemetry, AI decisions, and benchmark savings."""
        zones_payload: List[Dict[str, Any]] = []
        total_ai_water = 0.0
        total_base_water = 0.0
        total_energy = 0.0
        ai_health_sum = 0.0
        base_health_sum = 0.0
        ai_stress_sum = 0
        base_stress_sum = 0

        for zid, z in self.env.zones.items():
            crop = CROP_PROFILES[z.crop_type]
            decision = self.latest_decisions.get(zid)
            total_ai_water += z.total_water_liters
            total_base_water += z.baseline_water_liters
            total_energy += z.total_energy_kwh
            ai_health_sum += z.crop_health
            base_health_sum += z.baseline_health
            ai_stress_sum += z.stress_hours
            base_stress_sum += z.baseline_stress_hours

            zones_payload.append({
                "zone_id": z.zone_id,
                "name": z.name,
                "area_sqm": z.area_sqm,
                "crop_type": z.crop_type,
                "growth_stage": z.growth_stage,
                "soil_type": z.soil_type,
                "soil_moisture": z.soil_moisture,
                "soil_temp_c": z.soil_temp_c,
                "crop_health": z.crop_health,
                "total_water_liters": z.total_water_liters,
                "total_energy_kwh": z.total_energy_kwh,
                "stress_hours": z.stress_hours,
                "last_action": z.last_action,
                "baseline_moisture": z.baseline_moisture,
                "baseline_health": z.baseline_health,
                "baseline_water_liters": z.baseline_water_liters,
                "baseline_stress_hours": z.baseline_stress_hours,
                "crop_bounds": {
                    "wilting_point": crop.wilting_point,
                    "optimal_min": crop.optimal_min,
                    "optimal_max": crop.optimal_max,
                    "field_capacity": crop.field_capacity,
                    "heat_threshold_c": crop.heat_threshold_c,
                },
                "decision": decision.to_dict() if decision else None,
                "history": z.history[-48:],
            })

        n_zones = max(1, len(self.env.zones))
        water_saved_liters = round(max(0.0, total_base_water - total_ai_water), 1)
        water_saved_pct = round((water_saved_liters / total_base_water) * 100.0, 1) if total_base_water > 0 else 0.0

        return {
            "peas": PEAS_SPEC,
            "ml_metrics": self.forecaster.metrics,
            "clock": {
                "step": self.env.step_count,
                "day": self.env.day,
                "hour_of_day": self.env.hour_of_day,
                "formatted_time": f"Day {self.env.day} · {self.env.hour_of_day:02d}:00",
            },
            "weather": {
                "regime": self.env.weather_regime,
                "regime_hours_remaining": self.env.regime_hours_remaining,
                "air_temp_c": self.env.air_temp_c,
                "humidity": self.env.humidity,
                "solar_radiation": self.env.solar_radiation,
                "et0_mm_hr": compute_et0_mm_hr(self.env.air_temp_c, self.env.humidity, self.env.solar_radiation),
                "rain_forecast_prob": self.env.rain_forecast_prob,
                "expected_rain_mm": self.env.expected_rain_mm,
                "actual_rain_mm": self.env.actual_rain_mm,
            },
            "kpis": {
                "total_ai_water_liters": round(total_ai_water, 1),
                "total_baseline_water_liters": round(total_base_water, 1),
                "water_saved_liters": water_saved_liters,
                "water_saved_pct": water_saved_pct,
                "total_energy_kwh": round(total_energy, 2),
                "avg_ai_health": round(ai_health_sum / n_zones, 1),
                "avg_baseline_health": round(base_health_sum / n_zones, 1),
                "ai_stress_hours": ai_stress_sum,
                "baseline_stress_hours": base_stress_sum,
                "calibration_updates": self.agent.calibration_updates,
            },
            "zones": zones_payload,
            "decision_log": list(reversed(self.decision_log[-30:])),
        }
