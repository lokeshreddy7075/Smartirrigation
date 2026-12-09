"""Unit and integration tests for AquaMind Smart Irrigation AI Agent."""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from src.ai_agent import SmartIrrigationAgent
from src.config import CROP_PROFILES
from src.environment import SensorReading, compute_et0_mm_hr, step_soil_physics
from src.fuzzy_engine import FuzzyIrrigationEngine
from src.ml_forecaster import MoistureForecaster
from src.simulation import SimulationManager


class TestSmartIrrigationAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.forecaster = MoistureForecaster(model_path=None)
        cls.agent = SmartIrrigationAgent(cls.forecaster)
        cls.fuzzy = FuzzyIrrigationEngine()

    def test_ml_forecaster_accuracy(self) -> None:
        self.assertGreater(self.forecaster.metrics["r2_score"], 0.85)
        self.assertLess(self.forecaster.metrics["mae_pct"], 0.65)

    def test_et0_and_soil_physics(self) -> None:
        et0_hot = compute_et0_mm_hr(38.0, 25.0, 820.0)
        et0_cool = compute_et0_mm_hr(18.0, 85.0, 50.0)
        self.assertGreater(et0_hot, et0_cool)

        m_after_irrig = step_soil_physics(40.0, 28.0, 50.0, 400.0, 0.0, 10.0, "Tomato", "flowering", "Loamy")
        m_no_irrig = step_soil_physics(40.0, 28.0, 50.0, 400.0, 0.0, 0.0, "Tomato", "flowering", "Loamy")
        self.assertGreater(m_after_irrig, m_no_irrig)

    def test_fuzzy_engine_urgency_ordering(self) -> None:
        crop = CROP_PROFILES["Tomato"]
        dry_eval = self.fuzzy.evaluate(moisture=22.0, crop=crop, etc_mm_hr=0.75, rain_prob=0.05)
        rainy_eval = self.fuzzy.evaluate(moisture=43.0, crop=crop, etc_mm_hr=0.20, rain_prob=0.88)
        surplus_eval = self.fuzzy.evaluate(moisture=74.0, crop=crop, etc_mm_hr=0.35, rain_prob=0.10)

        self.assertGreaterEqual(dry_eval.urgency_score, 75.0)
        self.assertLess(rainy_eval.urgency_score, 25.0)
        self.assertLess(surplus_eval.urgency_score, 15.0)

    def test_agent_rain_avoidance_and_drought_response(self) -> None:
        # Scenario 1: Slightly low moisture, but 90% rain probability -> agent should defer pumping
        rain_reading = SensorReading(
            zone_id="z_rain",
            zone_name="Test Rain",
            crop_type="Tomato",
            growth_stage="flowering",
            soil_type="Loamy",
            hour_of_day=14,
            day=1,
            soil_moisture=43.0,
            soil_temp_c=23.0,
            air_temp_c=24.0,
            humidity=85.0,
            solar_radiation=250.0,
            et0_mm_hr=0.20,
            rain_forecast_prob=0.90,
            expected_rain_mm=8.5,
            kc=1.15,
            retention_factor=1.0,
        )
        rain_decision = self.agent.decide_for_zone(rain_reading, record_prediction=False)
        self.assertEqual(rain_decision.selected_action, "NONE")

        # Scenario 2: Severe drought deficit -> agent must irrigate deeply
        drought_reading = SensorReading(
            zone_id="z_dry",
            zone_name="Test Drought",
            crop_type="Tomato",
            growth_stage="flowering",
            soil_type="Sandy",
            hour_of_day=13,
            day=1,
            soil_moisture=23.0,
            soil_temp_c=34.0,
            air_temp_c=36.0,
            humidity=24.0,
            solar_radiation=840.0,
            et0_mm_hr=0.80,
            rain_forecast_prob=0.02,
            expected_rain_mm=0.0,
            kc=1.15,
            retention_factor=0.75,
        )
        dry_decision = self.agent.decide_for_zone(drought_reading, record_prediction=False)
        self.assertIn(dry_decision.selected_action, {"MODERATE_DRIP", "DEEP_IRRIGATION"})

    def test_online_learning_bias_update(self) -> None:
        agent = SmartIrrigationAgent(self.forecaster)
        agent.last_predictions["zone_a"] = 48.0
        bias = agent.observe_outcome("zone_a", observed_moisture=46.0)
        self.assertLess(bias, 0.0)
        self.assertEqual(agent.calibration_updates, 1)

    def test_closed_loop_simulation_saves_water(self) -> None:
        sim = SimulationManager(model_path=None, seed=42)
        state = sim.step_hours(72)
        kpis = state["kpis"]
        self.assertGreater(kpis["water_saved_pct"], 15.0)
        self.assertGreaterEqual(kpis["avg_ai_health"], 90.0)
        self.assertEqual(state["clock"]["step"], 72)

    def test_flask_api_endpoints(self) -> None:
        app = create_app(seed=42)
        client = app.test_client()

        r_index = client.get("/")
        self.assertEqual(r_index.status_code, 200)

        r_state = client.get("/api/state")
        self.assertEqual(r_state.status_code, 200)
        self.assertIn("zones", r_state.get_json())

        r_step = client.post("/api/step", json={"hours": 6})
        self.assertEqual(r_step.status_code, 200)
        self.assertEqual(r_step.get_json()["clock"]["step"], 6)

        r_weather = client.post("/api/weather", json={"regime": "heatwave", "duration_hours": 8})
        self.assertEqual(r_weather.status_code, 200)
        self.assertEqual(r_weather.get_json()["weather"]["regime"], "heatwave")

        r_eval = client.post("/api/evaluate", json={
            "crop_type": "Wheat",
            "growth_stage": "vegetative",
            "soil_type": "Sandy",
            "soil_moisture": 26.0,
            "air_temp_c": 35.0,
            "humidity": 30.0,
            "solar_radiation": 780.0,
            "rain_forecast_prob": 0.05,
        })
        self.assertEqual(r_eval.status_code, 200)
        self.assertIn("selected_action", r_eval.get_json()["decision"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
