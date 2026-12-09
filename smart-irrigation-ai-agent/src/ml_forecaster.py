"""Machine Learning forecaster predicting next-hour & 6-hour soil moisture dynamics."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.config import CROP_PROFILES, SOIL_PROFILES
from src.environment import SensorReading, compute_et0_mm_hr, step_soil_physics

FEATURE_NAMES: List[str] = [
    "soil_moisture",
    "air_temp_c",
    "humidity",
    "solar_radiation",
    "et0_mm_hr",
    "rain_forecast_prob",
    "expected_rain_mm",
    "kc",
    "retention_factor",
]


class MoistureForecaster:
    """Random Forest Regressor that predicts 1-hour passive moisture delta without irrigation."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path
        self.model: Optional[RandomForestRegressor] = None
        self.metrics: Dict[str, Any] = {}
        self.load_or_train()

    def load_or_train(self) -> None:
        """Load cached model from disk if available; otherwise generate agronomy data and train."""
        if self.model_path and self.model_path.exists():
            payload = joblib.load(self.model_path)
            self.model = payload["model"]
            self.metrics = payload["metrics"]
            return

        self.train()

    def _generate_training_dataset(self, n_samples: int = 2400, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
        """Generate synthetic soil-weather dataset grounded in FAO-56 water balance dynamics."""
        rng = np.random.default_rng(seed)
        crop_keys = list(CROP_PROFILES.keys())
        soil_keys = list(SOIL_PROFILES.keys())
        stage_keys = ["germination", "vegetative", "flowering", "fruiting"]

        features = []
        targets = []

        for _ in range(n_samples):
            crop_name = crop_keys[int(rng.integers(0, len(crop_keys)))]
            soil_name = soil_keys[int(rng.integers(0, len(soil_keys)))]
            stage = stage_keys[int(rng.integers(0, len(stage_keys)))]

            crop = CROP_PROFILES[crop_name]
            soil = SOIL_PROFILES[soil_name]
            kc = crop.kc_by_stage[stage]

            moisture = float(rng.uniform(15.0, 88.0))
            air_temp = float(rng.uniform(14.0, 44.0))
            humidity = float(rng.uniform(18.0, 96.0))
            solar = float(rng.choice([0.0, rng.uniform(80.0, 950.0)], p=[0.35, 0.65]))
            rain_prob = float(rng.uniform(0.0, 0.95))
            exp_rain = float(rain_prob * rng.uniform(1.0, 9.0)) if rain_prob > 0.5 else float(rain_prob * 1.5)
            et0 = compute_et0_mm_hr(air_temp, humidity, solar)

            # Expected rain realization (mean expected value + small noise)
            realized_rain = exp_rain * rain_prob
            noise = float(rng.normal(0.0, 0.12))

            next_m = step_soil_physics(
                moisture=moisture,
                air_temp_c=air_temp,
                humidity=humidity,
                solar_radiation=solar,
                rain_mm=realized_rain,
                irrigation_mm=0.0,
                crop_type=crop_name,
                growth_stage=stage,
                soil_type=soil_name,
                noise=noise,
            )
            delta_1h = next_m - moisture

            features.append([
                moisture,
                air_temp,
                humidity,
                solar,
                et0,
                rain_prob,
                exp_rain,
                kc,
                soil.retention_factor,
            ])
            targets.append(delta_1h)

        return np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64)

    def train(self) -> None:
        """Train the RandomForestRegressor and record validation R2 and MAE."""
        X, y = self._generate_training_dataset()
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestRegressor(
            n_estimators=64,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        importances = {
            name: round(float(imp), 4)
            for name, imp in zip(FEATURE_NAMES, model.feature_importances_)
        }
        sorted_importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

        self.model = model
        self.metrics = {
            "algorithm": "RandomForestRegressor (64 trees, depth=10)",
            "training_samples": int(len(X_train)),
            "validation_samples": int(len(X_val)),
            "r2_score": round(float(r2_score(y_val, preds)), 4),
            "mae_pct": round(float(mean_absolute_error(y_val, preds)), 4),
            "feature_importances": sorted_importances,
        }

        if self.model_path:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": self.model, "metrics": self.metrics}, self.model_path)

    def predict_delta_1h(self, reading: SensorReading, adaptive_bias: float = 0.0) -> float:
        """Predict 1-hour moisture change (%) if no irrigation is applied."""
        assert self.model is not None
        row = np.array([[
            reading.soil_moisture,
            reading.air_temp_c,
            reading.humidity,
            reading.solar_radiation,
            reading.et0_mm_hr,
            reading.rain_forecast_prob,
            reading.expected_rain_mm,
            reading.kc,
            reading.retention_factor,
        ]], dtype=np.float64)
        pred = float(self.model.predict(row)[0]) + adaptive_bias
        return round(pred, 3)

    def forecast_horizon(
        self,
        reading: SensorReading,
        horizon_hours: int = 6,
        adaptive_bias: float = 0.0,
    ) -> Dict[str, Any]:
        """Roll forward ML predictions over a multi-hour horizon assuming no irrigation."""
        delta_1h = self.predict_delta_1h(reading, adaptive_bias=adaptive_bias)
        # Mild diurnal attenuation for 6h cumulative projection
        projected_6h = reading.soil_moisture + delta_1h * horizon_hours * 0.88
        projected_6h = round(max(5.0, min(98.0, projected_6h)), 2)

        return {
            "predicted_delta_1h": delta_1h,
            "projected_moisture_6h": projected_6h,
            "depletion_risk": "HIGH" if projected_6h < reading.soil_moisture - 3.5 else (
                "MODERATE" if delta_1h < -0.2 else "LOW"
            ),
        }
