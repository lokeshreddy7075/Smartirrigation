"""Agricultural multi-zone environment simulator with FAO-56 inspired soil-water physics."""

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Dict, List, Optional

from src.config import CROP_PROFILES, IRRIGATION_ACTIONS, SOIL_PROFILES

MM_TO_MOISTURE_PCT = 1.15


@dataclass
class SensorReading:
    """Observation perceived by the AI agent for a single zone at one timestep."""

    zone_id: str
    zone_name: str
    crop_type: str
    growth_stage: str
    soil_type: str
    hour_of_day: int
    day: int
    soil_moisture: float
    soil_temp_c: float
    air_temp_c: float
    humidity: float
    solar_radiation: float
    et0_mm_hr: float
    rain_forecast_prob: float
    expected_rain_mm: float
    kc: float
    retention_factor: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ZoneState:
    """Mutable physical state of one irrigated farm zone and its fixed-timer baseline twin."""

    zone_id: str
    name: str
    area_sqm: float
    crop_type: str
    growth_stage: str
    soil_type: str
    soil_moisture: float
    soil_temp_c: float
    crop_health: float = 98.0
    total_water_liters: float = 0.0
    total_energy_kwh: float = 0.0
    stress_hours: int = 0
    last_action: str = "NONE"
    # Baseline fixed-schedule twin (irrigates every morning at 06:00 & evening at 18:00)
    baseline_moisture: float = 55.0
    baseline_health: float = 98.0
    baseline_water_liters: float = 0.0
    baseline_stress_hours: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)


def compute_et0_mm_hr(air_temp_c: float, humidity: float, solar_radiation: float) -> float:
    """Estimate hourly reference evapotranspiration (mm/hr) from weather variables."""
    temp_term = max(0.0, (air_temp_c - 5.0) * 0.018)
    vpd_factor = max(0.15, (100.0 - humidity) / 100.0)
    rad_term = max(0.0, solar_radiation / 900.0) * 0.42
    et0 = (temp_term * vpd_factor) + rad_term
    return round(max(0.02, min(1.25, et0)), 4)


def step_soil_physics(
    moisture: float,
    air_temp_c: float,
    humidity: float,
    solar_radiation: float,
    rain_mm: float,
    irrigation_mm: float,
    crop_type: str,
    growth_stage: str,
    soil_type: str,
    noise: float = 0.0,
) -> float:
    """Compute next-hour soil moisture (%) using water balance physics."""
    crop = CROP_PROFILES[crop_type]
    soil = SOIL_PROFILES[soil_type]
    kc = crop.kc_by_stage[growth_stage]

    et0 = compute_et0_mm_hr(air_temp_c, humidity, solar_radiation)
    etc_mm = et0 * kc
    evap_loss_pct = (etc_mm / soil.retention_factor) * MM_TO_MOISTURE_PCT

    effective_rain_pct = rain_mm * 0.90 * MM_TO_MOISTURE_PCT
    effective_irrig_pct = irrigation_mm * soil.infiltration_efficiency * MM_TO_MOISTURE_PCT

    next_m = moisture + effective_rain_pct + effective_irrig_pct - evap_loss_pct + noise

    # Percolation / runoff loss above field capacity
    if next_m > crop.field_capacity:
        excess = next_m - crop.field_capacity
        next_m -= excess * soil.drainage_rate

    return round(max(5.0, min(98.0, next_m)), 2)


class FarmEnvironment:
    """Stochastic multi-zone agricultural environment with weather dynamics."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)
        self.step_count = 0
        self.hour_of_day = 6
        self.day = 1
        self.weather_regime = "normal"  # normal | heatwave | monsoon | drought
        self.regime_hours_remaining = 0

        # Current global weather state
        self.air_temp_c = 27.0
        self.humidity = 56.0
        self.solar_radiation = 320.0
        self.rain_forecast_prob = 0.12
        self.expected_rain_mm = 0.0
        self.actual_rain_mm = 0.0

        self.zones: Dict[str, ZoneState] = self._build_default_zones()
        self._update_weather(initial=True)

    def _build_default_zones(self) -> Dict[str, ZoneState]:
        defaults = [
            ZoneState(
                zone_id="zone_a",
                name="North Plot - Tomatoes",
                area_sqm=250.0,
                crop_type="Tomato",
                growth_stage="flowering",
                soil_type="Loamy",
                soil_moisture=43.5,
                soil_temp_c=24.8,
                baseline_moisture=43.5,
            ),
            ZoneState(
                zone_id="zone_b",
                name="East Ridge - Wheat",
                area_sqm=400.0,
                crop_type="Wheat",
                growth_stage="vegetative",
                soil_type="Sandy",
                soil_moisture=36.0,
                soil_temp_c=25.2,
                baseline_moisture=36.0,
            ),
            ZoneState(
                zone_id="zone_c",
                name="South Basin - Rice",
                area_sqm=350.0,
                crop_type="Rice",
                growth_stage="flowering",
                soil_type="Clay",
                soil_moisture=66.0,
                soil_temp_c=23.9,
                baseline_moisture=66.0,
            ),
            ZoneState(
                zone_id="zone_d",
                name="West Orchard - Citrus",
                area_sqm=300.0,
                crop_type="Citrus",
                growth_stage="fruiting",
                soil_type="Loamy",
                soil_moisture=52.0,
                soil_temp_c=24.2,
                baseline_moisture=52.0,
            ),
        ]
        return {z.zone_id: z for z in defaults}

    def inject_weather_event(self, regime: str, duration_hours: int = 12) -> None:
        """Inject a meteorological event (heatwave, monsoon, drought, normal)."""
        valid = {"normal", "heatwave", "monsoon", "drought"}
        if regime not in valid:
            raise ValueError(f"Unsupported weather regime '{regime}'. Must be one of {valid}.")
        self.weather_regime = regime
        self.regime_hours_remaining = duration_hours
        self._update_weather(initial=True)

    def _update_weather(self, initial: bool = False) -> None:
        """Advance diurnal temperature, solar irradiance, humidity, and rain forecast."""
        if not initial and self.regime_hours_remaining > 0:
            self.regime_hours_remaining -= 1
            if self.regime_hours_remaining == 0:
                self.weather_regime = "normal"

        # Diurnal phase peaks around 14:00, lowest around 03:00
        phase = (self.hour_of_day - 8) * (2.0 * math.pi / 24.0)
        diurnal = math.sin(phase)

        base_temp = 27.5
        temp_amp = 6.5
        base_hum = 56.0
        rain_bias = 0.14

        if self.weather_regime == "heatwave":
            base_temp = 35.5
            temp_amp = 6.0
            base_hum = 30.0
            rain_bias = 0.03
        elif self.weather_regime == "monsoon":
            base_temp = 25.0
            temp_amp = 3.5
            base_hum = 84.0
            rain_bias = 0.78
        elif self.weather_regime == "drought":
            base_temp = 31.5
            temp_amp = 7.0
            base_hum = 34.0
            rain_bias = 0.02

        self.air_temp_c = round(base_temp + temp_amp * diurnal + self.rng.uniform(-0.8, 0.8), 1)
        self.humidity = round(max(18.0, min(97.0, base_hum - 14.0 * diurnal + self.rng.uniform(-3.0, 3.0))), 1)

        if 6 <= self.hour_of_day <= 18:
            solar_peak = 880.0 if self.weather_regime != "monsoon" else 340.0
            solar_wave = math.sin((self.hour_of_day - 6) * math.pi / 12.0)
            self.solar_radiation = round(max(30.0, solar_peak * solar_wave + self.rng.uniform(-35.0, 35.0)), 1)
        else:
            self.solar_radiation = 0.0

        self.rain_forecast_prob = round(
            max(0.01, min(0.96, rain_bias + (0.12 if self.humidity > 72 else -0.04) + self.rng.uniform(-0.06, 0.08))),
            2,
        )
        if self.rain_forecast_prob >= 0.55:
            self.expected_rain_mm = round(self.rain_forecast_prob * (9.5 if self.weather_regime == "monsoon" else 5.5), 1)
        else:
            self.expected_rain_mm = round(self.rain_forecast_prob * 1.6, 1)

    def get_sensor_readings(self) -> List[SensorReading]:
        """Collect current sensor observations for every zone."""
        readings: List[SensorReading] = []
        et0 = compute_et0_mm_hr(self.air_temp_c, self.humidity, self.solar_radiation)
        for z in self.zones.values():
            crop = CROP_PROFILES[z.crop_type]
            soil = SOIL_PROFILES[z.soil_type]
            kc = crop.kc_by_stage[z.growth_stage]
            readings.append(
                SensorReading(
                    zone_id=z.zone_id,
                    zone_name=z.name,
                    crop_type=z.crop_type,
                    growth_stage=z.growth_stage,
                    soil_type=z.soil_type,
                    hour_of_day=self.hour_of_day,
                    day=self.day,
                    soil_moisture=z.soil_moisture,
                    soil_temp_c=z.soil_temp_c,
                    air_temp_c=self.air_temp_c,
                    humidity=self.humidity,
                    solar_radiation=self.solar_radiation,
                    et0_mm_hr=et0,
                    rain_forecast_prob=self.rain_forecast_prob,
                    expected_rain_mm=self.expected_rain_mm,
                    kc=kc,
                    retention_factor=soil.retention_factor,
                )
            )
        return readings

    def _evaluate_crop_health(self, current_health: float, moisture: float, air_temp: float, crop_type: str, cooling: float) -> tuple[float, int]:
        """Update crop health index (0-100) and return whether this hour was stressed."""
        crop = CROP_PROFILES[crop_type]
        stressed = 0
        delta = 0.25  # natural recovery when in optimal zone

        if moisture < crop.wilting_point:
            delta = -2.4
            stressed = 1
        elif moisture < crop.optimal_min:
            deficit_ratio = (crop.optimal_min - moisture) / max(1.0, crop.optimal_min - crop.wilting_point)
            delta = -0.8 * deficit_ratio
            if deficit_ratio > 0.45:
                stressed = 1
        elif moisture > crop.field_capacity + 4.0:
            # Root hypoxia / over-watering stress
            delta = -0.9
            stressed = 1

        effective_temp = air_temp - cooling
        if effective_temp > crop.heat_threshold_c:
            delta -= 0.7
            stressed = 1

        updated = round(max(10.0, min(100.0, current_health + delta)), 2)
        return updated, stressed

    def _baseline_timer_action(self, zone: ZoneState) -> str:
        """Conventional fixed-schedule timer baseline (irrigates at 06:00 and 18:00 regardless of weather)."""
        if self.hour_of_day in (6, 18):
            return "MODERATE_DRIP"
        return "NONE"

    def step(self, agent_actions: Dict[str, str]) -> Dict[str, Any]:
        """Advance simulation by 1 hour, applying AI agent actions and baseline twin actions."""
        # Sample stochastic actual rainfall from forecast probability
        if self.rng.random() < self.rain_forecast_prob:
            rain_scale = self.rng.uniform(0.65, 1.35)
            self.actual_rain_mm = round(max(0.5, self.expected_rain_mm * rain_scale), 2)
        else:
            self.actual_rain_mm = 0.0

        zone_outcomes: Dict[str, Dict[str, Any]] = {}
        for zone_id, zone in self.zones.items():
            action_code = agent_actions.get(zone_id, "NONE")
            action = IRRIGATION_ACTIONS[action_code]
            irrig_mm = action.water_liters_per_sqm  # 1 L/m2 == 1 mm depth

            noise = self.rng.uniform(-0.25, 0.25)
            new_moisture = step_soil_physics(
                moisture=zone.soil_moisture,
                air_temp_c=self.air_temp_c,
                humidity=self.humidity,
                solar_radiation=self.solar_radiation,
                rain_mm=self.actual_rain_mm,
                irrigation_mm=irrig_mm,
                crop_type=zone.crop_type,
                growth_stage=zone.growth_stage,
                soil_type=zone.soil_type,
                noise=noise,
            )

            # Soil temp slowly tracks air temp minus evaporative cooling
            target_soil_temp = self.air_temp_c - 2.2 - action.cooling_effect_c * 0.6
            zone.soil_temp_c = round(zone.soil_temp_c * 0.72 + target_soil_temp * 0.28, 1)
            zone.soil_moisture = new_moisture
            zone.last_action = action_code
            zone.total_water_liters = round(zone.total_water_liters + irrig_mm * zone.area_sqm, 1)
            zone.total_energy_kwh = round(zone.total_energy_kwh + action.energy_cost_kwh * (zone.area_sqm / 100.0), 3)

            zone.crop_health, stressed = self._evaluate_crop_health(
                zone.crop_health, new_moisture, self.air_temp_c, zone.crop_type, action.cooling_effect_c
            )
            zone.stress_hours += stressed

            # Advance baseline fixed-timer twin on identical weather
            base_code = self._baseline_timer_action(zone)
            base_action = IRRIGATION_ACTIONS[base_code]
            base_moisture = step_soil_physics(
                moisture=zone.baseline_moisture,
                air_temp_c=self.air_temp_c,
                humidity=self.humidity,
                solar_radiation=self.solar_radiation,
                rain_mm=self.actual_rain_mm,
                irrigation_mm=base_action.water_liters_per_sqm,
                crop_type=zone.crop_type,
                growth_stage=zone.growth_stage,
                soil_type=zone.soil_type,
                noise=noise,
            )
            zone.baseline_moisture = base_moisture
            zone.baseline_water_liters = round(
                zone.baseline_water_liters + base_action.water_liters_per_sqm * zone.area_sqm, 1
            )
            zone.baseline_health, base_stressed = self._evaluate_crop_health(
                zone.baseline_health, base_moisture, self.air_temp_c, zone.crop_type, base_action.cooling_effect_c
            )
            zone.baseline_stress_hours += base_stressed

            zone.history.append(
                {
                    "step": self.step_count + 1,
                    "day": self.day,
                    "hour": self.hour_of_day,
                    "ai_moisture": zone.soil_moisture,
                    "baseline_moisture": zone.baseline_moisture,
                    "ai_action": action_code,
                    "rain_mm": self.actual_rain_mm,
                    "air_temp_c": self.air_temp_c,
                    "ai_water_cum": zone.total_water_liters,
                    "baseline_water_cum": zone.baseline_water_liters,
                }
            )
            if len(zone.history) > 120:
                zone.history = zone.history[-120:]

            zone_outcomes[zone_id] = {
                "observed_moisture": new_moisture,
                "rain_mm": self.actual_rain_mm,
                "action_applied": action_code,
                "crop_health": zone.crop_health,
            }

        # Advance simulation clock
        self.step_count += 1
        self.hour_of_day = (self.hour_of_day + 1) % 24
        if self.hour_of_day == 0:
            self.day += 1
        self._update_weather()

        return {
            "step": self.step_count,
            "day": self.day,
            "hour": self.hour_of_day,
            "actual_rain_mm": self.actual_rain_mm,
            "weather_regime": self.weather_regime,
            "zone_outcomes": zone_outcomes,
        }
