"""Domain configuration: crop profiles, soil physics, action space, and PEAS specification."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class CropProfile:
    """Agronomic water parameters for a crop."""

    name: str
    wilting_point: float        # % moisture below which severe stress occurs
    optimal_min: float          # % target lower bound
    optimal_max: float          # % target upper bound
    field_capacity: float       # % moisture above which runoff/percolation loss occurs
    heat_threshold_c: float     # Air temp (C) above which heat stress increases
    kc_by_stage: Dict[str, float]


@dataclass(frozen=True)
class SoilProfile:
    """Soil water retention and drainage properties."""

    name: str
    retention_factor: float     # Higher = holds moisture longer against ET0
    drainage_rate: float        # Fraction of excess moisture above field capacity lost/hr
    infiltration_efficiency: float


@dataclass(frozen=True)
class IrrigationAction:
    """Discrete actuator command for a field zone."""

    code: str
    label: str
    water_liters_per_sqm: float
    energy_cost_kwh: float
    cooling_effect_c: float
    description: str


CROP_PROFILES: Dict[str, CropProfile] = {
    "Tomato": CropProfile(
        name="Tomato",
        wilting_point=24.0,
        optimal_min=45.0,
        optimal_max=68.0,
        field_capacity=78.0,
        heat_threshold_c=34.0,
        kc_by_stage={
            "germination": 0.60,
            "vegetative": 0.85,
            "flowering": 1.15,
            "fruiting": 1.05,
        },
    ),
    "Wheat": CropProfile(
        name="Wheat",
        wilting_point=20.0,
        optimal_min=38.0,
        optimal_max=60.0,
        field_capacity=72.0,
        heat_threshold_c=33.0,
        kc_by_stage={
            "germination": 0.45,
            "vegetative": 0.80,
            "flowering": 1.15,
            "fruiting": 0.70,
        },
    ),
    "Rice": CropProfile(
        name="Rice",
        wilting_point=35.0,
        optimal_min=62.0,
        optimal_max=85.0,
        field_capacity=92.0,
        heat_threshold_c=36.0,
        kc_by_stage={
            "germination": 1.05,
            "vegetative": 1.15,
            "flowering": 1.25,
            "fruiting": 0.95,
        },
    ),
    "Citrus": CropProfile(
        name="Citrus",
        wilting_point=22.0,
        optimal_min=40.0,
        optimal_max=64.0,
        field_capacity=75.0,
        heat_threshold_c=37.0,
        kc_by_stage={
            "germination": 0.55,
            "vegetative": 0.70,
            "flowering": 0.85,
            "fruiting": 0.80,
        },
    ),
}

SOIL_PROFILES: Dict[str, SoilProfile] = {
    "Loamy": SoilProfile(
        name="Loamy",
        retention_factor=1.00,
        drainage_rate=0.35,
        infiltration_efficiency=0.92,
    ),
    "Sandy": SoilProfile(
        name="Sandy",
        retention_factor=0.75,
        drainage_rate=0.60,
        infiltration_efficiency=0.96,
    ),
    "Clay": SoilProfile(
        name="Clay",
        retention_factor=1.22,
        drainage_rate=0.18,
        infiltration_efficiency=0.80,
    ),
}

IRRIGATION_ACTIONS: Dict[str, IrrigationAction] = {
    "NONE": IrrigationAction(
        code="NONE",
        label="Hold / No Irrigation",
        water_liters_per_sqm=0.0,
        energy_cost_kwh=0.0,
        cooling_effect_c=0.0,
        description="Conserve water; soil moisture is sufficient or rain is imminent.",
    ),
    "COOLING_MIST": IrrigationAction(
        code="COOLING_MIST",
        label="Canopy Cooling Mist",
        water_liters_per_sqm=2.5,
        energy_cost_kwh=0.12,
        cooling_effect_c=3.2,
        description="Short micro-mist pulse to reduce heat stress with minimal water.",
    ),
    "LIGHT_DRIP": IrrigationAction(
        code="LIGHT_DRIP",
        label="Light Drip Pulse",
        water_liters_per_sqm=4.5,
        energy_cost_kwh=0.18,
        cooling_effect_c=0.6,
        description="Precision low-volume drip to top up root-zone moisture.",
    ),
    "MODERATE_DRIP": IrrigationAction(
        code="MODERATE_DRIP",
        label="Moderate Drip Cycle",
        water_liters_per_sqm=9.5,
        energy_cost_kwh=0.35,
        cooling_effect_c=1.0,
        description="Balanced root-zone replenishment for active crop transpiration.",
    ),
    "DEEP_IRRIGATION": IrrigationAction(
        code="DEEP_IRRIGATION",
        label="Deep Root Soak",
        water_liters_per_sqm=16.5,
        energy_cost_kwh=0.62,
        cooling_effect_c=1.4,
        description="High-volume recovery cycle for severe moisture deficit.",
    ),
}

PEAS_SPEC = {
    "agent_name": "AquaMind Smart Irrigation AI Agent",
    "agent_type": "Hybrid Model-Based, Utility-Based & Learning Agent",
    "performance_measure": [
        "Maintain root-zone soil moisture within crop-specific optimal range",
        "Minimize total irrigation water consumption (liters/m2) & pumping energy (kWh)",
        "Prevent crop wilting, heat stress, and over-saturation runoff",
        "Maximize rain-harvesting efficiency by deferring irrigation before rainfall",
    ],
    "environment": [
        "Partially Observable, Stochastic, Sequential, Dynamic, Continuous multi-zone farm",
        "Diurnal temperature, solar radiation, humidity, rainfall, and soil drainage physics",
    ],
    "actuators": [
        "Zone solenoid drip valves (NONE, LIGHT_DRIP, MODERATE_DRIP, DEEP_IRRIGATION)",
        "Overhead micro-mister (COOLING_MIST) for heatwave mitigation",
    ],
    "sensors": [
        "Capacitive root-zone soil moisture probe (%)",
        "Air & soil temperature sensors (C), relative humidity (%)",
        "Solar irradiance / ET0 estimator (W/m2) & meteorological rain forecast (0-100%)",
    ],
}
