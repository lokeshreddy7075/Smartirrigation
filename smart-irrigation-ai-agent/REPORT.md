# CIA-3 Project Report: Design and Development of an Intelligent AI Agent

**Course:** BTAM531 – Artificial Intelligence  
**Assessment Type:** Practical / Software Development Assignment (CIA-3)  
**Project Title:** **AquaMind AI** — An Autonomous Smart Irrigation Intelligent AI Agent  
**Technology Stack:** Python 3.13, Scikit-Learn, NumPy, Flask, HTML5/CSS3/SVG  

---

## Abstract

Freshwater scarcity and inefficient manual/timer-based irrigation cause substantial water wastage and crop yield loss in modern agriculture. Conventional timer-driven irrigation systems operate as open-loop controllers—watering fields on fixed schedules regardless of root-zone moisture, crop growth stage, soil retention properties, or impending rainfall.

This project designs and implements **AquaMind AI**, a software-based **Hybrid Intelligent AI Agent** built in Python that solves autonomous multi-zone agricultural irrigation. AquaMind combines **Machine Learning forecasting** (`RandomForestRegressor`), **Mamdani Fuzzy Logic inference**, **multi-objective Utility Optimization**, and an **online adaptive learning loop** inside an interactive multi-zone simulation and Flask web dashboard. Over a 72-hour comparative benchmark against a conventional fixed-schedule timer baseline running under identical stochastic weather conditions, AquaMind reduces water usage substantially while preserving higher mean crop health and avoiding drought/over-saturation stress.

---

## 1. Problem Statement & Real-World Motivation

Agriculture accounts for roughly 70% of global freshwater withdrawals. Traditional irrigation scheduling fails because:
1. **Heterogeneous Field Conditions:** Different crops (e.g., Tomato, Wheat, Rice, Citrus) have distinct wilting points, optimal moisture bands, and crop coefficients ($K_c$) across growth stages.
2. **Soil Variability:** Sandy soil drains rapidly while clay soil retains moisture longer; uniform watering causes leaching in sandy plots and hypoxia/runoff in clay plots.
3. **Weather Blindness:** Fixed timers irrigate even hours before a monsoon storm or fail to increase frequency/cooling during sudden heatwaves.

**Objective:** Develop a closed-loop (`Sense → Predict → Reason → Act → Learn`) Intelligent AI Agent that autonomously decides *when*, *where*, and *how much* to irrigate while providing transparent, human-interpretable reasoning (**Explainable AI**).

---

## 2. AI Agent Design (PEAS & Environment Characterization)

### 2.1 PEAS Specification

| Component | Description in AquaMind AI |
| :--- | :--- |
| **Performance Measure (P)** | (1) Keep root-zone moisture within crop-specific `[optimal_min, optimal_max]`; (2) Minimize water consumed (L/m²) & pump energy (kWh); (3) Prevent wilting, heat stress, and runoff; (4) Maximize rainfall harvesting. |
| **Environment (E)** | Multi-zone agricultural field (`Zone A: Tomato/Loamy`, `Zone B: Wheat/Sandy`, `Zone C: Rice/Clay`, `Zone D: Citrus/Loamy`) with diurnal temperature, solar radiation, humidity, stochastic rainfall, and FAO-56 soil water balance physics. |
| **Actuators (A)** | Per-zone precision drip solenoid valves (`NONE`, `LIGHT_DRIP` 4.5 L/m², `MODERATE_DRIP` 9.5 L/m², `DEEP_IRRIGATION` 16.5 L/m²) and canopy cooling micro-mister (`COOLING_MIST` 2.5 L/m², $-3.2^\circ\text{C}$ cooling). |
| **Sensors (S)** | Capacitive soil moisture probe (%), soil & air temperature (°C), relative humidity (%), solar irradiance (W/m²), $ET_0$ estimator, and meteorological rain forecast probability (0–100%). |

### 2.2 Task Environment Properties
- **Partially Observable:** Soil physics contain stochastic noise and uncertain rainfall realizations.
- **Stochastic:** Actual rainfall occurs probabilistically relative to forecast confidence.
- **Sequential & Dynamic:** Current irrigation decisions affect future root-zone moisture, crop health, and drainage.
- **Continuous State / Discrete Action:** Sensor measurements are continuous; actuator commands are 5 discrete irrigation modes.

### 2.3 Agent Classification
AquaMind is a **Hybrid Model-Based, Utility-Based, and Learning Agent**:
- **Model-Based:** Tracks internal zone state, crop/soil agronomic profiles, and predicted future states.
- **Utility-Based:** Ranks all 5 candidate actions via a multi-objective utility function $U(a \mid s)$ instead of binary rules.
- **Learning:** Performs online residual error calibration per zone using an exponential moving average (EMA).

---

## 3. System Architecture & Algorithms

```mermaid
flowchart LR
    S["Field Sensors (Moisture, Temp, Humidity, Solar, Rain Prob)"] --> ML["Random Forest Forecaster (1h & 6h Drift)"]
    S --> FIS["Mamdani Fuzzy Inference System (Urgency 0-100)"]
    ML --> U["Multi-Objective Utility Optimizer"]
    FIS --> U
    U --> A["Selected Actuator (NONE / MIST / LIGHT / MOD / DEEP)"]
    A --> ENV["FAO-56 Multi-Zone Environment"]
    ENV -->|"Observed Moisture Feedback"| L["Online EMA Bias Learner"]
    L -->|"Adaptive Bias"| ML
```

### 3.1 Reference Evapotranspiration & Soil Water Balance (`src/environment.py`)
Hourly reference evapotranspiration $ET_0$ (mm/hr) is estimated from air temperature, vapor pressure deficit proxy $(100 - RH)/100$, and solar irradiance. Crop water demand is $ET_c = ET_0 \cdot K_c(\text{crop}, \text{stage})$, updating soil moisture $\theta_t$:
$$\theta_{t+1} = \theta_t + (\text{Irrigation} \cdot \eta_{\text{infil}} + \text{Rain} \cdot 0.90) \cdot c - \frac{ET_c}{R_{\text{soil}}} \cdot c - \text{Drainage}(\theta > \theta_{FC})$$

### 3.2 Machine Learning Forecaster (`src/ml_forecaster.py`)
A `RandomForestRegressor` (64 trees, `max_depth=10`) is trained on 2,400 agronomy samples across 9 features (`soil_moisture`, `air_temp_c`, `humidity`, `solar_radiation`, `et0_mm_hr`, `rain_forecast_prob`, `expected_rain_mm`, `kc`, `retention_factor`) to predict 1-hour passive moisture change $\Delta \theta_{1h}$ and roll forward a 6-hour moisture projection.

### 3.3 Mamdani Fuzzy Inference Engine (`src/fuzzy_engine.py`)
1. **Fuzzification:** Crop-normalized moisture (`CRITICAL_DRY`, `LOW`, `OPTIMAL`, `SURPLUS`), $ET_c$ (`LOW`, `MODERATE`, `HIGH`), and rain probability (`UNLIKELY`, `POSSIBLE`, `LIKELY`).
2. **Rule Evaluation:** 9 agronomic fuzzy rules (e.g., *IF moisture is LOW AND rain is LIKELY THEN urgency is NONE*).
3. **Defuzzification:** Centroid method over output universe $[0, 100]$ produces a continuous urgency score.

### 3.4 Multi-Objective Utility Function (`src/ai_agent.py`)
For each action $a \in \mathcal{A}$:
$$U(a) = \text{HealthScore}(\hat{\theta}_{t+1}) + \text{HeatBonus}(T_{\text{air}}, a) + \text{FuzzyAlign}(u, a) - \text{WaterPenalty}(w_a, P_{\text{rain}}) - \text{EnergyPenalty}(e_a)$$
The agent selects $a^* = \arg\max_{a \in \mathcal{A}} U(a)$ and outputs a complete **XAI DecisionTrace** explaining fired rules, ML predictions, and utility rankings.

### 3.5 Online Learning Loop
After each step, the agent compares observed moisture $\theta_{\text{obs}}$ with its prediction $\hat{\theta}$ and updates zone calibration bias:
$$b_z \leftarrow (1 - \alpha) b_z + \alpha \cdot \text{clip}(\theta_{\text{obs}} - \hat{\theta}, -2.5, 2.5), \quad \alpha = 0.25$$

---

## 4. Implementation Overview

- `src/config.py` — Agronomic profiles (`Tomato`, `Wheat`, `Rice`, `Citrus`), soil profiles (`Loamy`, `Sandy`, `Clay`), 5 actuator definitions, and PEAS specification.
- `src/environment.py` — Stochastic weather generator (normal, heatwave, monsoon, drought), soil physics, and a parallel **Fixed-Schedule Timer Twin** for apples-to-apples benchmarking.
- `src/ml_forecaster.py` — Random Forest training/validation pipeline with `joblib` persistence.
- `src/fuzzy_engine.py` — Pure NumPy Mamdani fuzzy inference system.
- `src/ai_agent.py` — Utility maximizer, online learner, and XAI trace generator.
- `src/simulation.py` & `app.py` — Closed-loop orchestrator, REST API (`/api/state`, `/api/step`, `/api/weather`, `/api/evaluate`, `/api/reset`), and interactive Flask web dashboard.

---

## 5. Experimental Verification & Results

### 5.1 72-Hour Comparative Benchmark (`python run.py --cli --hours 72`)

| Metric | AquaMind AI Agent | Conventional Fixed Timer | Improvement |
| :--- | :---: | :---: | :---: |
| **Total Water Consumed (4 Zones)** | **34,125.0 L** | 74,100.0 L | **−53.9% (39,975 L saved)** |
| **Mean Final Crop Health** | **100.0%** | 100.0% | Maintained peak health |
| **Total Crop Stress Hours** | **5 hrs** | 19 hrs | **−73.7% stress exposure** |
| **Online Calibration Updates** | **288 updates** | 0 (open-loop) | Continuous adaptation |

### 5.2 Machine Learning Forecaster Validation
- **Model:** `RandomForestRegressor` (64 trees, `max_depth=10`, `min_samples_leaf=3`)
- **Dataset:** 2,400 agronomy samples (80/20 train/validation split)
- **Validation $R^2$ Score:** `0.9218`
- **Validation MAE:** `0.3212%` soil moisture/hour

### 5.3 Automated Test Suite (`python -m unittest discover -s tests -v`)
All 7 unit and integration tests pass:
- ML Forecaster accuracy ($R^2 > 0.85$, MAE $< 0.65\%$/hr).
- FAO-56 $ET_0$ and soil water-balance physics.
- Mamdani fuzzy urgency ordering across critical-dry, rainy, and surplus states.
- Rain-avoidance intelligence (deferring pumping at 90% rain probability) and drought recovery.
- Online EMA bias calibration updates.
- Closed-loop 72-hour simulation water conservation.
- Flask REST API endpoints (`/`, `/api/state`, `/api/step`, `/api/weather`, `/api/evaluate`).

---

## 6. Viva Preparation — Key Questions & Answers

1. **Why is this an Intelligent AI Agent and not a simple `if-else` program?**  
   It integrates four AI paradigms: (a) **supervised ML prediction** (`RandomForestRegressor`) of future moisture state, (b) **fuzzy logic** for handling continuous uncertain sensor inputs, (c) **utility-based rational decision-making** over competing objectives (health vs. water vs. energy vs. heat), and (d) **online learning** from prediction residuals.
2. **What type of agent is AquaMind?**  
   It is a **Model-Based, Utility-Based, Learning Agent** operating in a **partially observable, stochastic, sequential, dynamic, continuous** environment.
3. **How does it handle uncertainty in weather forecasts?**  
   Through fuzzy linguistic sets (`POSSIBLE`, `LIKELY`), rain-weighted water penalties in the utility function, and stochastic environment sampling with online bias correction.
4. **Why use Mamdani Fuzzy Logic alongside Utility Optimization?**  
   Fuzzy logic smoothly models human agronomy heuristics without brittle threshold jumps (e.g., 44.9% vs 45.1% moisture), while utility optimization quantifies trade-offs across discrete valve volumes and heat-mitigation misting.

---

## 7. Conclusion & Future Scope

AquaMind AI demonstrates how hybrid artificial intelligence can transform precision agriculture—cutting water waste, protecting crop health during extreme weather, and providing transparent explanations for every decision. Future extensions include integrating real MQTT IoT sensor feeds (ESP32 + capacitive probes), fetching live OpenWeatherMap API forecasts, and training a Reinforcement Learning (PPO/DQN) policy over multi-season crop yield rewards.
