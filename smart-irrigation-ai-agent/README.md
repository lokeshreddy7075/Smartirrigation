# AquaMind AI — Smart Irrigation Intelligent AI Agent

**Course:** BTAM531 – Artificial Intelligence (CIA-3: Design and Development of an Intelligent AI Agent)  
**Domain:** Precision Agriculture & Autonomous Water Resource Management  

AquaMind AI is a Python-based **Hybrid Intelligent AI Agent** (Model-Based + Utility-Based + Fuzzy Logic + Online Learning) that autonomously manages irrigation across heterogeneous crop zones. It perceives live soil and meteorological sensor streams, forecasts root-zone moisture depletion using a trained **Random Forest Regressor**, evaluates irrigation urgency via a **Mamdani Fuzzy Inference System**, and selects the optimal valve/mister action by maximizing a **multi-objective utility function**.

---

## Key AI Capabilities

1. **PEAS-Grounded Agent Architecture** ([src/config.py](src/config.py)): Explicitly models Performance measures, stochastic Environment dynamics, Actuators (`NONE`, `COOLING_MIST`, `LIGHT_DRIP`, `MODERATE_DRIP`, `DEEP_IRRIGATION`), and multi-modal Sensors.
2. **Machine Learning Moisture Forecaster** ([src/ml_forecaster.py](src/ml_forecaster.py)): Trains a `scikit-learn` `RandomForestRegressor` on FAO-56 inspired evapotranspiration and soil infiltration data to forecast 1-hour and 6-hour moisture trajectories.
3. **Mamdani Fuzzy Inference Engine** ([src/fuzzy_engine.py](src/fuzzy_engine.py)): Fuzzifies crop-normalized soil moisture, evapotranspiration demand ($ET_c$), and rainfall probability, firing interpretable fuzzy rules and computing centroid-defuzzified urgency scores (`0–100`).
4. **Multi-Objective Utility Optimizer & Online Learning** ([src/ai_agent.py](src/ai_agent.py)): Balances crop health preservation, water conservation (with rain-harvesting deferral), pumping energy cost, and heatwave canopy cooling. Includes an exponential moving average (EMA) residual error learning loop that calibrates predictions per zone.
5. **Interactive Web Dashboard & Explainable AI (XAI)** ([app.py](app.py)): Flask dashboard with live multi-zone controls, weather event injection (`heatwave`, `monsoon`, `drought`), AI vs. Fixed-Schedule Timer comparison charts, and a custom What-If sensor playground.

---

## Project Structure

```text
smart-irrigation-ai-agent/
├── app.py                  # Flask web server & REST API
├── run.py                  # Unified launcher (Web UI or CLI benchmark)
├── cli.py                  # Headless 72-hour simulation benchmark
├── requirements.txt        # Python dependencies
├── REPORT.md               # Formal BTAM531 CIA-3 academic project report
├── src/
│   ├── config.py           # Crop profiles, soil physics, action space, PEAS spec
│   ├── environment.py      # Multi-zone FAO-56 agricultural simulator + timer twin
│   ├── ml_forecaster.py    # RandomForest soil moisture depletion predictor
│   ├── fuzzy_engine.py     # Mamdani fuzzy inference & centroid defuzzification
│   ├── ai_agent.py         # Hybrid utility-based & learning AI agent
│   └── simulation.py       # Closed-loop Sense-Think-Act-Learn orchestrator
├── templates/index.html    # Dashboard UI
├── static/                 # CSS & JavaScript (SVG trajectory charts, XAI panel)
├── tests/test_agent.py     # Unit & API integration test suite
└── screenshots/            # Application screenshots for CIA-3 submission
```

---

## Installation & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Application
```bash
python run.py
```
Then open **http://127.0.0.1:5000** in your browser.

### 3. Run the CLI Benchmark (72-Hour Simulation)
```bash
python run.py --cli --hours 72
python run.py --cli --hours 48 --weather heatwave
```

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## Publishing to GitHub

To push this local repository to your GitHub account for CIA-3 submission:
```bash
git remote add origin https://github.com/<your-username>/smart-irrigation-ai-agent.git
git branch -M main
git push -u origin main
```
