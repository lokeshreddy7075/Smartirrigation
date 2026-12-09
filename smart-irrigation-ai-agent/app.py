"""Flask web application and REST API for AquaMind Smart Irrigation AI Agent."""

from pathlib import Path
from flask import Flask, jsonify, render_template, request

from src.config import CROP_PROFILES, SOIL_PROFILES
from src.simulation import SimulationManager

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "moisture_forecaster.joblib"


def create_app(seed: int = 42) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    sim = SimulationManager(model_path=MODEL_PATH, seed=seed)

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            crops=list(CROP_PROFILES.keys()),
            soils=list(SOIL_PROFILES.keys()),
            stages=["germination", "vegetative", "flowering", "fruiting"],
        )

    @app.route("/api/state", methods=["GET"])
    def get_state():
        return jsonify(sim.get_dashboard_state())

    @app.route("/api/step", methods=["POST"])
    def step_simulation():
        data = request.get_json(silent=True) or {}
        hours = int(data.get("hours", 1))
        return jsonify(sim.step_hours(hours=hours))

    @app.route("/api/weather", methods=["POST"])
    def inject_weather():
        data = request.get_json(silent=True) or {}
        regime = str(data.get("regime", "normal"))
        duration = int(data.get("duration_hours", 12))
        try:
            sim.env.inject_weather_event(regime=regime, duration_hours=duration)
            sim._refresh_initial_decisions()
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(sim.get_dashboard_state())

    @app.route("/api/evaluate", methods=["POST"])
    def evaluate_custom():
        data = request.get_json(silent=True) or {}
        try:
            result = sim.evaluate_custom_scenario(data)
        except (KeyError, ValueError, TypeError) as exc:
            return jsonify({"error": f"Invalid scenario input: {exc}"}), 400
        return jsonify(result)

    @app.route("/api/reset", methods=["POST"])
    def reset_simulation():
        data = request.get_json(silent=True) or {}
        seed_val = data.get("seed")
        return jsonify(sim.reset(seed=int(seed_val) if seed_val is not None else None))

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
