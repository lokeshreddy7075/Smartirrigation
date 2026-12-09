"""Command-line benchmark and interactive demo for AquaMind Smart Irrigation AI Agent."""

import argparse
from pathlib import Path

from src.simulation import SimulationManager


def run_benchmark(hours: int = 72, weather_event: str | None = None, seed: int = 42) -> None:
    """Run a headless multi-hour simulation and print comparative AI vs Timer metrics."""
    model_path = Path(__file__).resolve().parent / "models" / "moisture_forecaster.joblib"
    sim = SimulationManager(model_path=model_path, seed=seed)

    print("=" * 72)
    print("  AquaMind - Smart Irrigation AI Agent (BTAM531 CIA-3)")
    print("=" * 72)
    metrics = sim.forecaster.metrics
    print(f"ML Forecaster : {metrics['algorithm']}")
    print(f"Validation    : R2 = {metrics['r2_score']} | MAE = {metrics['mae_pct']}% moisture/hr")
    print(f"Simulating    : {hours} hours across {len(sim.env.zones)} crop zones\n")

    if weather_event:
        sim.env.inject_weather_event(weather_event, duration_hours=min(24, hours))
        print(f"[Event Injected] Weather regime set to '{weather_event}'\n")

    # Step in 6-hour increments to display periodic summaries
    elapsed = 0
    while elapsed < hours:
        chunk = min(12, hours - elapsed)
        state = sim.step_hours(chunk)
        elapsed += chunk
        w = state["weather"]
        k = state["kpis"]
        print(
            f"[{state['clock']['formatted_time']}] Regime={w['regime']:8s} "
            f"Temp={w['air_temp_c']:4.1f}C RainProb={int(w['rain_forecast_prob']*100):2d}% | "
            f"AI Water={k['total_ai_water_liters']:8.1f}L vs Timer={k['total_baseline_water_liters']:8.1f}L "
            f"(Saved {k['water_saved_pct']:4.1f}%)"
        )

    final_state = sim.get_dashboard_state()
    k = final_state["kpis"]
    print("\n" + "-" * 72)
    print("FINAL PERFORMANCE SUMMARY (AI Agent vs Fixed-Schedule Timer)")
    print("-" * 72)
    print(f"Total AI Water Used       : {k['total_ai_water_liters']:.1f} L")
    print(f"Total Timer Water Used    : {k['total_baseline_water_liters']:.1f} L")
    print(f"Water Conserved           : {k['water_saved_liters']:.1f} L ({k['water_saved_pct']:.1f}%)")
    print(f"Avg Crop Health (AI)      : {k['avg_ai_health']:.1f}% (Stress hrs: {k['ai_stress_hours']})")
    print(f"Avg Crop Health (Timer)   : {k['avg_baseline_health']:.1f}% (Stress hrs: {k['baseline_stress_hours']})")
    print(f"Online Calibration Updates: {k['calibration_updates']}")
    print("-" * 72)

    print("\nLatest Zone Decisions & XAI Reasoning:")
    for z in final_state["zones"]:
        d = z["decision"]
        print(f"  * {z['name']} ({z['soil_type']}, {z['soil_moisture']}%): "
              f"{d['selected_label']} | Urgency={d['fuzzy_urgency']}/100 | "
              f"ML 6h={d['ml_projected_6h']}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AquaMind Smart Irrigation AI CLI Benchmark")
    parser.add_argument("--hours", type=int, default=72, help="Simulation duration in hours (default: 72)")
    parser.add_argument("--weather", type=str, default=None, choices=["normal", "heatwave", "monsoon", "drought"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(hours=args.hours, weather_event=args.weather, seed=args.seed)
