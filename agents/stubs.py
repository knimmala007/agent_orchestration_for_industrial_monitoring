from typing import Dict

class LoadForecastingStub:
    """Agent 1 stub — LSTM deferred to 295B"""
    async def run(self, state: Dict) -> Dict:
        history = state.get("_kwh_history", [])
        if len(history) >= 7:
            avg = sum(history[-7:]) / 7
        else:
            avg = state["sensor_snapshot"].get("equipment_kwh", 100.0)
        return {
            "forecast_24h_kwh": round(avg * 24, 2),
            "method": "7-day moving average stub"
        }

class EnergyOptimizerStub:
    """Agent 4 stub — PPO-RL deferred to 295B"""
    async def run(self, state: Dict) -> Dict:
        kwh = state["sensor_snapshot"].get("equipment_kwh", 100.0)
        if kwh > 130:
            return {
                "recommendation": "reduce_hvac_setpoint",
                "method": "rule-based MPC stub"
            }
        return {
            "recommendation": "maintain_current",
            "method": "rule-based MPC stub"
        }

class DemandResponseStub:
    """Agent 5 stub — OpenADR deferred to 295B"""
    async def run(self, state: Dict) -> Dict:
        return {
            "dr_event_active": False,
            "method": "mock OpenADR stub"
        }
