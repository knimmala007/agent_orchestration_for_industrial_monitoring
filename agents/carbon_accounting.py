import asyncio
from typing import Dict, Any, List

# ── Emission factors (EPA 40 CFR Part 98, 2024) ── LOCKED, DO NOT CHANGE ──
EMISSION_FACTORS = {
    "natural_gas_tco2e_per_m3": 0.00204,  # Scope 1 — volumetric m³/hr
    "grid_electricity_camx": 0.000212,  # Scope 2 — CA CAMX static factor
    "grid_electricity_us_avg": 0.000386,  # Scope 2 — national fallback
}

HVAC_TEMP_CORRECTION = {
    "baseline_temp_c": 20.0,  # no HVAC adjustment at 20°C
    "kwh_per_degree_c": 2.5,  # +2.5 kWh per °C above baseline
}

BASELINE_EMISSION_RATES = {
    "scope1_tco2e_hr": 0.042,
    "scope2_tco2e_hr": 0.039,
    "total_tco2e_hr": 0.081,
}


class CarbonAccountingAgent:
    def __init__(self, grid_region: str = "CAMX"):
        self.grid_region = grid_region
        self.electricity_factor = (
            EMISSION_FACTORS["grid_electricity_camx"]
            if grid_region == "CAMX"
            else EMISSION_FACTORS["grid_electricity_us_avg"]
        )
        self._audit_log: List[Dict] = []

    # ── Scope 1 ───────────────────────────────────────────────────────────────
    def calculate_scope1(self, natural_gas_m3_hr: float) -> Dict[str, float]:
        """Direct combustion of natural gas in process burners."""
        co2e = natural_gas_m3_hr * EMISSION_FACTORS["natural_gas_tco2e_per_m3"]
        return {
            "scope1_tco2e_hr": round(co2e, 6),
            "source": "natural_gas_combustion",
            "input_m3_hr": natural_gas_m3_hr,
            "factor_used": EMISSION_FACTORS["natural_gas_tco2e_per_m3"],
        }

    # ── Scope 2 ───────────────────────────────────────────────────────────────
    def calculate_scope2(
        self,
        equipment_kwh: float,
        ambient_temp_c: float,
        chiller_cop: float,
    ) -> Dict[str, float]:
        """
        Purchased electricity, adjusted for:
        - Ambient temperature HVAC load correction
        - Chiller COP degradation penalty
        """
        # HVAC correction: +2.5 kWh per °C above 20°C
        temp_delta = max(0.0, ambient_temp_c - HVAC_TEMP_CORRECTION["baseline_temp_c"])
        hvac_extra_kwh = temp_delta * HVAC_TEMP_CORRECTION["kwh_per_degree_c"]

        # COP penalty: degraded chiller draws more electricity for same output
        baseline_cop = 4.0
        cop_penalty_kwh = (
            equipment_kwh * max(0.0, (baseline_cop / max(chiller_cop, 0.1)) - 1) * 0.2
        )

        total_kwh = equipment_kwh + hvac_extra_kwh + cop_penalty_kwh
        co2e = total_kwh * self.electricity_factor

        return {
            "scope2_tco2e_hr": round(co2e, 6),
            "base_kwh": equipment_kwh,
            "hvac_adjustment_kwh": round(hvac_extra_kwh, 3),
            "cop_penalty_kwh": round(cop_penalty_kwh, 3),
            "total_electricity_kwh": round(total_kwh, 3),
            "grid_region": self.grid_region,
            "factor_used": self.electricity_factor,
        }

    # ── Baseline assessment ───────────────────────────────────────────────────
    def assess_against_baseline(self, total_tco2e_hr: float) -> Dict[str, Any]:
        """Compare current rate to baseline → NORMAL / ELEVATED / HIGH_ALERT."""
        baseline = BASELINE_EMISSION_RATES["total_tco2e_hr"]
        deviation_pct = ((total_tco2e_hr - baseline) / baseline) * 100
        if deviation_pct < 5:
            status = "NORMAL"
        elif deviation_pct < 15:
            status = "ELEVATED"
        else:
            status = "HIGH_ALERT"
        return {
            "status": status,
            "deviation_pct": round(deviation_pct, 2),
            "baseline_tco2e_hr": baseline,
        }

    # ── Main entry point (called by LangGraph agent_router) ──────────────────
    async def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        sensors = state["sensor_snapshot"]
        weather = state["weather_context"]

        scope1 = self.calculate_scope1(
            natural_gas_m3_hr=sensors.get("natural_gas_m3_hr", 20.0)
        )
        scope2 = self.calculate_scope2(
            equipment_kwh=sensors.get("equipment_kwh", 100.0),
            ambient_temp_c=weather.get("ambient_temp_c", 20.0),
            chiller_cop=sensors.get("chiller_cop", 4.0),
        )

        total_tco2e_hr = scope1["scope1_tco2e_hr"] + scope2["scope2_tco2e_hr"]
        assessment = self.assess_against_baseline(total_tco2e_hr)

        result = {
            "agent": "carbon_accounting",
            "timestamp": state["timestamp"],
            "scope1": scope1,
            "scope2": scope2,
            "total_tco2e_hr": round(total_tco2e_hr, 6),
            "total_co2_kg_hr": round(total_tco2e_hr * 1000, 3),
            "projected_daily_tco2e": round(total_tco2e_hr * 24, 4),
            "baseline_tco2e_hr": BASELINE_EMISSION_RATES["total_tco2e_hr"],
            **assessment,
        }

        # Rolling 24-hour audit log (1440 entries at 1-min resolution)
        self._audit_log.append(result)
        if len(self._audit_log) > 1440:
            self._audit_log.pop(0)

        return result

    # ── 24-hour audit summary (used by FastAPI /audit_log in Phase 5) ─────────
    def get_audit_summary(self) -> Dict[str, Any]:
        if not self._audit_log:
            return {}
        n = len(self._audit_log)
        avg_rate = sum(e["total_tco2e_hr"] for e in self._audit_log) / n
        hours_covered = n / 60
        total_s1 = sum(e["scope1"]["scope1_tco2e_hr"] for e in self._audit_log)
        total_all = sum(e["total_tco2e_hr"] for e in self._audit_log)
        return {
            "hours_covered": round(hours_covered, 2),
            "avg_tco2e_hr": round(avg_rate, 6),
            "total_tco2e_accumulated": round(avg_rate * hours_covered, 4),
            "scope1_fraction": round(total_s1 / total_all, 3) if total_all else 0,
            "alert_count": sum(
                1 for e in self._audit_log if e["status"] == "HIGH_ALERT"
            ),
        }
