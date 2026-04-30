import asyncio
import pytest
from agents.carbon_accounting import CarbonAccountingAgent


def test_scope1_normal_operation():
    """20 m³/hr × 0.00204 = 0.0408 tCO₂e/hr — must be in range [0.035, 0.055]."""
    agent = CarbonAccountingAgent()
    result = agent.calculate_scope1(natural_gas_m3_hr=20.0)
    assert "scope1_tco2e_hr" in result
    assert 0.035 < result["scope1_tco2e_hr"] < 0.055, (
        f"Scope 1 out of expected range: {result['scope1_tco2e_hr']}"
    )
    assert result["factor_used"] == 0.00204


def test_scope2_temperature_correction():
    """Hot ambient (35°C) must produce more Scope 2 emissions than cool (15°C)."""
    agent = CarbonAccountingAgent()
    r_cool = agent.calculate_scope2(
        equipment_kwh=100, ambient_temp_c=15, chiller_cop=4.0
    )
    r_hot = agent.calculate_scope2(
        equipment_kwh=100, ambient_temp_c=35, chiller_cop=4.0
    )
    assert r_hot["scope2_tco2e_hr"] > r_cool["scope2_tco2e_hr"], (
        "Hot weather must produce higher Scope 2 due to HVAC correction"
    )
    # At 15°C: no HVAC adjustment (below 20°C baseline)
    assert r_cool["hvac_adjustment_kwh"] == 0.0


def test_high_alert_status():
    """0.12 tCO₂e/hr is ~48% above baseline of 0.081 → must be HIGH_ALERT."""
    agent = CarbonAccountingAgent()
    assessment = agent.assess_against_baseline(0.12)
    assert assessment["status"] == "HIGH_ALERT"
    assert assessment["deviation_pct"] > 15


def test_full_agent_run():
    """End-to-end async run with stressed sensors → valid result dict returned."""
    agent = CarbonAccountingAgent()
    state = {
        "sensor_snapshot": {
            "natural_gas_m3_hr": 25.0,
            "equipment_kwh": 130.0,
            "chiller_cop": 3.0,
        },
        "weather_context": {"ambient_temp_c": 32.0},
        "timestamp": "2026-01-01T12:00:00",
    }
    result = asyncio.run(agent.run(state))
    assert "total_tco2e_hr" in result
    assert "scope1" in result
    assert "scope2" in result
    assert result["scope1"]["scope1_tco2e_hr"] > 0
    assert result["scope2"]["scope2_tco2e_hr"] > 0
    assert result["status"] in ("NORMAL", "ELEVATED", "HIGH_ALERT")
    assert len(agent._audit_log) == 1
