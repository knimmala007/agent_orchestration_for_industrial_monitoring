import pytest
from agents.carbon_accounting import (
    scope1_emissions, scope2_emissions,
    temperature_correction, cop_penalty, total_emissions
)

def test_scope1_basic():
    assert scope1_emissions(10) == pytest.approx(22.04)

def test_scope1_zero():
    assert scope1_emissions(0) == 0.0

def test_scope1_negative():
    with pytest.raises(ValueError):
        scope1_emissions(-1)

def test_scope2_basic():
    assert scope2_emissions(100) == pytest.approx(21.2)

def test_scope2_zero():
    assert scope2_emissions(0) == 0.0

def test_temp_correction_no_penalty():
    assert temperature_correction(100.0, 20.0) == pytest.approx(100.0)

def test_temp_correction_above_ref():
    result = temperature_correction(100.0, 30.0)
    assert result == pytest.approx(105.0)

def test_cop_penalty_nominal():
    assert cop_penalty(100.0, 3.5) == pytest.approx(100.0)

def test_cop_penalty_degraded():
    result = cop_penalty(100.0, 2.5)
    assert result > 100.0

def test_total_emissions_returns_dict():
    result = total_emissions(10, 100, 25.0, 3.0)
    assert "scope1_kg" in result
    assert "scope2_kg" in result
    assert "total_kg" in result
    assert "alert" in result

def test_total_emissions_alert_triggered():
    result = total_emissions(20, 500, 35.0, 2.0)
    assert result["alert"] is True
