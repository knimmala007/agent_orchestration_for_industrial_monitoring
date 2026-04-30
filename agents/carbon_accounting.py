"""Phase 2 — Carbon Accounting Agent: Scope 1 & 2 emissions."""

from collections import deque
from datetime import datetime, timezone

# ── Constants ────────────────────────────────────────────────────────────────
GAS_EMISSION_FACTOR   = 2.204        # kg CO2 per m3 natural gas
CAMX_GRID_FACTOR      = 0.000212     # metric tons CO2 per kWh (CAMX)
BASELINE_EMISSIONS    = 50.0         # kg CO2/hr baseline threshold
TEMP_REF_C            = 20.0         # reference ambient temperature (°C)
TEMP_CORRECTION_COEFF = 0.005        # 0.5% efficiency loss per °C above ref
COP_NOMINAL           = 3.5          # nominal chiller COP
COP_PENALTY_FACTOR    = 0.08         # emissions penalty per unit COP drop

audit_log = deque(maxlen=1000)       # rolling audit log

# ── Scope 1 ──────────────────────────────────────────────────────────────────
def scope1_emissions(natural_gas_m3_hr: float) -> float:
    """Scope 1: direct CO2 from natural gas combustion (kg CO2/hr)."""
    if natural_gas_m3_hr < 0:
        raise ValueError("natural_gas_m3_hr must be non-negative")
    return natural_gas_m3_hr * GAS_EMISSION_FACTOR

# ── Scope 2 ──────────────────────────────────────────────────────────────────
def scope2_emissions(equipment_kwh: float) -> float:
    """Scope 2: indirect CO2 from purchased electricity (kg CO2/hr)."""
    if equipment_kwh < 0:
        raise ValueError("equipment_kwh must be non-negative")
    return equipment_kwh * CAMX_GRID_FACTOR * 1000   # convert metric tons → kg

# ── Temperature Correction ────────────────────────────────────────────────────
def temperature_correction(base_emissions: float, ambient_temp_c: float) -> float:
    """Apply efficiency penalty when ambient temp exceeds reference."""
    delta = max(0.0, ambient_temp_c - TEMP_REF_C)
    correction = 1.0 + TEMP_CORRECTION_COEFF * delta
    return base_emissions * correction

# ── COP Penalty ───────────────────────────────────────────────────────────────
def cop_penalty(base_emissions: float, chiller_cop: float) -> float:
    """Add emissions penalty for chiller COP degradation below nominal."""
    drop = max(0.0, COP_NOMINAL - chiller_cop)
    return base_emissions + (drop * COP_PENALTY_FACTOR * base_emissions)

# ── Total Emissions ───────────────────────────────────────────────────────────
def total_emissions(natural_gas_m3_hr: float, equipment_kwh: float,
                    ambient_temp_c: float = TEMP_REF_C,
                    chiller_cop: float = COP_NOMINAL) -> dict:
    """Compute total adjusted CO2 emissions and log the result."""
    s1 = scope1_emissions(natural_gas_m3_hr)
    s2 = scope2_emissions(equipment_kwh)
    base = s1 + s2
    temp_adjusted = temperature_correction(base, ambient_temp_c)
    final = cop_penalty(temp_adjusted, chiller_cop)
    alert = final > BASELINE_EMISSIONS

    record = {
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "scope1_kg":    round(s1, 4),
        "scope2_kg":    round(s2, 4),
        "total_kg":     round(final, 4),
        "alert":        alert,
    }
    audit_log.append(record)
    return record

# ── Audit Log ─────────────────────────────────────────────────────────────────
def get_audit_log() -> list:
    return list(audit_log)
