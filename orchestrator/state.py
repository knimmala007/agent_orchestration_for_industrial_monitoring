from typing import TypedDict, Optional, List, Dict

class IndustrialState(TypedDict):
    sensor_snapshot: Dict[str, float]
    weather_context: Dict[str, float]
    timestamp: str
    carbon_result: Optional[Dict]
    maintenance_result: Optional[Dict]
    forecast_result: Optional[Dict]
    active_agents: List[str]
    decisions: List[str]
    alerts: List[str]
    cycle_latency_ms: Optional[float]
    errors: List[str]
