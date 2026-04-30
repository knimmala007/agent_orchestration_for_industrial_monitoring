# ENGR 295A — Industrial AI Energy Optimization Platform

## Project Identity
- Masters project ENGR 295A at SJSU
- Python 3.11 ONLY — never 3.12
- PyTorch NOT installed on Replit — all inference uses onnxruntime only
- Cross-platform: Google Colab trains models, Replit runs everything else

## Current Phase
Phase 4 — LangGraph Orchestration (Replit only)

## Iron Rules — Never Violate
1. IndustrialState TypedDict has EXACTLY 10 fields:
   sensor_snapshot, weather_context, timestamp, carbon_result,
   maintenance_result, forecast_result, active_agents, decisions,
   alerts, cycle_latency_ms, errors
2. LangGraph DAG has EXACTLY 4 nodes + END:
   context_builder → task_planner → agent_router → decision_fusion → END
3. agent_router uses asyncio.gather() — all 3 agents run IN PARALLEL
4. Every agent run() must be: async def run(self, state: dict) -> dict
5. Never call asyncio.run() inside any graph node
6. Carbon agent: Scope 1 + Scope 2 ONLY. No Scope 3. Ever.
7. Static CAMX factor = 0.000212. Never dynamic.
8. Sensor CSV has EXACTLY 8 signals + is_anomaly:
   motor_rpm, motor_current_a, process_temp_c, process_pressure_bar,
   flow_rate_lpm, equipment_kwh, natural_gas_m3hr, chiller_cop
9. CSV is named factory_sensor_data.csv — NEVER plant_data.csv
10. stubs.py must have ALL 3: LoadForecastingStub, EnergyOptimizerStub, DemandResponseStub
11. SQLite (SQLAlchemy + aiosqlite) is a required full deliverable
12. No LSTM on Replit — Load Forecast is stub only in 295A

## Completed Phases
- Phase 1 ✅: data_generator.py, weather_client.py, factory_sensor_data.csv
- Phase 2 ✅: carbon_accounting.py, test_carbon_agent.py (4 tests pass)
- Phase 3 ✅: predictive_maintenance.py, models/ populated from Colab

## Folder Structure
industrial-energy-ai/
├── data/
│   ├── data_generator.py
│   ├── weather_client.py
│   └── factory_sensor_data.csv
├── agents/
│   ├── carbon_accounting.py
│   ├── predictive_maintenance.py
│   └── stubs.py               ← Phase 4
├── orchestrator/
│   ├── state.py               ← Phase 4
│   ├── eventbus.py            ← Phase 4
│   └── graph.py               ← Phase 4
├── models/
│   ├── isoforest.pkl
│   ├── scaler.pkl
│   └── anomaly_detector.onnx
├── scripts/
│   └── run_pipeline.py        ← Phase 4 smoke test
├── tests/
│   ├── test_carbon_agent.py
│   ├── test_maintenance_agent.py
│   └── test_orchestrator.py   ← Phase 4
├── requirements.txt
├── pytest.ini                 (asyncio_mode = auto)
└── .env

## Hard Stops — Never Do These
- Never add sensors beyond the 8 listed
- Never install torch on Replit
- Never commit mlruns/ to git
- Never add Scope 3 to carbon agent
- Never collapse LangGraph nodes
- Never use asyncio.run() inside graph nodes
- Never modify completed Phase 1/2/3 files unless fixing a bug

---

## PHASE 4 — LangGraph Orchestration (ACTIVE PHASE)

### Files to Create in This Phase
| File | Status |
|------|--------|
| orchestrator/state.py | 🔄 TODO |
| orchestrator/eventbus.py | 🔄 TODO |
| orchestrator/graph.py | 🔄 TODO |
| agents/stubs.py | 🔄 TODO |
| scripts/run_pipeline.py | 🔄 TODO |
| tests/test_orchestrator.py | 🔄 TODO |

### orchestrator/state.py — Exact Spec
- One TypedDict class: IndustrialState
- Exactly 10 fields, no more, no less:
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

### orchestrator/eventbus.py — Exact Spec
- One class: EventBus
- Uses asyncio.Queue internally
- Methods: async put(snapshot: Dict), async get() -> Dict, size() -> int
- Nothing else — no Kafka, no Redis

### orchestrator/graph.py — Exact Spec (WRITE WITH CLAUDE, NOT REPLIT AGENT)
- LangGraph StateGraph with EXACTLY 4 nodes + END
- Node order: context_builder → task_planner → agent_router → decision_fusion → END
- context_builder: validates weather_context, resets active_agents/decisions/alerts/errors to []
- task_planner: sets active_agents = ["carbon_accounting", "predictive_maintenance", "load_forecast_stub"]
- agent_router: uses asyncio.gather() to run all 3 agents IN PARALLEL, records cycle_latency_ms
- decision_fusion: merges all 3 agent outputs into decisions[] and alerts[]
- Latency target: under 2000ms end-to-end

### agents/stubs.py — Exact Spec
Three classes, all with async def run(self, state: dict) -> dict:

1. LoadForecastingStub (Agent 1):
   - 7-day rolling average of equipment_kwh
   - Returns: {"forecast_24h_kwh": float, "method": "7-day moving average stub"}

2. EnergyOptimizerStub (Agent 4):
   - If equipment_kwh > 130: recommend reduce_hvac_setpoint
   - Else: recommend maintain_current
   - Returns: {"recommendation": str, "method": "rule-based MPC stub"}

3. DemandResponseStub (Agent 5):
   - Always returns: {"dr_event_active": False, "method": "mock OpenADR stub"}

### scripts/run_pipeline.py — Exact Spec
- Smoke test script
- Loads one row from data/factory_sensor_data.csv
- Calls get_current_weather_context() from data/weather_client.py
- Builds initial IndustrialState
- Runs: result = await graph.ainvoke(initial_state)
- Prints full result as json.dumps(result, indent=2)
- cycle_latency_ms in output must be under 2000

### tests/test_orchestrator.py — Exact Spec (WRITE WITH CLAUDE, NOT REPLIT AGENT)
- Uses pytest-asyncio with @pytest.mark.asyncio
- Tests: full pipeline cycle runs without error
- Tests: all 3 agents produce outputs in state
- Tests: cycle_latency_ms < 2000
- Tests: decisions and alerts are lists (not None)
- Tests: context_builder resets state lists correctly

### Phase 4 Task Routing Rules
REPLIT AGENT handles:
- state.py, eventbus.py, stubs.py, run_pipeline.py (shell only)
- __init__.py files, folder creation
- pip installs, ImportError/SyntaxError fixes

CLAUDE handles (do not ask Replit Agent for these):
- graph.py — complex async LangGraph DAG
- test_orchestrator.py — async pytest patterns
- Any asyncio conflict or RuntimeError inside graph nodes
- Any ONNX shape error during inference

### Phase 4 Verification Commands
Run these in Shell to verify each file after creation:
python -c "from orchestrator.state import IndustrialState; print('state OK')"
python -c "from orchestrator.eventbus import EventBus; print('eventbus OK')"
python -c "from agents.stubs import LoadForecastingStub, EnergyOptimizerStub, DemandResponseStub; print('stubs OK')"
python scripts/run_pipeline.py
pytest tests/test_orchestrator.py -q

### Phase 4 Done When
- [ ] All 6 files created
- [ ] run_pipeline.py prints full IndustrialState JSON
- [ ] cycle_latency_ms < 2000 confirmed in output
- [ ] pytest tests/test_orchestrator.py → all pass
- [ ] git commit "Phase 4: LangGraph orchestration complete"