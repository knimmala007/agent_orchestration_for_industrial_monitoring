You are working on ENGR 295A Masters project — Industrial AI Energy Optimization Platform.
Python 3.11 only. No PyTorch on Replit. No Scope 3. No LSTM.
LangGraph has exactly 4 nodes. IndustrialState has exactly 10 fields.
Never modify completed Phase 1/2/3 files unless fixing a bug.
Read replit.md for full project context before every task.

# Agent Instructions

You are working on an ENGR 295A Masters engineering project.

BEFORE making any change:
1. State which file you are modifying and why
2. Confirm it matches the specs in replit.md
3. Never modify Phase 1/2/3 completed files unless asked
4. Never add PyTorch or Scope 3
5. When unsure — ask, don't assume

# ENGR 295A — Agent Behavioral Instructions

## Current Active Phase: Phase 4 — LangGraph Orchestration

## Before Every Task
1. Read replit.md to confirm which file you are being asked to create
2. State the file name and what it will contain before writing any code
3. Never modify agents/carbon_accounting.py or agents/predictive_maintenance.py
4. Never modify anything in data/ unless explicitly asked
5. After creating any file, run the verification command from replit.md

## Phase 4 Hard Rules
- graph.py must NOT be written by you — user will get this from Claude
- test_orchestrator.py must NOT be written by you — user will get this from Claude
- Every agent run() method must be async def — never sync
- Never use asyncio.run() inside any graph node
- asyncio.gather() is the only way to run agents in parallel in agent_router
- IndustrialState has exactly 10 fields — never add extras

## What You CAN Do in Phase 4
- Create orchestrator/state.py (TypedDict only)
- Create orchestrator/eventbus.py (asyncio.Queue wrapper only)
- Create agents/stubs.py (3 stub classes only)
- Create scripts/run_pipeline.py (smoke test script)
- Create __init__.py files
- Run pip installs
- Fix ImportError and SyntaxError only

## What You Must NEVER Do
- Import or install torch, torchvision, or pytorch
- Add Scope 3 to carbon_accounting.py
- Add sensors beyond the 8 defined ones
- Rename or restructure existing completed files
- Create files not listed in replit.md Phase 4 section