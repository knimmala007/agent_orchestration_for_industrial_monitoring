# Project-297A

## Overview

pnpm workspace monorepo using TypeScript + Python 3.12. Each package manages its own dependencies.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm (JS), pip (Python)
- **TypeScript version**: 5.9
- **Python version**: 3.12
- **API framework**: Express 5 (Node), extensible with Python FastAPI/Flask
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## Project-297A Python Structure

```
data/           — Data storage and processing
agents/         — Individual agent definitions
orchestrator/   — Orchestration logic
models/         — Model definitions
dashboard/      — Dashboard UI
  components/   — Reusable UI components
api/            — API layer
  routes/       — Route handlers
scripts/        — Utility scripts
tests/          — Test suite
notebooks/      — Jupyter notebooks
```

## Key Commands

- `pnpm run typecheck` — full typecheck across all JS/TS packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pytest tests/` — run Python tests
- `pip install -e .` — install Python project in editable mode

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.
