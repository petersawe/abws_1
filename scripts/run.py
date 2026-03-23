#!/usr/bin/env python3
"""
ABWS CLI Entrypoint.

Usage:
  python -m abws.scripts.run run "Launch a micro-SaaS for Nairobi SMEs"
  python -m abws.scripts.run monitor
  python -m abws.scripts.run status
  python -m abws.scripts.run test
  python -m abws.scripts.run schema          # print Supabase SQL
  python -m abws.scripts.run openclaw-config # print OpenClaw config JSON
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(0)

    command = args[0]

    if command == "run":
        objective = " ".join(args[1:]) or "Research top micro-SaaS opportunities for East Africa"
        asyncio.run(_run(objective))

    elif command == "monitor":
        asyncio.run(_monitor())

    elif command == "status":
        from abws.factory import build_system
        system = build_system(validate_secrets=False)
        print(json.dumps(system.status(), indent=2))

    elif command == "test":
        from abws.tests.test_quality_gates import run_all
        ok = asyncio.run(run_all())
        sys.exit(0 if ok else 1)

    elif command == "schema":
        from abws.memory.store import MEMORY_SCHEMA_SQL
        from abws.core.tracer import TRACES_TABLE_SQL
        from abws.core.hitl import HITL_TABLE_SQL
        print("-- ABWS Supabase Schema")
        print(MEMORY_SCHEMA_SQL)
        print(TRACES_TABLE_SQL)
        print(HITL_TABLE_SQL)

    elif command == "openclaw-config":
        from abws.factory import generate_openclaw_config
        mode = args[1] if len(args) > 1 else os.getenv("ABWS_INFERENCE_MODE", "api")
        print(json.dumps(generate_openclaw_config(mode), indent=2))

    elif command == "env-template":
        from abws.core.secrets import generate_env_template
        output = args[1] if len(args) > 1 else ".env.example"
        generate_env_template(output)

    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


async def _run(objective: str):
    from abws.factory import build_system
    mode = os.getenv("ABWS_INFERENCE_MODE", "api")
    print(f"\n[ABWS] mode={mode} | objective={objective!r}\n")
    system = build_system(mode=mode)
    result = await system.run(objective)
    print(json.dumps(result, indent=2, default=str))


async def _monitor():
    from abws.factory import build_system
    system = build_system()
    result = await system.monitor()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
