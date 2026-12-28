#!/usr/bin/env bash
# Resume only the GRPO marker evaluation against the verified OMEN service.
set -euo pipefail
cd "$(dirname "$0")/../.."
export ORA_UNCAP_GRPO_SOCKET=${ORA_UNCAP_GRPO_SOCKET:-$HOME/.ssh/ora4090-session}
export EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1
py=envs/abc-sim/.venv/bin/python
"$py" - <<'PY'
import asyncio
from scripts.real2sim.uncap_eval import verify_grpo, URL, StreamingPolicyClient

async def check():
    verify_grpo()
    async with asyncio.timeout(20):
        async with StreamingPolicyClient(URL) as client:
            assert client.hello["max_context_tokens"] >= 65536
            assert (client.hello["action_dim"],client.hello["state_dim"],client.hello["action_horizon"]) == (20,20,5)
            print("Batch 23 GRPO server verified, context",client.hello["max_context_tokens"])
asyncio.run(check())
PY
exec "$py" -u -m scripts.real2sim.uncap_eval
