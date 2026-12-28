"""Host overrides for operator-run SSH clients. Never load secrets from this file."""
import os
from pathlib import Path


def ssh_host():
    config = Path(__file__).resolve().parents[2] / ".real2sim.local"
    if host := os.environ.get("ORA_SSH_HOST"):
        return host
    if config.is_file():
        for line in config.read_text().splitlines():
            if line.startswith("ORA_SSH_HOST="):
                return line.partition("=")[2]
    return "ora-gpu"
