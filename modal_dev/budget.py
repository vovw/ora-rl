"""Fail-closed Modal spend-limit guardrail, pricing model, and persistent ledger.

Default spend cap: $50.00 USD (override via `ORA_MODAL_BUDGET_USD` or
`modal run modal_dev/app.py::budget_set --limit <usd>`).

Persistence:
  - Authoritative shared ledger on `ora-outputs` Modal Volume:
      /vol/outputs/_budget/ledger.json  (relative path: `_budget/ledger.json`)
  - Local mirror in repo root (gitignored, excluded from container mounts):
      .modal_spend_ledger.json          (override via `ORA_MODAL_BUDGET_LEDGER`)

Design invariants (fail-closed):
  1. Unknown GPU specs, invalid budget env values, or corrupted ledger JSON raise
     `BudgetError` rather than silently falling back to $0.
  2. Before launching any Modal function, parallel `.spawn()` sweep, or Sandbox,
     pre-flight merges the local mirror and remote volume ledger and refuses to
     start if `spent >= limit` or if remaining budget cannot cover `min_seconds`
     across all requested workers.
  3. Requested `timeout` is clamped to `floor((remaining / workers) / rate_per_sec)`
     so no single run, parallel sweep, or detached sandbox can breach the cap.
  4. Actual elapsed wall time & cost are always recorded in `finally` (both on
     success and failure) into the volume ledger and local mirror, deduplicated
     by `run_id`.
"""

from __future__ import annotations

import fcntl
import io
import json
import math
import os
import signal
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BUDGET_USD: float = 50.0
BUDGET_ENV_VAR: str = "ORA_MODAL_BUDGET_USD"
BUDGET_LEDGER_ENV_VAR: str = "ORA_MODAL_BUDGET_LEDGER"
BUDGET_VOLUME_REL_PATH: str = "_budget/ledger.json"
BUDGET_VOLUME_LEDGER_PATH: str = f"/vol/outputs/{BUDGET_VOLUME_REL_PATH}"
LOCAL_BUDGET_LEDGER_FILENAME: str = ".modal_spend_ledger.json"
LOCAL_BUDGET_LEDGER_PATH: Path = REPO_ROOT / LOCAL_BUDGET_LEDGER_FILENAME

DEFAULT_MIN_RUN_SECONDS: int = 30
DECORATOR_MIN_TIMEOUT_SECONDS: int = 10
LEDGER_VERSION: int = 1

# Official Modal per-second compute rates (USD / second).
# Reference: https://modal.com/pricing
# Where multiple variants exist (e.g. unqualified "A100"), the higher rate is
# used so cost estimates are conservative (fail-closed).
GPU_RATES_PER_SEC: dict[str, float] = {
    "B300": 0.002497,          # ~$8.99 / hr
    "B200": 0.002081,          # ~$7.49 / hr
    "H200": 0.001386,          # ~$4.99 / hr
    "H100": 0.001192,          # ~$4.29 / hr
    "RTX-PRO-6000": 0.000942,  # ~$3.39 / hr
    "A100-80GB": 0.000747,     # ~$2.69 / hr
    "A100": 0.000747,          # conservative default -> A100-80GB
    "A100-40GB": 0.000608,     # ~$2.19 / hr
    "L40S": 0.000553,          # ~$1.99 / hr
    "A10G": 0.000306,          # ~$1.10 / hr
    "L4": 0.000206,            # ~$0.74 / hr
    "T4": 0.000150,            # ~$0.54 / hr
}

_GPU_ALIASES: dict[str, str] = {
    "A100-80G": "A100-80GB",
    "A100-40G": "A100-40GB",
    "H100-80GB": "H100",
    "H100-SXM": "H100",
    "H200-141GB": "H200",
    "H200-SXM": "H200",
    "L40": "L40S",
    "RTXPRO6000": "RTX-PRO-6000",
}

# CPU & RAM per-second rates (USD / second).
# Modal bills physical CPU cores (1 physical core = 2 vCPUs) and GiB RAM
# independently on top of GPU compute; Sandboxes apply a 3x multiplier to
# CPU and memory (GPUs remain 1x).
CPU_RATE_PER_CORE_SEC: float = 0.0000131
MEMORY_RATE_PER_GIB_SEC: float = 0.00000222
SANDBOX_CPU_MEM_MULTIPLIER: float = 3.0

_TERMINAL_STATUSES = frozenset({"completed", "failed", "timeout", "cancelled"})


class BudgetError(RuntimeError):
    """Base error for fail-closed spend-limit enforcement."""


class BudgetExceededError(BudgetError):
    """Raised when launching or continuing a job would exceed the spend limit."""


class LedgerCorruptedError(BudgetError):
    """Raised when a spend ledger cannot be parsed or fails integrity checks."""


class BudgetTimeoutError(BudgetExceededError, TimeoutError):
    """Raised inside a container when its budget-clamped deadline expires."""


@dataclass(frozen=True)
class BudgetPlan:
    """Result of a pre-flight budget check and timeout clamping calculation."""

    job: str
    run_id: str
    gpu: str | None
    cpu: float
    memory_mb: int
    is_sandbox: bool
    workers: int
    rate_per_sec: float
    limit_usd: float
    spent_usd: float
    remaining_usd: float
    per_worker_budget_usd: float
    requested_timeout_seconds: int
    max_affordable_seconds: int
    timeout_seconds: int
    max_total_cost_usd: float
    was_clamped: bool

    def worker_run_id(self, worker_index: int) -> str:
        if self.workers <= 1:
            return self.run_id
        return f"{self.run_id}-w{worker_index:02d}"

    def format_banner(self) -> str:
        gpu_label = self.gpu or "CPU-only"
        hourly = self.rate_per_sec * 3600.0
        clamp_note = (
            f"timeout CLAMPED {self.requested_timeout_seconds}s -> {self.timeout_seconds}s"
            if self.was_clamped
            else f"timeout {self.timeout_seconds}s"
        )
        worker_note = f" x{self.workers} workers" if self.workers > 1 else ""
        sandbox_note = " [sandbox 3x CPU/RAM]" if self.is_sandbox else ""
        return (
            f"[budget] {self.job}: ${self.spent_usd:.4f} / ${self.limit_usd:.2f} spent "
            f"(${self.remaining_usd:.4f} left) | {gpu_label}{worker_note}{sandbox_note} "
            f"@ ${hourly:.2f}/hr | {clamp_note} (max ${self.max_total_cost_usd:.4f})"
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(job: str) -> str:
    safe_job = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job)[:32]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{safe_job}-{uuid.uuid4().hex[:8]}"


def resolve_local_ledger_path(path: Path | str | None = None) -> Path:
    if path is not None:
        return Path(path)
    env_override = os.environ.get(BUDGET_LEDGER_ENV_VAR, "").strip()
    if env_override:
        return Path(env_override)
    return LOCAL_BUDGET_LEDGER_PATH


def _validate_finite_non_negative(value: Any, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise BudgetError(f"{name} must be a finite non-negative number, got {value!r}") from exc
    if not math.isfinite(num) or num < 0.0:
        raise BudgetError(f"{name} must be a finite non-negative number, got {value!r}")
    return num


def parse_env_budget_limit() -> float | None:
    """Return explicit ORA_MODAL_BUDGET_USD override, or None if unset.

    Fails closed (raises BudgetError) if the env var is set to a non-numeric,
    negative, NaN, or infinite value.
    """
    raw = os.environ.get(BUDGET_ENV_VAR)
    if raw is None or not raw.strip():
        return None
    return _validate_finite_non_negative(raw.strip(), BUDGET_ENV_VAR)


# ---------------------------------------------------------------------------
# GPU specification parsing & per-second pricing
# ---------------------------------------------------------------------------
def _parse_single_gpu_spec(spec: str) -> tuple[str | None, int]:
    cleaned = spec.strip()
    if not cleaned or cleaned.lower() == "none":
        return None, 0

    # Strip Modal exact-match suffix (e.g. "H100!" or "H100:2!")
    cleaned = cleaned.rstrip("!").strip()
    if ":" in cleaned:
        parts = cleaned.split(":")
        if len(parts) != 2:
            raise BudgetError(f"Invalid GPU specification: {spec!r}")
        raw_name, raw_count = parts[0].strip(), parts[1].strip()
        raw_count = raw_count.rstrip("!").strip()
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise BudgetError(f"Invalid GPU count in specification {spec!r}") from exc
        if count < 1:
            raise BudgetError(f"GPU count must be >= 1 in specification {spec!r}")
    else:
        raw_name = cleaned
        count = 1

    norm = raw_name.upper().replace("_", "-").replace(" ", "-")
    norm = _GPU_ALIASES.get(norm, norm)
    if norm not in GPU_RATES_PER_SEC:
        supported = ", ".join(sorted(GPU_RATES_PER_SEC))
        raise BudgetError(
            f"Unknown Modal GPU type {spec!r} (normalized {norm!r}); refusing to estimate $0. "
            f"Supported GPUs: {supported}"
        )
    return norm, count


def parse_gpu_spec(gpu: str | Sequence[str] | None) -> tuple[str | None, int]:
    """Parse a Modal GPU spec (e.g. 'H100', 'H100:2', 'A100-80GB:4', ['H100', 'H200']).

    For fallback GPU lists (e.g. ['H100', 'H200'] or 'H100,H200'), selects the
    most expensive option so cost estimates fail closed.
    """
    if gpu is None:
        return None, 0

    candidates: list[str]
    if isinstance(gpu, str):
        stripped = gpu.strip()
        if not stripped or stripped.lower() == "none":
            return None, 0
        if "," in stripped:
            candidates = [p.strip() for p in stripped.split(",") if p.strip()]
        else:
            candidates = [stripped]
    else:
        candidates = [str(item).strip() for item in gpu if str(item).strip()]
        if not candidates:
            return None, 0

    parsed = [_parse_single_gpu_spec(c) for c in candidates]
    # Fail closed: pick the candidate with the highest GPU $/sec.
    best_name, best_count = max(
        parsed,
        key=lambda item: (GPU_RATES_PER_SEC[item[0]] * item[1]) if item[0] is not None else 0.0,
    )
    return best_name, best_count


def format_gpu_spec(gpu: str | Sequence[str] | None) -> str | None:
    name, count = parse_gpu_spec(gpu)
    if name is None or count == 0:
        return None
    return name if count == 1 else f"{name}:{count}"


def estimate_rate_per_second(
    *,
    gpu: str | Sequence[str] | None = None,
    cpu: float = 0.0,
    memory_mb: int | float = 0,
    is_sandbox: bool = False,
) -> float:
    """Compute conservative Modal USD/second rate for a container configuration."""
    gpu_name, gpu_count = parse_gpu_spec(gpu)
    cpu_cores = _validate_finite_non_negative(cpu, "cpu")
    mem_mb = _validate_finite_non_negative(memory_mb, "memory_mb")

    gpu_rate = (GPU_RATES_PER_SEC[gpu_name] * gpu_count) if gpu_name is not None else 0.0
    mult = SANDBOX_CPU_MEM_MULTIPLIER if is_sandbox else 1.0
    cpu_rate = cpu_cores * CPU_RATE_PER_CORE_SEC * mult
    mem_rate = (mem_mb / 1024.0) * MEMORY_RATE_PER_GIB_SEC * mult
    return gpu_rate + cpu_rate + mem_rate


def estimate_cost_usd(
    *,
    elapsed_seconds: float,
    gpu: str | Sequence[str] | None = None,
    cpu: float = 0.0,
    memory_mb: int | float = 0,
    is_sandbox: bool = False,
) -> float:
    elapsed = _validate_finite_non_negative(elapsed_seconds, "elapsed_seconds")
    rate = estimate_rate_per_second(gpu=gpu, cpu=cpu, memory_mb=memory_mb, is_sandbox=is_sandbox)
    return elapsed * rate


# ---------------------------------------------------------------------------
# Ledger validation, merging, and atomic persistence
# ---------------------------------------------------------------------------
def empty_ledger(limit_usd: float = DEFAULT_BUDGET_USD) -> dict[str, Any]:
    limit = _validate_finite_non_negative(limit_usd, "limit_usd")
    return {
        "version": LEDGER_VERSION,
        "limit_usd": round(limit, 6),
        "limit_updated_at": None,
        "updated_at": utc_now_iso(),
        "runs": [],
    }


def validate_ledger(data: Any, *, source: str = "ledger") -> dict[str, Any]:
    """Strictly validate a deserialized ledger dict (fail-closed on corruption)."""
    if not isinstance(data, dict):
        raise LedgerCorruptedError(f"{source}: expected JSON object, got {type(data).__name__}")
    version = data.get("version")
    if version != LEDGER_VERSION:
        raise LedgerCorruptedError(f"{source}: unsupported ledger version {version!r}")

    try:
        limit_usd = _validate_finite_non_negative(data.get("limit_usd"), "limit_usd")
    except BudgetError as exc:
        raise LedgerCorruptedError(f"{source}: invalid limit_usd: {exc}") from exc

    runs = data.get("runs")
    if not isinstance(runs, list):
        raise LedgerCorruptedError(f"{source}: 'runs' must be a list")

    validated_runs: list[dict[str, Any]] = []
    for idx, entry in enumerate(runs):
        if not isinstance(entry, dict):
            raise LedgerCorruptedError(f"{source}: runs[{idx}] must be an object")
        run_id = entry.get("run_id")
        if not isinstance(run_id, str) or not run_id.strip():
            raise LedgerCorruptedError(f"{source}: runs[{idx}] missing valid run_id")
        try:
            cost_usd = _validate_finite_non_negative(entry.get("cost_usd"), f"runs[{idx}].cost_usd")
            elapsed_seconds = _validate_finite_non_negative(
                entry.get("elapsed_seconds", 0.0), f"runs[{idx}].elapsed_seconds"
            )
            rate_per_sec = _validate_finite_non_negative(
                entry.get("rate_per_sec", 0.0), f"runs[{idx}].rate_per_sec"
            )
        except BudgetError as exc:
            raise LedgerCorruptedError(f"{source}: {exc}") from exc

        validated_runs.append(
            {
                "run_id": run_id,
                "job": str(entry.get("job", "unknown")),
                "gpu": entry.get("gpu"),
                "cpu": float(entry.get("cpu", 0.0)),
                "memory_mb": int(entry.get("memory_mb", 0)),
                "is_sandbox": bool(entry.get("is_sandbox", False)),
                "rate_per_sec": rate_per_sec,
                "elapsed_seconds": elapsed_seconds,
                "cost_usd": cost_usd,
                "status": str(entry.get("status", "completed")),
                "started_at": str(entry.get("started_at", "")),
                "ended_at": str(entry.get("ended_at", "")),
                "note": str(entry.get("note", "")),
            }
        )

    limit_updated_at = data.get("limit_updated_at")
    if limit_updated_at is not None and not isinstance(limit_updated_at, str):
        raise LedgerCorruptedError(f"{source}: limit_updated_at must be string or null")

    return {
        "version": LEDGER_VERSION,
        "limit_usd": round(limit_usd, 6),
        "limit_updated_at": limit_updated_at,
        "updated_at": str(data.get("updated_at") or utc_now_iso()),
        "runs": validated_runs,
    }


def parse_ledger_bytes(raw: bytes, *, source: str = "ledger") -> dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LedgerCorruptedError(f"{source}: invalid JSON ({exc})") from exc
    return validate_ledger(parsed, source=source)


def serialize_ledger(ledger: dict[str, Any]) -> bytes:
    validated = validate_ledger(ledger)
    validated["updated_at"] = utc_now_iso()
    return (json.dumps(validated, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _prefer_run(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Merge two records with the same run_id safely (never lose terminal state or cost)."""
    a_term = a.get("status") in _TERMINAL_STATUSES
    b_term = b.get("status") in _TERMINAL_STATUSES
    if a_term != b_term:
        return a if a_term else b
    # Same finality class: pick the higher cost (fail-closed) so spend is never undercounted.
    if float(b["cost_usd"]) > float(a["cost_usd"]):
        return b
    return a


def merge_ledgers(primary: dict[str, Any] | None, secondary: dict[str, Any] | None) -> dict[str, Any]:
    """Merge two ledgers deterministically without double-counting or dropping spend."""
    if primary is None and secondary is None:
        return empty_ledger()
    if primary is None:
        return validate_ledger(secondary)
    if secondary is None:
        return validate_ledger(primary)

    a = validate_ledger(primary)
    b = validate_ledger(secondary)

    # Choose limit_usd: most recent explicit budget_set wins; otherwise conservative min().
    ts_a = a.get("limit_updated_at")
    ts_b = b.get("limit_updated_at")
    if ts_a and ts_b:
        if ts_a > ts_b:
            limit_usd, limit_updated_at = a["limit_usd"], ts_a
        elif ts_b > ts_a:
            limit_usd, limit_updated_at = b["limit_usd"], ts_b
        else:
            limit_usd, limit_updated_at = min(a["limit_usd"], b["limit_usd"]), ts_a
    elif ts_a:
        limit_usd, limit_updated_at = a["limit_usd"], ts_a
    elif ts_b:
        limit_usd, limit_updated_at = b["limit_usd"], ts_b
    else:
        limit_usd, limit_updated_at = min(a["limit_usd"], b["limit_usd"]), None

    merged_by_id: dict[str, dict[str, Any]] = {}
    for entry in a["runs"]:
        rid = entry["run_id"]
        merged_by_id[rid] = _prefer_run(merged_by_id[rid], entry) if rid in merged_by_id else entry
    for entry in b["runs"]:
        rid = entry["run_id"]
        merged_by_id[rid] = _prefer_run(merged_by_id[rid], entry) if rid in merged_by_id else entry

    ordered_runs = sorted(
        merged_by_id.values(),
        key=lambda r: (r.get("started_at", ""), r.get("ended_at", ""), r["run_id"]),
    )

    return {
        "version": LEDGER_VERSION,
        "limit_usd": round(limit_usd, 6),
        "limit_updated_at": limit_updated_at,
        "updated_at": utc_now_iso(),
        "runs": ordered_runs,
    }


def total_spent_usd(ledger: dict[str, Any]) -> float:
    validated = validate_ledger(ledger)
    return round(sum(float(r["cost_usd"]) for r in validated["runs"]), 8)


def effective_limit_usd(ledger: dict[str, Any]) -> float:
    """Return effective budget limit: ORA_MODAL_BUDGET_USD override if set, else ledger limit."""
    env_limit = parse_env_budget_limit()
    if env_limit is not None:
        return env_limit
    validated = validate_ledger(ledger)
    return float(validated["limit_usd"])


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f"{path.name}.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def read_local_ledger(path: Path | str | None = None) -> dict[str, Any] | None:
    """Read a JSON ledger from disk. Returns None if file does not exist; fails closed if corrupt."""
    ledger_path = resolve_local_ledger_path(path)
    if not ledger_path.exists():
        return None
    raw = ledger_path.read_bytes()
    return parse_ledger_bytes(raw, source=str(ledger_path))


def write_local_ledger(ledger: dict[str, Any], path: Path | str | None = None) -> Path:
    """Atomically write a validated ledger to disk under an advisory lock."""
    ledger_path = resolve_local_ledger_path(path)
    payload = serialize_ledger(ledger)
    with _file_lock(ledger_path):
        tmp_path = ledger_path.parent / f"{ledger_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
        try:
            with tmp_path.open("wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, ledger_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return ledger_path


def upsert_run_entry(
    ledger: dict[str, Any],
    *,
    run_id: str,
    job: str,
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    is_sandbox: bool,
    elapsed_seconds: float,
    status: str,
    started_at: str,
    ended_at: str | None = None,
    note: str = "",
    force_replace: bool = False,
) -> dict[str, Any]:
    """Insert or update a run record in a ledger copy and return the updated ledger."""
    base = validate_ledger(ledger)
    rate = estimate_rate_per_second(gpu=gpu, cpu=cpu, memory_mb=memory_mb, is_sandbox=is_sandbox)
    elapsed = _validate_finite_non_negative(elapsed_seconds, "elapsed_seconds")
    cost = round(elapsed * rate, 8)
    new_entry = {
        "run_id": run_id,
        "job": job,
        "gpu": format_gpu_spec(gpu),
        "cpu": float(cpu),
        "memory_mb": int(memory_mb),
        "is_sandbox": bool(is_sandbox),
        "rate_per_sec": round(rate, 10),
        "elapsed_seconds": round(elapsed, 3),
        "cost_usd": cost,
        "status": status,
        "started_at": started_at,
        "ended_at": ended_at or utc_now_iso(),
        "note": note,
    }

    runs = list(base["runs"])
    replaced = False
    for idx, existing in enumerate(runs):
        if existing["run_id"] == run_id:
            runs[idx] = new_entry if force_replace else _prefer_run(existing, new_entry)
            replaced = True
            break
    if not replaced:
        runs.append(new_entry)

    return {
        **base,
        "updated_at": utc_now_iso(),
        "runs": runs,
    }


def record_run_to_disk(
    path: Path | str,
    *,
    run_id: str,
    job: str,
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    is_sandbox: bool,
    elapsed_seconds: float,
    status: str,
    started_at: str,
    ended_at: str | None = None,
    note: str = "",
    force_replace: bool = False,
) -> dict[str, Any]:
    """Locked read-modify-write of a run record onto a local or volume-mounted filesystem path."""
    ledger_path = Path(path)
    with _file_lock(ledger_path):
        if ledger_path.exists():
            current = parse_ledger_bytes(ledger_path.read_bytes(), source=str(ledger_path))
        else:
            current = empty_ledger()
        updated = upsert_run_entry(
            current,
            run_id=run_id,
            job=job,
            gpu=gpu,
            cpu=cpu,
            memory_mb=memory_mb,
            is_sandbox=is_sandbox,
            elapsed_seconds=elapsed_seconds,
            status=status,
            started_at=started_at,
            ended_at=ended_at,
            note=note,
            force_replace=force_replace,
        )
        payload = serialize_ledger(updated)
        tmp_path = ledger_path.parent / f"{ledger_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
        try:
            with tmp_path.open("wb") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, ledger_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return updated


# ---------------------------------------------------------------------------
# Modal Volume remote sync helpers (duck-typed for easy testing)
# ---------------------------------------------------------------------------
def read_volume_ledger(
    volume: Any,
    *,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
) -> dict[str, Any] | None:
    """Read `_budget/ledger.json` directly from a Modal Volume from the local machine.

    Returns None only when the file does not exist yet on the volume.
    Raises LedgerCorruptedError if malformed, or BudgetError on unexpected read errors.
    """
    if volume is None:
        return None
    try:
        chunks = bytearray()
        for chunk in volume.read_file(rel_path):
            chunks.extend(chunk)
    except FileNotFoundError:
        return None
    except Exception as exc:
        # Modal may raise NotFoundError / GRPCError with NOT_FOUND on a brand-new volume
        exc_name = type(exc).__name__
        msg = str(exc)
        if exc_name == "NotFoundError" or "No such file" in msg or "not found" in msg.lower():
            return None
        raise BudgetError(
            f"Failed to read remote Modal spend ledger ({rel_path}) from volume: {exc}. "
            "Refusing to proceed fail-closed."
        ) from exc
    return parse_ledger_bytes(bytes(chunks), source=f"volume:{rel_path}")


def write_volume_ledger(
    volume: Any,
    ledger: dict[str, Any],
    *,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
) -> None:
    """Upload the validated ledger directly to a Modal Volume (overwrite)."""
    if volume is None:
        return
    payload = serialize_ledger(ledger)
    remote_dest = "/" + rel_path.lstrip("/")
    try:
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(payload), remote_dest)
    except Exception as exc:
        raise BudgetError(f"Failed to upload spend ledger to volume ({remote_dest}): {exc}") from exc


def sync_ledgers(
    *,
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
    persist_local: bool = True,
) -> dict[str, Any]:
    """Load and merge local mirror + remote volume ledger (fail-closed on corruption)."""
    local_data = read_local_ledger(local_ledger_path)
    remote_data = read_volume_ledger(volume, rel_path=rel_path) if volume is not None else None
    merged = merge_ledgers(local_data, remote_data)
    if persist_local and (local_data is not None or remote_data is not None):
        write_local_ledger(merged, local_ledger_path)
    return merged


# ---------------------------------------------------------------------------
# Pre-flight planning & timeout clamping
# ---------------------------------------------------------------------------
def plan_budget(
    *,
    job: str,
    ledger: dict[str, Any],
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    requested_timeout_seconds: int,
    workers: int = 1,
    is_sandbox: bool = False,
    min_seconds: int = DEFAULT_MIN_RUN_SECONDS,
    run_id: str | None = None,
) -> BudgetPlan:
    """Validate remaining spend and clamp timeout so total exposure <= remaining budget.

    Raises BudgetExceededError fail-closed if:
      - spent >= limit
      - remaining budget cannot afford `min_seconds` across all `workers`
    """
    if workers < 1:
        raise BudgetError(f"workers must be >= 1, got {workers}")
    if requested_timeout_seconds < 1:
        raise BudgetError(f"requested_timeout_seconds must be >= 1, got {requested_timeout_seconds}")
    if min_seconds < 1:
        raise BudgetError(f"min_seconds must be >= 1, got {min_seconds}")

    rate = estimate_rate_per_second(gpu=gpu, cpu=cpu, memory_mb=memory_mb, is_sandbox=is_sandbox)
    if rate <= 0.0:
        raise BudgetError("Computed compute rate must be > 0 (provide gpu, cpu, or memory_mb)")

    limit = effective_limit_usd(ledger)
    spent = total_spent_usd(ledger)
    remaining = limit - spent
    gpu_label = format_gpu_spec(gpu)

    if remaining <= 0.0:
        raise BudgetExceededError(
            f"Modal spend limit reached: ${spent:.4f} spent >= ${limit:.2f} limit "
            f"(remaining ${remaining:.4f}). Refusing to launch {job!r}. "
            f"Inspect with `modal run modal_dev/app.py::budget_status` or raise with "
            f"`modal run modal_dev/app.py::budget_set --limit <usd>`."
        )

    per_worker_budget = remaining / float(workers)
    max_affordable_seconds = int(math.floor(per_worker_budget / rate))
    min_total_cost = workers * min_seconds * rate

    if max_affordable_seconds < min_seconds or min_total_cost > remaining + 1e-12:
        raise BudgetExceededError(
            f"Insufficient Modal budget to launch {job!r}: remaining ${remaining:.4f} "
            f"(${spent:.4f} / ${limit:.2f} spent) cannot cover minimum {min_seconds}s across "
            f"{workers} worker(s) on {gpu_label or 'CPU'} (${rate * 3600:.2f}/hr, "
            f"min cost ${min_total_cost:.4f}, max affordable {max_affordable_seconds}s/worker). "
            f"Inspect with `modal run modal_dev/app.py::budget_status`."
        )

    clamped_timeout = min(int(requested_timeout_seconds), max_affordable_seconds)
    max_total_cost = round(workers * clamped_timeout * rate, 6)
    was_clamped = clamped_timeout < int(requested_timeout_seconds)

    return BudgetPlan(
        job=job,
        run_id=run_id or new_run_id(job),
        gpu=gpu_label,
        cpu=float(cpu),
        memory_mb=int(memory_mb),
        is_sandbox=bool(is_sandbox),
        workers=int(workers),
        rate_per_sec=rate,
        limit_usd=limit,
        spent_usd=spent,
        remaining_usd=round(remaining, 6),
        per_worker_budget_usd=round(per_worker_budget, 6),
        requested_timeout_seconds=int(requested_timeout_seconds),
        max_affordable_seconds=max_affordable_seconds,
        timeout_seconds=clamped_timeout,
        max_total_cost_usd=max_total_cost,
        was_clamped=was_clamped,
    )


def clamp_decorator_timeout(
    requested_timeout_seconds: int,
    *,
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    is_sandbox: bool = False,
    local_ledger_path: Path | str | None = None,
) -> int:
    """Compute a safe `@app.function(..., timeout=...)` value at module import time.

    Never raises at import time (so `budget_status` and `budget_set` remain
    callable even when budget is exhausted or ledger is corrupted), while
    clamping Modal's server-side container timeout to remaining budget.
    """
    try:
        ledger = read_local_ledger(local_ledger_path) or empty_ledger()
        limit = effective_limit_usd(ledger)
        spent = total_spent_usd(ledger)
        remaining = limit - spent
        if remaining <= 0.0:
            return DECORATOR_MIN_TIMEOUT_SECONDS
        rate = estimate_rate_per_second(gpu=gpu, cpu=cpu, memory_mb=memory_mb, is_sandbox=is_sandbox)
        if rate <= 0.0:
            return int(requested_timeout_seconds)
        affordable = int(math.floor(remaining / rate))
        if affordable < 1:
            return DECORATOR_MIN_TIMEOUT_SECONDS
        return min(int(requested_timeout_seconds), affordable)
    except BudgetError:
        return DECORATOR_MIN_TIMEOUT_SECONDS


# ---------------------------------------------------------------------------
# Runtime guards (local caller & in-container)
# ---------------------------------------------------------------------------
def _record_run_locally_and_remote(
    *,
    run_id: str,
    job: str,
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    is_sandbox: bool,
    elapsed_seconds: float,
    status: str,
    started_at: str,
    note: str = "",
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
    force_replace: bool = False,
) -> dict[str, Any]:
    """Merge remote volume ledger (best-effort), upsert run, persist locally and to volume."""
    local_data: dict[str, Any] | None = None
    remote_data: dict[str, Any] | None = None
    try:
        local_data = read_local_ledger(local_ledger_path)
    except LedgerCorruptedError:
        raise
    if volume is not None:
        try:
            remote_data = read_volume_ledger(volume, rel_path=rel_path)
        except BudgetError:
            remote_data = None

    merged = merge_ledgers(local_data, remote_data)
    updated = upsert_run_entry(
        merged,
        run_id=run_id,
        job=job,
        gpu=gpu,
        cpu=cpu,
        memory_mb=memory_mb,
        is_sandbox=is_sandbox,
        elapsed_seconds=elapsed_seconds,
        status=status,
        started_at=started_at,
        note=note,
        force_replace=force_replace,
    )
    write_local_ledger(updated, local_ledger_path)
    if volume is not None:
        try:
            write_volume_ledger(volume, updated, rel_path=rel_path)
        except BudgetError as exc:
            print(f"[budget] WARNING: could not sync ledger to volume: {exc}", flush=True)
    return updated


@contextmanager
def local_budget_guard(
    job: str,
    *,
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    requested_timeout_seconds: int,
    workers: int = 1,
    is_sandbox: bool = False,
    min_seconds: int = DEFAULT_MIN_RUN_SECONDS,
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
    auto_record: bool = True,
) -> Iterator[BudgetPlan]:
    """Pre-flight check + guaranteed `finally` spend recording for local entrypoints."""
    ledger = sync_ledgers(
        volume=volume,
        local_ledger_path=local_ledger_path,
        rel_path=rel_path,
        persist_local=True,
    )
    plan = plan_budget(
        job=job,
        ledger=ledger,
        gpu=gpu,
        cpu=cpu,
        memory_mb=memory_mb,
        requested_timeout_seconds=requested_timeout_seconds,
        workers=workers,
        is_sandbox=is_sandbox,
        min_seconds=min_seconds,
    )
    print(plan.format_banner(), flush=True)

    started_at = utc_now_iso()
    t0 = time.monotonic()
    status = "completed"
    note = ""
    try:
        yield plan
    except BaseException as exc:
        status = "timeout" if isinstance(exc, TimeoutError) else "failed"
        note = f"{type(exc).__name__}: {str(exc)[:160]}"
        raise
    finally:
        if auto_record:
            elapsed = max(0.0, time.monotonic() - t0)
            updated = _record_run_locally_and_remote(
                run_id=plan.run_id,
                job=job,
                gpu=plan.gpu,
                cpu=plan.cpu,
                memory_mb=plan.memory_mb,
                is_sandbox=plan.is_sandbox,
                elapsed_seconds=elapsed,
                status=status,
                started_at=started_at,
                note=note,
                volume=volume,
                local_ledger_path=local_ledger_path,
                rel_path=rel_path,
            )
            spent_now = total_spent_usd(updated)
            limit_now = effective_limit_usd(updated)
            cost_this = estimate_cost_usd(
                elapsed_seconds=elapsed,
                gpu=plan.gpu,
                cpu=plan.cpu,
                memory_mb=plan.memory_mb,
                is_sandbox=plan.is_sandbox,
            )
            print(
                f"[budget] {job} ({status}) elapsed={elapsed:.1f}s est=${cost_this:.4f} | "
                f"total=${spent_now:.4f} / ${limit_now:.2f} (${max(0.0, limit_now - spent_now):.4f} left)",
                flush=True,
            )


def reserve_sandbox_budget(
    *,
    plan: BudgetPlan,
    sandbox_id: str,
    started_at: str,
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
) -> dict[str, Any]:
    """Fail-closed reservation for a detached Sandbox (accounts for full clamped timeout)."""
    return _record_run_locally_and_remote(
        run_id=plan.run_id,
        job=plan.job,
        gpu=plan.gpu,
        cpu=plan.cpu,
        memory_mb=plan.memory_mb,
        is_sandbox=True,
        elapsed_seconds=float(plan.timeout_seconds),
        status="sandbox_reserved",
        started_at=started_at,
        note=f"sandbox_id={sandbox_id} (reserved max clamped timeout={plan.timeout_seconds}s)",
        volume=volume,
        local_ledger_path=local_ledger_path,
        rel_path=rel_path,
    )


def settle_sandbox_run(
    *,
    plan: BudgetPlan,
    sandbox_id: str,
    elapsed_seconds: float,
    status: str,
    started_at: str,
    note: str = "",
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
) -> dict[str, Any]:
    """Replace a sandbox reservation with actual elapsed spend (e.g. if bootstrap failed)."""
    full_note = f"sandbox_id={sandbox_id}" + (f"; {note}" if note else "")
    return _record_run_locally_and_remote(
        run_id=plan.run_id,
        job=plan.job,
        gpu=plan.gpu,
        cpu=plan.cpu,
        memory_mb=plan.memory_mb,
        is_sandbox=True,
        elapsed_seconds=elapsed_seconds,
        status=status,
        started_at=started_at,
        note=full_note,
        volume=volume,
        local_ledger_path=local_ledger_path,
        rel_path=rel_path,
        force_replace=True,
    )


@contextmanager
def container_budget_guard(
    job: str,
    *,
    run_id: str | None,
    gpu: str | Sequence[str] | None,
    cpu: float,
    memory_mb: int,
    timeout_seconds: int,
    volume_ledger_path: Path | str = BUDGET_VOLUME_LEDGER_PATH,
    outputs_vol: Any = None,
    min_seconds: int = 10,
    is_sandbox: bool = False,
) -> Iterator[BudgetPlan]:
    """Container-side fail-closed guard: checks volume ledger, arms deadline, commits spend in `finally`."""
    ledger_path = Path(volume_ledger_path)
    if outputs_vol is not None:
        try:
            outputs_vol.reload()
        except Exception:
            pass

    ledger = read_local_ledger(ledger_path) or empty_ledger()
    effective_run_id = run_id or new_run_id(job)
    plan = plan_budget(
        job=job,
        ledger=ledger,
        gpu=gpu,
        cpu=cpu,
        memory_mb=memory_mb,
        requested_timeout_seconds=timeout_seconds,
        workers=1,
        is_sandbox=is_sandbox,
        min_seconds=min_seconds,
        run_id=effective_run_id,
    )

    started_at = utc_now_iso()
    t0 = time.monotonic()
    status = "completed"
    note = ""

    # Arm an in-container hard deadline so the container cannot outlive its budget-clamped timeout.
    use_sigalrm = (
        hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    prev_handler = None
    timer: threading.Timer | None = None

    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise BudgetTimeoutError(
            f"Container budget deadline reached ({plan.timeout_seconds}s) for {job!r}; stopping to protect ${plan.limit_usd:.2f} cap."
        )

    if use_sigalrm:
        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(max(1, int(plan.timeout_seconds)))
    else:
        timer = threading.Timer(
            max(1.0, float(plan.timeout_seconds)),
            lambda: os.kill(os.getpid(), signal.SIGTERM),
        )
        timer.daemon = True
        timer.start()

    try:
        yield plan
    except BaseException as exc:
        status = "timeout" if isinstance(exc, (TimeoutError, BudgetTimeoutError)) else "failed"
        note = f"{type(exc).__name__}: {str(exc)[:160]}"
        raise
    finally:
        if use_sigalrm:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
        if timer is not None:
            timer.cancel()

        elapsed = max(0.0, time.monotonic() - t0)
        try:
            if outputs_vol is not None:
                try:
                    outputs_vol.reload()
                except Exception:
                    pass
            record_run_to_disk(
                ledger_path,
                run_id=effective_run_id,
                job=job,
                gpu=plan.gpu,
                cpu=plan.cpu,
                memory_mb=plan.memory_mb,
                is_sandbox=is_sandbox,
                elapsed_seconds=elapsed,
                status=status,
                started_at=started_at,
                note=note,
            )
            if outputs_vol is not None:
                outputs_vol.commit()
        except Exception as exc:
            print(f"[budget] WARNING: container failed to commit spend ledger: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Status reporting, limit updates, and optional Modal billing query
# ---------------------------------------------------------------------------
def set_budget_limit(
    limit_usd: float,
    *,
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
) -> dict[str, Any]:
    """Update the persistent spend limit in both local mirror and Modal Volume."""
    new_limit = _validate_finite_non_negative(limit_usd, "limit_usd")
    ledger = sync_ledgers(
        volume=volume,
        local_ledger_path=local_ledger_path,
        rel_path=rel_path,
        persist_local=False,
    )
    now = utc_now_iso()
    updated = {
        **ledger,
        "limit_usd": round(new_limit, 6),
        "limit_updated_at": now,
        "updated_at": now,
    }
    write_local_ledger(updated, local_ledger_path)
    if volume is not None:
        write_volume_ledger(volume, updated, rel_path=rel_path)
    return updated


def fetch_modal_billing_summary() -> dict[str, Any] | None:
    """Best-effort query of Modal's workspace billing report for the current month.

    Returns None if Modal billing API is unavailable or unauthenticated.
    """
    try:
        import modal.billing  # type: ignore[import-not-found]

        now = datetime.now(timezone.utc)
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        # Exclusive end rounded up to tomorrow 00:00 UTC so today's usage is included.
        end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        items = modal.billing.workspace_billing_report(start=start, end=end, resolution="d")
        total = 0.0
        by_desc: dict[str, float] = {}
        for item in items:
            if isinstance(item, dict):
                cost = float(item.get("cost", 0.0))
                desc = str(item.get("description") or item.get("object_id") or "unknown")
            else:
                cost = float(getattr(item, "cost", 0.0))
                desc = str(getattr(item, "description", "") or getattr(item, "object_id", "unknown"))
            total += cost
            by_desc[desc] = round(by_desc.get(desc, 0.0) + cost, 6)
        return {
            "period_start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "period_end_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_usd": round(total, 6),
            "by_description": by_desc,
        }
    except Exception:
        return None


def get_budget_status(
    *,
    volume: Any = None,
    local_ledger_path: Path | str | None = None,
    rel_path: str = BUDGET_VOLUME_REL_PATH,
    default_gpu: str = "H100",
    recent: int = 15,
    include_modal_billing: bool = False,
) -> dict[str, Any]:
    """Return structured spend status merged from local mirror and volume ledger."""
    ledger = sync_ledgers(
        volume=volume,
        local_ledger_path=local_ledger_path,
        rel_path=rel_path,
        persist_local=True,
    )
    spent = total_spent_usd(ledger)
    env_override = parse_env_budget_limit()
    limit = env_override if env_override is not None else float(ledger["limit_usd"])
    remaining = round(limit - spent, 6)
    pct_used = round((100.0 * spent / limit), 2) if limit > 0 else 100.0

    # Estimated remaining hours on default GPU (with typical 12 CPU / 48 GiB eval container)
    try:
        ref_rate = estimate_rate_per_second(gpu=default_gpu, cpu=12, memory_mb=49152)
        est_hours_left = round(max(0.0, remaining) / (ref_rate * 3600.0), 2) if ref_rate > 0 else 0.0
    except BudgetError:
        est_hours_left = 0.0

    runs = ledger["runs"]
    recent_runs = runs[-max(0, recent):] if recent > 0 else []

    status: dict[str, Any] = {
        "limit_usd": round(limit, 4),
        "ledger_limit_usd": round(float(ledger["limit_usd"]), 4),
        "env_override_usd": round(env_override, 4) if env_override is not None else None,
        "spent_usd": round(spent, 6),
        "remaining_usd": round(remaining, 6),
        "percent_used": pct_used,
        "total_runs": len(runs),
        "default_gpu": default_gpu,
        "est_default_gpu_hours_remaining": est_hours_left,
        "local_ledger_path": str(resolve_local_ledger_path(local_ledger_path)),
        "volume_ledger_path": f"ora-outputs:/{rel_path}",
        "recent_runs": recent_runs,
    }
    if include_modal_billing:
        status["modal_workspace_billing_mtd"] = fetch_modal_billing_summary()
    return status


def format_budget_status(status: dict[str, Any]) -> str:
    """Format a human-readable budget report for CLI output."""
    lines = [
        "=== Ora Modal Spend Guardrail Status ===",
        f"Spend limit   : ${status['limit_usd']:.2f}"
        + (
            f" (overridden via {BUDGET_ENV_VAR}; persisted ledger limit: ${status['ledger_limit_usd']:.2f})"
            if status.get("env_override_usd") is not None
            else ""
        ),
        f"Tracked spend : ${status['spent_usd']:.4f} ({status['percent_used']:.2f}% used across {status['total_runs']} run(s))",
        f"Remaining     : ${status['remaining_usd']:.4f} (~{status['est_default_gpu_hours_remaining']:.2f}h on {status['default_gpu']})",
        f"Volume ledger : {status['volume_ledger_path']}",
        f"Local mirror  : {status['local_ledger_path']}",
    ]

    mtd = status.get("modal_workspace_billing_mtd")
    if isinstance(mtd, dict):
        lines.append(
            f"Modal MTD bill: ${mtd['total_usd']:.4f} (completed intervals since {mtd['period_start_utc']})"
        )

    recent_runs = status.get("recent_runs") or []
    if recent_runs:
        lines.append("\nRecent runs:")
        lines.append(f"  {'STARTED (UTC)':20s}  {'JOB':20s}  {'GPU':10s}  {'STATUS':16s}  {'ELAPSED':>8s}  {'COST':>9s}")
        for r in recent_runs:
            started = str(r.get("started_at", ""))[:20]
            job = str(r.get("job", ""))[:20]
            gpu = str(r.get("gpu") or "CPU")[:10]
            st = str(r.get("status", ""))[:16]
            elapsed = f"{float(r.get('elapsed_seconds', 0.0)):.1f}s"
            cost = f"${float(r.get('cost_usd', 0.0)):.4f}"
            lines.append(f"  {started:20s}  {job:20s}  {gpu:10s}  {st:16s}  {elapsed:>8s}  {cost:>9s}")
    else:
        lines.append("\nRecent runs: (none recorded yet)")

    return "\n".join(lines)
