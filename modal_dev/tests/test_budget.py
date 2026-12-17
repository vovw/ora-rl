"""Unit tests for the fail-closed Modal spend-limit guardrail (`modal_dev/budget.py`)."""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from modal_dev import budget


class FakeVolume:
    """In-memory duck-typed stand-in for `modal.Volume`."""

    def __init__(self, initial_files: dict[str, bytes] | None = None, *, fail_read: Exception | None = None) -> None:
        self.files: dict[str, bytes] = dict(initial_files or {})
        self.fail_read = fail_read
        self.reloads = 0
        self.commits = 0

    def read_file(self, path: str):
        if self.fail_read is not None:
            raise self.fail_read
        norm = path.lstrip("/")
        if norm not in self.files:
            raise FileNotFoundError(f"No such file: {path}")
        data = self.files[norm]
        # Yield in two chunks to exercise streaming concatenation.
        mid = len(data) // 2
        if mid:
            yield data[:mid]
        yield data[mid:]

    @contextmanager
    def batch_upload(self, force: bool = False):
        files = self.files

        class _Batch:
            def put_file(self, fileobj: Any, remote_path: str) -> None:
                norm = remote_path.lstrip("/")
                if not force and norm in files:
                    raise FileExistsError(norm)
                raw = fileobj.read()
                files[norm] = raw if isinstance(raw, bytes) else raw.encode("utf-8")

        yield _Batch()

    def reload(self) -> None:
        self.reloads += 1

    def commit(self) -> None:
        self.commits += 1


def _ledger_with_spend(spent_usd: float, *, limit_usd: float = 50.0, run_id: str = "seed-run") -> dict[str, Any]:
    ledger = budget.empty_ledger(limit_usd=limit_usd)
    if spent_usd > 0:
        ledger["runs"].append(
            {
                "run_id": run_id,
                "job": "prior_run",
                "gpu": "H100",
                "cpu": 12.0,
                "memory_mb": 49152,
                "is_sandbox": False,
                "rate_per_sec": 0.001455,
                "elapsed_seconds": spent_usd / 0.001455,
                "cost_usd": spent_usd,
                "status": "completed",
                "started_at": "2026-12-16T00:00:00Z",
                "ended_at": "2026-12-16T01:00:00Z",
                "note": "",
            }
        )
    return ledger


# ---------------------------------------------------------------------------
# 1. GPU parsing & per-second pricing
# ---------------------------------------------------------------------------
def test_pricing_table_covers_all_required_gpus():
    required = {"H100", "H200", "B200", "A100-80GB", "A100-40GB", "L40S", "L4", "T4"}
    assert required.issubset(set(budget.GPU_RATES_PER_SEC))
    for gpu_name in required:
        assert budget.GPU_RATES_PER_SEC[gpu_name] > 0.0
    # Strict monotonic ordering for major tiers
    assert budget.GPU_RATES_PER_SEC["B200"] > budget.GPU_RATES_PER_SEC["H200"]
    assert budget.GPU_RATES_PER_SEC["H200"] > budget.GPU_RATES_PER_SEC["H100"]
    assert budget.GPU_RATES_PER_SEC["H100"] > budget.GPU_RATES_PER_SEC["A100-80GB"]
    assert budget.GPU_RATES_PER_SEC["A100-80GB"] > budget.GPU_RATES_PER_SEC["A100-40GB"]
    assert budget.GPU_RATES_PER_SEC["L40S"] > budget.GPU_RATES_PER_SEC["L4"] > budget.GPU_RATES_PER_SEC["T4"]


def test_multi_gpu_parsing_and_pricing():
    assert budget.parse_gpu_spec("H100") == ("H100", 1)
    assert budget.parse_gpu_spec("H100:2") == ("H100", 2)
    assert budget.parse_gpu_spec("a100_80gb:4!") == ("A100-80GB", 4)
    assert budget.parse_gpu_spec(None) == (None, 0)
    assert budget.parse_gpu_spec("") == (None, 0)

    r1 = budget.estimate_rate_per_second(gpu="H100", cpu=0, memory_mb=0)
    r2 = budget.estimate_rate_per_second(gpu="H100:2", cpu=0, memory_mb=0)
    assert math.isclose(r2, 2.0 * r1, rel_tol=1e-9)

    # Fallback list picks the most expensive GPU fail-closed.
    assert budget.parse_gpu_spec(["L4", "H200", "H100"]) == ("H200", 1)
    assert budget.parse_gpu_spec("H100,H100:2") == ("H100", 2)


def test_unknown_or_invalid_gpu_fails_closed():
    for bad in ("RTX9999", "H100:0", "H100:-2", "H100:abc", "H100:1:2"):
        with pytest.raises(budget.BudgetError):
            budget.parse_gpu_spec(bad)


def test_sandbox_applies_3x_cpu_and_memory_multiplier():
    fn_rate = budget.estimate_rate_per_second(gpu="H100", cpu=12, memory_mb=65536, is_sandbox=False)
    sb_rate = budget.estimate_rate_per_second(gpu="H100", cpu=12, memory_mb=65536, is_sandbox=True)
    gpu_only = budget.GPU_RATES_PER_SEC["H100"]
    cpu_mem_base = 12 * budget.CPU_RATE_PER_CORE_SEC + 64 * budget.MEMORY_RATE_PER_GIB_SEC
    assert math.isclose(fn_rate, gpu_only + cpu_mem_base, rel_tol=1e-9)
    assert math.isclose(sb_rate, gpu_only + 3.0 * cpu_mem_base, rel_tol=1e-9)
    assert sb_rate > fn_rate


# ---------------------------------------------------------------------------
# 2. Fail-closed cap enforcement & timeout clamping
# ---------------------------------------------------------------------------
def test_default_budget_is_50_usd(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    ledger = budget.empty_ledger()
    assert ledger["limit_usd"] == 50.0
    assert budget.effective_limit_usd(ledger) == 50.0


def test_refuses_launch_when_spent_reaches_or_exceeds_limit(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    for spent in (50.0, 52.5):
        ledger = _ledger_with_spend(spent, limit_usd=50.0)
        with pytest.raises(budget.BudgetExceededError):
            budget.plan_budget(
                job="smoke_test",
                ledger=ledger,
                gpu="H100",
                cpu=8,
                memory_mb=32768,
                requested_timeout_seconds=1200,
            )


def test_refuses_launch_when_remaining_cannot_cover_min_seconds(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    # 1x H100 + 8 CPU + 32 GiB is ~$0.001368/s -> 30s costs ~$0.041.
    # Leaving only $0.02 must refuse to launch.
    ledger = _ledger_with_spend(49.98, limit_usd=50.0)
    with pytest.raises(budget.BudgetExceededError):
        budget.plan_budget(
            job="eval_trial",
            ledger=ledger,
            gpu="H100",
            cpu=8,
            memory_mb=32768,
            requested_timeout_seconds=3600,
            min_seconds=30,
        )


def test_timeout_clamping_never_exceeds_remaining_budget(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    ledger = _ledger_with_spend(45.0, limit_usd=50.0)  # $5.00 remaining
    plan = budget.plan_budget(
        job="run_cmd",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=65536,
        requested_timeout_seconds=12 * 3600,  # 12h requested (~$64)
    )
    assert plan.was_clamped is True
    assert plan.timeout_seconds < 12 * 3600
    assert plan.timeout_seconds == plan.max_affordable_seconds
    assert plan.max_total_cost_usd <= 5.0 + 1e-6
    # One more second would breach the remaining $5.00 budget.
    assert (plan.timeout_seconds + 1) * plan.rate_per_sec > 5.0


def test_sandbox_timeout_clamping_respects_3x_cpu_ram(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    ledger = _ledger_with_spend(40.0, limit_usd=50.0)  # $10 remaining
    plan_fn = budget.plan_budget(
        job="run_cmd",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=65536,
        requested_timeout_seconds=10 * 3600,
        is_sandbox=False,
    )
    plan_sb = budget.plan_budget(
        job="sandbox",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=65536,
        requested_timeout_seconds=10 * 3600,
        is_sandbox=True,
    )
    assert plan_sb.was_clamped is True
    assert plan_sb.timeout_seconds < plan_fn.timeout_seconds
    assert plan_sb.max_total_cost_usd <= 10.0 + 1e-6


def test_env_budget_override_and_invalid_env_fails_closed(monkeypatch):
    ledger = _ledger_with_spend(12.0, limit_usd=50.0)

    monkeypatch.setenv(budget.BUDGET_ENV_VAR, "10.0")
    with pytest.raises(budget.BudgetExceededError):
        budget.plan_budget(
            job="smoke_test",
            ledger=ledger,
            gpu="H100",
            cpu=8,
            memory_mb=32768,
            requested_timeout_seconds=600,
        )

    for bad in ("not-a-number", "-5", "nan", "inf", "-inf"):
        monkeypatch.setenv(budget.BUDGET_ENV_VAR, bad)
        with pytest.raises(budget.BudgetError):
            budget.effective_limit_usd(ledger)


# ---------------------------------------------------------------------------
# 3. Parallel worker budget splitting (`eval_suite_parallel`)
# ---------------------------------------------------------------------------
def test_parallel_worker_budget_splitting(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    ledger = _ledger_with_spend(30.0, limit_usd=50.0)  # $20 remaining
    plan_1 = budget.plan_budget(
        job="eval_trial",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=49152,
        requested_timeout_seconds=4 * 3600,
        workers=1,
    )
    plan_4 = budget.plan_budget(
        job="eval_suite_parallel",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=49152,
        requested_timeout_seconds=4 * 3600,
        workers=4,
    )
    assert plan_4.workers == 4
    assert math.isclose(plan_4.per_worker_budget_usd, 5.0, rel_tol=1e-6)
    assert plan_4.was_clamped is True
    # 4 workers running to full clamped timeout still stay <= $20 remaining
    assert plan_4.max_total_cost_usd <= 20.0 + 1e-6
    assert 4 * plan_4.timeout_seconds * plan_4.rate_per_sec <= 20.0 + 1e-6
    assert plan_4.timeout_seconds <= plan_1.timeout_seconds // 4 + 1
    assert len({plan_4.worker_run_id(i) for i in range(4)}) == 4


def test_parallel_workers_refused_when_split_below_min_seconds(monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    # 1x H100 + 12 CPU + 48 GiB is ~$0.001455/s -> 30s = ~$0.0437 per worker.
    # $0.10 remaining covers 1 worker (~68s), but CANNOT cover 4 workers (needs ~$0.175).
    ledger = _ledger_with_spend(49.90, limit_usd=50.0)
    plan_1 = budget.plan_budget(
        job="eval_trial",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=49152,
        requested_timeout_seconds=3600,
        workers=1,
        min_seconds=30,
    )
    assert plan_1.timeout_seconds >= 30

    with pytest.raises(budget.BudgetExceededError):
        budget.plan_budget(
            job="eval_suite_parallel",
            ledger=ledger,
            gpu="H100",
            cpu=12,
            memory_mb=49152,
            requested_timeout_seconds=3600,
            workers=4,
            min_seconds=30,
        )


# ---------------------------------------------------------------------------
# 4. Ledger persistence, merging, volume sync, and corruption handling
# ---------------------------------------------------------------------------
def test_ledger_persistence_and_merge_deduplicates_by_run_id(tmp_path: Path):
    local_path = tmp_path / ".modal_spend_ledger.json"
    vol = FakeVolume()

    l1 = budget.empty_ledger(50.0)
    l1 = budget.upsert_run_entry(
        l1,
        run_id="run-a",
        job="smoke_test",
        gpu="H100",
        cpu=8,
        memory_mb=32768,
        is_sandbox=False,
        elapsed_seconds=100.0,
        status="completed",
        started_at="2026-12-16T01:00:00Z",
    )
    budget.write_local_ledger(l1, local_path)

    # Remote volume has run-a (with slightly higher elapsed time) + run-b.
    l2 = budget.empty_ledger(50.0)
    l2 = budget.upsert_run_entry(
        l2,
        run_id="run-a",
        job="smoke_test",
        gpu="H100",
        cpu=8,
        memory_mb=32768,
        is_sandbox=False,
        elapsed_seconds=120.0,
        status="completed",
        started_at="2026-12-16T01:00:00Z",
    )
    l2 = budget.upsert_run_entry(
        l2,
        run_id="run-b",
        job="eval_trial",
        gpu="H100:2",
        cpu=12,
        memory_mb=49152,
        is_sandbox=False,
        elapsed_seconds=60.0,
        status="completed",
        started_at="2026-12-16T02:00:00Z",
    )
    budget.write_volume_ledger(vol, l2)

    merged = budget.sync_ledgers(volume=vol, local_ledger_path=local_path)
    assert len(merged["runs"]) == 2
    by_id = {r["run_id"]: r for r in merged["runs"]}
    assert by_id["run-a"]["elapsed_seconds"] == 120.0
    assert by_id["run-b"]["gpu"] == "H100:2"
    expected_total = by_id["run-a"]["cost_usd"] + by_id["run-b"]["cost_usd"]
    assert math.isclose(budget.total_spent_usd(merged), expected_total, rel_tol=1e-7)

    # Local mirror was updated with the merged state.
    reloaded = budget.read_local_ledger(local_path)
    assert reloaded is not None
    assert len(reloaded["runs"]) == 2


def test_corrupted_ledger_fails_closed(tmp_path: Path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json")
    with pytest.raises(budget.LedgerCorruptedError):
        budget.read_local_ledger(bad_json)

    neg_cost = tmp_path / "neg.json"
    neg_cost.write_text(
        json.dumps(
            {
                "version": 1,
                "limit_usd": 50.0,
                "runs": [{"run_id": "x", "cost_usd": -1.0}],
            }
        )
    )
    with pytest.raises(budget.LedgerCorruptedError):
        budget.read_local_ledger(neg_cost)

    vol = FakeVolume(fail_read=RuntimeError("network unreachable"))
    with pytest.raises(budget.BudgetError):
        budget.read_volume_ledger(vol)


def test_clamp_decorator_timeout_safe_on_exhausted_or_corrupt(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    local_path = tmp_path / "ledger.json"

    # $1 remaining -> H100 + 8 CPU + 32 GiB (~$0.001368/s) => ~730s
    budget.write_local_ledger(_ledger_with_spend(49.0, limit_usd=50.0), local_path)
    clamped = budget.clamp_decorator_timeout(
        3600, gpu="H100", cpu=8, memory_mb=32768, local_ledger_path=local_path
    )
    assert 600 <= clamped <= 800

    # Exhausted budget -> returns tiny valid fallback without crashing import.
    budget.write_local_ledger(_ledger_with_spend(50.0, limit_usd=50.0), local_path)
    assert (
        budget.clamp_decorator_timeout(
            3600, gpu="H100", cpu=8, memory_mb=32768, local_ledger_path=local_path
        )
        == budget.DECORATOR_MIN_TIMEOUT_SECONDS
    )

    # Corrupted ledger -> returns tiny valid fallback without crashing import.
    local_path.write_text("CORRUPT")
    assert (
        budget.clamp_decorator_timeout(
            3600, gpu="H100", cpu=8, memory_mb=32768, local_ledger_path=local_path
        )
        == budget.DECORATOR_MIN_TIMEOUT_SECONDS
    )


# ---------------------------------------------------------------------------
# 5. Guard context managers, sandbox reservation, and status/set commands
# ---------------------------------------------------------------------------
def test_local_budget_guard_records_on_success_and_failure(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    local_path = tmp_path / ".modal_spend_ledger.json"
    vol = FakeVolume()

    with budget.local_budget_guard(
        "smoke_test",
        gpu="H100",
        cpu=8,
        memory_mb=32768,
        requested_timeout_seconds=1200,
        volume=vol,
        local_ledger_path=local_path,
    ) as plan:
        assert plan.timeout_seconds == 1200
        time.sleep(0.02)

    with pytest.raises(RuntimeError, match="boom"):
        with budget.local_budget_guard(
            "eval_trial",
            gpu="H100",
            cpu=12,
            memory_mb=49152,
            requested_timeout_seconds=1200,
            volume=vol,
            local_ledger_path=local_path,
        ):
            time.sleep(0.02)
            raise RuntimeError("boom")

    local_ledger = budget.read_local_ledger(local_path)
    vol_ledger = budget.read_volume_ledger(vol)
    assert local_ledger is not None and vol_ledger is not None
    assert len(local_ledger["runs"]) == 2
    assert len(vol_ledger["runs"]) == 2
    statuses = {r["job"]: r["status"] for r in local_ledger["runs"]}
    assert statuses == {"smoke_test": "completed", "eval_trial": "failed"}
    assert all(r["cost_usd"] > 0.0 for r in local_ledger["runs"])


def test_container_budget_guard_commits_on_failure_and_blocks_over_cap(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    vol_ledger_path = tmp_path / "_budget" / "ledger.json"
    vol = FakeVolume()

    with pytest.raises(ValueError, match="training diverged"):
        with budget.container_budget_guard(
            "run_cmd",
            run_id="cont-run-1",
            gpu="H100",
            cpu=12,
            memory_mb=65536,
            timeout_seconds=600,
            volume_ledger_path=vol_ledger_path,
            outputs_vol=vol,
        ):
            time.sleep(0.02)
            raise ValueError("training diverged")

    assert vol.reloads >= 1
    assert vol.commits == 1
    saved = budget.read_local_ledger(vol_ledger_path)
    assert saved is not None
    assert len(saved["runs"]) == 1
    assert saved["runs"][0]["run_id"] == "cont-run-1"
    assert saved["runs"][0]["status"] == "failed"
    assert saved["runs"][0]["cost_usd"] > 0.0

    # Exhaust budget and verify container_budget_guard refuses to execute body.
    budget.write_local_ledger(_ledger_with_spend(50.0, limit_usd=50.0), vol_ledger_path)
    ran = False
    with pytest.raises(budget.BudgetExceededError):
        with budget.container_budget_guard(
            "run_cmd",
            run_id="cont-run-2",
            gpu="H100",
            cpu=12,
            memory_mb=65536,
            timeout_seconds=600,
            volume_ledger_path=vol_ledger_path,
            outputs_vol=vol,
        ):
            ran = True
    assert ran is False


def test_sandbox_reservation_and_settlement(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    local_path = tmp_path / ".modal_spend_ledger.json"
    vol = FakeVolume()

    ledger = budget.empty_ledger(50.0)
    plan = budget.plan_budget(
        job="sandbox",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=65536,
        requested_timeout_seconds=4 * 3600,
        is_sandbox=True,
    )
    started_at = budget.utc_now_iso()
    reserved = budget.reserve_sandbox_budget(
        plan=plan,
        sandbox_id="sb-test123",
        started_at=started_at,
        volume=vol,
        local_ledger_path=local_path,
    )
    assert math.isclose(budget.total_spent_usd(reserved), plan.max_total_cost_usd, rel_tol=1e-5)

    # Settle after early bootstrap failure -> replaces reservation with small actual cost.
    settled = budget.settle_sandbox_run(
        plan=plan,
        sandbox_id="sb-test123",
        elapsed_seconds=5.0,
        status="failed",
        started_at=started_at,
        note="bootstrap failed",
        volume=vol,
        local_ledger_path=local_path,
    )
    assert len(settled["runs"]) == 1
    assert settled["runs"][0]["status"] == "failed"
    assert settled["runs"][0]["elapsed_seconds"] == 5.0
    assert budget.total_spent_usd(settled) < 0.05


def test_budget_set_and_status_formatting(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    local_path = tmp_path / ".modal_spend_ledger.json"
    vol = FakeVolume()

    updated = budget.set_budget_limit(35.0, volume=vol, local_ledger_path=local_path)
    assert updated["limit_usd"] == 35.0
    assert budget.read_volume_ledger(vol)["limit_usd"] == 35.0

    status = budget.get_budget_status(
        volume=vol,
        local_ledger_path=local_path,
        default_gpu="H100",
        include_modal_billing=False,
    )
    assert status["limit_usd"] == 35.0
    assert status["spent_usd"] == 0.0
    assert status["remaining_usd"] == 35.0
    rendered = budget.format_budget_status(status)
    assert "$35.00" in rendered
    assert "Ora Modal Spend Guardrail Status" in rendered


def test_container_budget_guard_enforces_deadline_and_records_timeout(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    vol_ledger_path = tmp_path / "_budget" / "ledger.json"
    vol = FakeVolume()

    with pytest.raises(budget.BudgetTimeoutError):
        with budget.container_budget_guard(
            "long_run",
            run_id="timeout-run-1",
            gpu="H100",
            cpu=8,
            memory_mb=32768,
            timeout_seconds=1,
            volume_ledger_path=vol_ledger_path,
            outputs_vol=vol,
            min_seconds=1,
        ):
            time.sleep(3.0)

    assert vol.commits == 1
    saved = budget.read_local_ledger(vol_ledger_path)
    assert saved is not None
    assert saved["runs"][0]["run_id"] == "timeout-run-1"
    assert saved["runs"][0]["status"] == "timeout"
    assert saved["runs"][0]["elapsed_seconds"] >= 0.9


def test_multi_gpu_clamping_and_zero_budget_override(monkeypatch):
    # $10 remaining on H100:2 (~$8.58/hr + CPU/RAM -> ~$9.6/hr) clamps 12h down to ~1h.
    monkeypatch.delenv(budget.BUDGET_ENV_VAR, raising=False)
    ledger = _ledger_with_spend(40.0, limit_usd=50.0)
    plan_1x = budget.plan_budget(
        job="run_cmd",
        ledger=ledger,
        gpu="H100",
        cpu=12,
        memory_mb=65536,
        requested_timeout_seconds=12 * 3600,
    )
    plan_2x = budget.plan_budget(
        job="run_cmd",
        ledger=ledger,
        gpu="H100:2",
        cpu=12,
        memory_mb=65536,
        requested_timeout_seconds=12 * 3600,
    )
    assert plan_2x.gpu == "H100:2"
    assert plan_2x.was_clamped is True
    assert plan_2x.timeout_seconds < plan_1x.timeout_seconds
    assert plan_2x.max_total_cost_usd <= 10.0 + 1e-6

    # ORA_MODAL_BUDGET_USD=0 refuses launch even on an empty ledger.
    monkeypatch.setenv(budget.BUDGET_ENV_VAR, "0")
    with pytest.raises(budget.BudgetExceededError):
        budget.plan_budget(
            job="smoke_test",
            ledger=budget.empty_ledger(),
            gpu="T4",
            cpu=2,
            memory_mb=4096,
            requested_timeout_seconds=60,
        )
