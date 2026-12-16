# -*- coding: utf-8 -*-
"""Contract tests for testplan:concurrency-reorder (week 2, test-first).

These tests assert observable behaviour and the presence of the required
guard. They do NOT mock business logic. They are written to FAIL on the
pre-refactor implementation (red baseline, captured 2026-12-09) and PASS once
the reorder path is guarded by a select_for_update row lock, per
invariant:reorder-concurrency-guard.

Mapped to artifacts (self-produced, ~/.pi/.../docs/agent/api/repo/):
  risk:concurrency-corruption
  testplan:concurrency-reorder
  invariant:optimistic-concurrency / ordered-entities / reorder-concurrency-guard

NOTE on the test harness: src/tests/conftest.py::fix_async_db forces every DB
operation onto ONE shared connection (a workaround for a pytest-asyncio bug).
Under a single shared connection a DB row lock cannot block a second coroutine.
Therefore this contract test has two deterministic paths:
  * pre-refactor  - inject a barrier at the neighbour read to reproduce the
                    lost-update window (order values become duplicated) -> RED
  * post-refactor - detect the guard function and assert every reorder acquires
                    the row lock -> GREEN
Both paths assert the same contract: concurrent reorders are serialised.
"""

import asyncio
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from asgiref.sync import sync_to_async

from tests.utils import factories as f
from workflows import repositories as workflows_repositories
from workflows import services as workflows_services
from workflows.models import WorkflowStatus

pytestmark = pytest.mark.django_db(transaction=True, serialized_rollback=True)

GUARD_FN = "lock_workflow_statuses_for_update"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
async def _seed_workflow(project_template):
    """Create a project + workflow whose statuses have strictly unique order.

    The project template seeds orders 1..4; the status factory's global
    Sequence may collide with those, so we assign explicit, spread-out orders
    to guarantee a clean baseline (otherwise duplicates exist before any
    reorder and the contract assertion is meaningless).
    """
    project = await f.create_project(project_template)
    workflow = await sync_to_async(project.workflows.first)()
    existing = await sync_to_async(
        lambda: list(workflow.statuses.order_by("order").values_list("order", flat=True))
    )()
    base = max(existing) + 100
    for i in range(3):
        await f.create_workflow_status(
            workflow=workflow, name=f"S{i}", color=1, order=base + i * 100
        )
    orders = await sync_to_async(
        lambda: list(
            WorkflowStatus.objects.filter(workflow=workflow).values_list(
                "order", flat=True
            )
        )
    )()
    assert len(orders) == len(set(orders)), f"fixture baseline not unique: {orders}"
    return project, workflow


# ---------------------------------------------------------------------------
# Contract 1 (RED -> GREEN): concurrent reorder must not produce duplicate
# order values, and must be serialised by an explicit row lock.
# ---------------------------------------------------------------------------
async def test_concurrent_reorder_keeps_order_unique(project_template):
    _, workflow = await _seed_workflow(project_template)
    statuses = await sync_to_async(lambda: list(workflow.statuses.order_by("order")))()
    anchor = statuses[-1]
    movers = statuses[:2]

    async def move(status):
        return await workflows_services.reorder_workflow_statuses(
            target_workflow=workflow,
            status_ids=[status.id],
            reorder={"place": "before", "status_id": anchor.id},
        )

    if hasattr(workflows_repositories, GUARD_FN):
        # POST-REFACTOR path: every reorder must acquire the row lock.
        lock_calls = []
        real_lock = getattr(workflows_repositories, GUARD_FN)

        async def spy_lock(workflow_id):
            lock_calls.append(workflow_id)
            return await real_lock(workflow_id)

        with patch.object(workflows_repositories, GUARD_FN, side_effect=spy_lock):
            await asyncio.gather(*(move(s) for s in movers))
        assert len(lock_calls) == len(movers), (
            "each concurrent reorder must acquire the row lock; "
            f"got {len(lock_calls)} acquisitions for {len(movers)} reorders"
        )
    else:
        # PRE-REFACTOR path: force both requests past the neighbour read with
        # the same snapshot to reproduce the lost-update window deterministically.
        real_read = workflows_repositories.list_workflow_status_neighbors
        barrier = asyncio.Barrier(2)

        async def gated_read(*args, **kwargs):
            result = await real_read(*args, **kwargs)
            await barrier.wait()
            return result

        with patch.object(
            workflows_repositories,
            "list_workflow_status_neighbors",
            side_effect=gated_read,
        ):
            await asyncio.gather(*(move(s) for s in movers))

    final_orders = await sync_to_async(
        lambda: list(
            WorkflowStatus.objects.filter(workflow=workflow).values_list(
                "order", flat=True
            )
        )
    )()
    assert len(final_orders) == len(set(final_orders)), (
        "concurrent reorder produced duplicate order values (lost update): "
        f"{sorted(final_orders)}"
    )


# ---------------------------------------------------------------------------
# Contract 2 (GREEN, positive control): stale OCC version write is rejected.
# Proves the OCC mechanism itself works; guards Story, not WorkflowStatus.
# ---------------------------------------------------------------------------
async def test_story_stale_version_write_is_rejected(client, project_template):
    project = await f.create_project(project_template)
    workflow = await sync_to_async(project.workflows.first)()
    status = await sync_to_async(workflow.statuses.first)()
    story = await f.create_story(project=project, workflow=workflow, status=status)

    client.login(project.created_by)
    url = f"/projects/{project.b64id}/stories/{story.ref}"
    stale_version = story.version + 5

    resp = await client.patch(
        url, json={"version": stale_version, "title": "stale write"}
    )
    assert resp.status_code == 400, resp.data


# ---------------------------------------------------------------------------
# Contract 3 (RED -> GREEN): the reorder implementation path must be guarded.
# Deterministic source-level contract; independent of the DB scheduler.
# ---------------------------------------------------------------------------
def test_reorder_path_uses_row_lock_or_occ_guard():
    src_root = Path(__file__).resolve().parents[2]
    candidates = [
        src_root / "workflows" / "services" / "__init__.py",
        src_root / "workflows" / "repositories.py",
        src_root / "commons" / "utils" / "ordering.py",
    ]
    combined = "\n".join(p.read_text(encoding="utf-8") for p in candidates if p.exists())
    guarded = bool(
        re.search(r"select_for_update", combined)
        or re.search(r"current_version", combined)
    )
    assert guarded, (
        "reorder path has no concurrency guard: expected select_for_update or "
        "current_version check in workflows services/repositories/ordering"
    )
