"""Audit conservation verification, SQLite WAL persistence, and atomic JSON snapshot export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from cold_dairy_recall.core.dairy_wal_store import DairyWalStore, atomic_write_json
from cold_dairy_recall.restock_audit_trail.contracts import (
    AuditConservationReport,
    RestockAuditRecord,
    RestockAuditRequest,
)


def _tie_group_destinations(
    items: Sequence[Any],
    destination: str,
) -> dict[str, set[str]]:
    """Map tie group id -> set of destinations observed for its members."""
    by_group: dict[str, set[str]] = {}
    for item in items:
        group_id = str(getattr(item, "tie_group_id", "") or "")
        if group_id:
            by_group.setdefault(group_id, set()).add(destination)
    return by_group


def verify_tie_group_consistency(request: RestockAuditRequest) -> tuple[bool, int, list[str]]:
    """Verify that no tie group straddles approved and overflow, and members are conserved.

    Rules enforced:
    * Every tie group lands in exactly one destination (``跨截点须同去向``).
    * Every emitted member belongs to its declared group and the group carries the full
      member set; the count of emitted members per group equals ``tie_group_size``.
    * Members sharing a rank never appear with differing ranks in the final ledger.
    """
    anomalies: list[str] = []
    approved = request.debias_result.recommended_items
    overflow = request.debias_result.truncated_items
    destinations = _tie_group_destinations(approved, "approved")
    for group_id, dests in _tie_group_destinations(overflow, "overflow").items():
        destinations.setdefault(group_id, set()).update(dests)

    emitted_by_group: dict[str, list[Any]] = {}
    for item in list(approved) + list(overflow):
        group_id = str(getattr(item, "tie_group_id", "") or "")
        if group_id:
            emitted_by_group.setdefault(group_id, []).append(item)

    for group_id, items in emitted_by_group.items():
        dests = destinations.get(group_id, set())
        if len(dests) > 1:
            anomalies.append(
                f"Tie group {group_id} straddles partitions: {sorted(dests)}"
            )
        declared_size = int(getattr(items[0], "tie_group_size", 1))
        declared_members = set(getattr(items[0], "tie_group_members", ()) or ())
        emitted_members = {str(item.sku_id) for item in items}
        if len(items) != declared_size:
            anomalies.append(
                f"Tie group {group_id} emitted {len(items)} of declared {declared_size} members"
            )
        if declared_members and emitted_members != declared_members:
            anomalies.append(
                f"Tie group {group_id} members {sorted(emitted_members)} do not match "
                f"declared {sorted(declared_members)}"
            )
        ranks = {int(getattr(item, "final_rank", 0)) for item in items}
        if len(ranks) != 1:
            anomalies.append(f"Tie group {group_id} split across ranks {sorted(ranks)}")

    return (not anomalies), len(emitted_by_group), anomalies


def verify_restock_conservation(request: RestockAuditRequest) -> AuditConservationReport:
    """Verify exact candidate conservation and cross-module version/digest consistency."""
    fused_skus = {item.sku_id for item in request.fusion_result.candidates}
    approved_skus = {item.sku_id for item in request.debias_result.recommended_items}
    truncated_skus = {item.sku_id for item in request.debias_result.truncated_items}
    blocked_all_skus = {item.sku_id for item in request.filter_result.blocked_lots}
    blocked_in_fused = fused_skus & blocked_all_skus
    blocked_outside_fused = blocked_all_skus - fused_skus

    anomalies: list[str] = []

    overlap_app_blk = approved_skus & blocked_all_skus
    overlap_app_trn = approved_skus & truncated_skus
    overlap_trn_blk = truncated_skus & blocked_all_skus
    disjoint_ok = not (overlap_app_blk or overlap_app_trn or overlap_trn_blk)
    if overlap_app_blk:
        anomalies.append(f"Blocked SKUs leaked into approved list: {sorted(overlap_app_blk)}")
    if overlap_app_trn:
        anomalies.append(f"SKUs duplicated across approved and truncated: {sorted(overlap_app_trn)}")
    if overlap_trn_blk:
        anomalies.append(f"Blocked SKUs leaked into truncated overflow: {sorted(overlap_trn_blk)}")

    accounted = approved_skus | truncated_skus | blocked_in_fused
    missing_from_accounting = fused_skus - accounted
    unexpected_in_accounting = accounted - fused_skus
    count_ok = (
        len(fused_skus) == (len(approved_skus) + len(blocked_in_fused) + len(truncated_skus))
        and not missing_from_accounting
        and not unexpected_in_accounting
    )
    if missing_from_accounting:
        anomalies.append(f"Fused SKUs unaccounted in output: {sorted(missing_from_accounting)}")
    if unexpected_in_accounting:
        anomalies.append(f"Output SKUs not present in fused pool: {sorted(unexpected_in_accounting)}")

    versions = {
        "cold_chain_state": request.cold_chain_state.version,
        "fusion_result": request.fusion_result.policy_version,
        "filter_result": request.filter_result.policy_version,
        "debias_result": request.debias_result.policy_version,
    }
    digests = {
        "cold_chain_state": request.cold_chain_state.policy_digest,
        "fusion_result": request.fusion_result.policy_digest,
        "filter_result": request.filter_result.policy_digest,
        "debias_result": request.debias_result.policy_digest,
    }
    lineage_ok = len(set(versions.values())) == 1 and len(set(digests.values())) == 1
    if not lineage_ok:
        anomalies.append(f"Cross-module policy lineage mismatch: versions={versions}")

    tie_ok, tie_count, tie_anomalies = verify_tie_group_consistency(request)
    anomalies.extend(tie_anomalies)

    # A rank-cohort is consistent only if every approved/overflow group is intact; a
    # ledger that straddles tie groups must not be declared conservation-ok.
    conservation_ok = disjoint_ok and count_ok and lineage_ok and tie_ok
    return AuditConservationReport(
        unique_fused_candidates=len(fused_skus),
        approved_count=len(approved_skus),
        blocked_in_fused_count=len(blocked_in_fused),
        truncated_count=len(truncated_skus),
        blocked_outside_fused_count=len(blocked_outside_fused),
        disjoint_partitions_ok=disjoint_ok,
        count_conservation_ok=count_ok,
        lineage_consistent_ok=lineage_ok,
        tie_groups_consistent_ok=tie_ok,
        tie_group_count=tie_count,
        conservation_ok=conservation_ok,
        anomalies=tuple(anomalies),
    )


def persist_audit_to_wal(store: DairyWalStore, record: RestockAuditRecord) -> None:
    """Persist an immutable restock audit record into SQLite WAL."""
    payload_str = json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True)
    with store.transaction() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO restock_audit_runs (
                run_id, store_id, batch_id, policy_version, policy_digest,
                unique_candidates, approved_count, blocked_count, truncated_count,
                conservation_ok, degraded, payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.run_id,
                record.store_id,
                record.batch_id,
                record.policy_version,
                record.policy_digest,
                record.conservation.unique_fused_candidates,
                record.conservation.approved_count,
                record.conservation.blocked_in_fused_count,
                record.conservation.truncated_count,
                1 if record.conservation.conservation_ok else 0,
                1 if record.degraded else 0,
                payload_str,
                record.created_at,
            ),
        )


def export_audit_snapshot(export_path: str | Path, record: RestockAuditRecord) -> Path:
    """Write the audit record to disk atomically (temp file + fsync + os.replace)."""
    return atomic_write_json(export_path, record.to_dict())


def fetch_recent_audit_runs(store: DairyWalStore, limit: int = 20) -> list[dict[str, Any]]:
    """Retrieve recent restock audit summaries from SQLite WAL."""
    with store.read_connection() as conn:
        rows = conn.execute(
            """
            SELECT run_id, store_id, batch_id, policy_version, policy_digest,
                   unique_candidates, approved_count, blocked_count, truncated_count,
                   conservation_ok, degraded, created_at, payload_json
            FROM restock_audit_runs
            ORDER BY created_at DESC, run_id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "run_id": str(row["run_id"]),
                    "store_id": str(row["store_id"]),
                    "batch_id": str(row["batch_id"]),
                    "policy_version": int(row["policy_version"]),
                    "policy_digest": str(row["policy_digest"]),
                    "unique_candidates": int(row["unique_candidates"]),
                    "approved_count": int(row["approved_count"]),
                    "blocked_count": int(row["blocked_count"]),
                    "truncated_count": int(row["truncated_count"]),
                    "conservation_ok": bool(row["conservation_ok"]),
                    "degraded": bool(row["degraded"]),
                    "created_at": str(row["created_at"]),
                    "payload": json.loads(row["payload_json"]),
                }
            )
        return results
