"""Service facade for M7 restock recall audit trail persistence and atomic JSON export.

The service keeps the audit ledger and its final tie-group partition in a versioned
snapshot keyed by the full upstream lineage (policy version + digest) plus the fused
pool, the shelf-position/exposure evidence and the final tie groups.  When an upstream
adjustment (shelf position/re-exposure or recall-weight change) alters that key, the
ledger is rebuilt as one unit and the new key/value are swapped together; if the
rebuild fails, the previous ledger and its tie groups are retained
(``ledger_fallback=True``) instead of persisting a half-written snapshot.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cold_dairy_recall.core.dairy_wal_store import DairyWalStore
from cold_dairy_recall.core.versioned_cache import VersionedSnapshotCache
from cold_dairy_recall.restock_audit_trail.contracts import (
    RestockAuditRecord,
    RestockAuditRequest,
)
from cold_dairy_recall.restock_audit_trail.ledger_writer import (
    export_audit_snapshot,
    fetch_recent_audit_runs,
    persist_audit_to_wal,
    verify_restock_conservation,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _ledger_snapshot_key(request: RestockAuditRequest, export_target: Path | None) -> str:
    """Fingerprint every upstream input that can invalidate the persisted ledger."""
    exposure = sorted(
        (
            item.sku_id,
            item.shelf_tier,
            item.slot_position,
            item.clipped_ips_weight,
            item.smoothed_ctr,
        )
        for item in (
            list(request.debias_result.recommended_items)
            + list(request.debias_result.truncated_items)
        )
    )
    fused = sorted(
        (c.sku_id, c.lot_id, c.fused_rank, round(c.fused_score, 9), c.tie_group_id)
        for c in request.fusion_result.candidates
    )
    payload = {
        "run_id": request.run_id,
        "export": str(export_target) if export_target is not None else None,
        "policy_version": request.cold_chain_state.version,
        "policy_digest": request.cold_chain_state.policy_digest,
        "fused": fused,
        "exposure": exposure,
        "tie_groups": list(request.debias_result.tie_groups),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class RestockAuditTrailService:
    """Verifies candidate conservation, persists audit trails in WAL, and exports atomic JSON."""

    def __init__(self, store: DairyWalStore, default_export_dir: str | Path | None = None) -> None:
        self.store = store
        self.default_export_dir = Path(default_export_dir) if default_export_dir else None
        self._ledger_cache: VersionedSnapshotCache[RestockAuditRecord] = VersionedSnapshotCache()
        self.ledger_recompute_count = 0
        self.ledger_fallback_count = 0

    @property
    def last_recompute_error(self) -> str | None:
        return self._ledger_cache.last_recompute_error

    def _build_record(
        self, request: RestockAuditRequest, export_target: Path | None
    ) -> RestockAuditRecord:
        conservation = verify_restock_conservation(request)
        return RestockAuditRecord(
            run_id=request.run_id,
            store_id=request.store_id,
            batch_id=request.batch_id,
            query=request.query,
            policy_version=request.cold_chain_state.version,
            policy_digest=request.cold_chain_state.policy_digest,
            degraded=request.fusion_result.degraded,
            degraded_reason=request.fusion_result.degraded_reason,
            conservation=conservation,
            approved_restock_list=tuple(
                item.to_dict() for item in request.debias_result.recommended_items
            ),
            rejected_lot_records=tuple(
                item.to_dict() for item in request.filter_result.blocked_lots
            ),
            truncated_overflow=tuple(
                item.to_dict() for item in request.debias_result.truncated_items
            ),
            tie_group_ledger=tuple(request.debias_result.tie_groups),
            export_file=str(export_target) if export_target is not None else None,
            created_at=_utc_now_iso(),
        )

    def record_audit(
        self,
        request: RestockAuditRequest,
        *,
        strict_conservation: bool = False,
    ) -> RestockAuditRecord:
        """Verify conservation invariants, save to WAL, and optionally export atomic JSON."""
        conservation = verify_restock_conservation(request)
        if strict_conservation and not conservation.conservation_ok:
            raise ValueError(
                "Audit conservation violation detected: " + "; ".join(conservation.anomalies)
            )

        export_target: Path | None = None
        if request.export_path:
            export_target = Path(request.export_path)
        elif self.default_export_dir is not None:
            export_target = self.default_export_dir / f"{request.run_id}.json"

        snapshot_key = _ledger_snapshot_key(request, export_target)
        outcome = self._ledger_cache.get_or_recompute(
            snapshot_key, lambda: self._build_record(request, export_target)
        )
        if outcome.recomputed:
            self.ledger_recompute_count += 1
        if outcome.fell_back:
            self.ledger_fallback_count += 1
        record = outcome.value

        # Persist and export exactly the record we intend to serve.  On a failed rebuild
        # the retained previous record is re-persisted unchanged, never a torn snapshot.
        persist_audit_to_wal(self.store, record)
        if export_target is not None:
            export_audit_snapshot(export_target, record)
        return record

    def list_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent audit runs stored in SQLite WAL."""
        return fetch_recent_audit_runs(self.store, limit=limit)

    def ledger_metrics(self) -> dict[str, Any]:
        return {
            "recompute_count": self.ledger_recompute_count,
            "fallback_count": self.ledger_fallback_count,
            "cache": self._ledger_cache.metrics(),
        }
