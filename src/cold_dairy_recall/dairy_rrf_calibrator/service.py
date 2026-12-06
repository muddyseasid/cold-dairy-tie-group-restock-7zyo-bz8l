"""Service facade for M3 heterogeneous RRF calibration with digest-keyed cache invalidation.

Upstream adjustments (cold-chain policy digest drift, recall-weight/config changes) are
detected atomically: when the derived-pool key changes, the whole fused pool (ranking,
tie groups and truncation) is recomputed in one shot and the *new* key and value are
published together.  If the recompute raises, the previously published pool and its tie
groups are retained verbatim (``stale_fallback=True``) rather than exposing a partial or
mixed-version pool.
"""

from __future__ import annotations

import hashlib
import json

from cold_dairy_recall.core.versioned_cache import VersionedSnapshotCache
from cold_dairy_recall.dairy_rrf_calibrator.contracts import (
    RrfCalibratorConfig,
    RrfFusionRequest,
    RrfFusionResult,
)
from cold_dairy_recall.dairy_rrf_calibrator.rrf_blender import (
    ChannelEntry,
    blend_heterogeneous_channels,
)


class DairyRrfCalibratorService:
    """Calibrates heterogeneous dairy recall channels and invalidates pools on digest drift."""

    def __init__(self, default_config: RrfCalibratorConfig | None = None) -> None:
        self.default_config = default_config or RrfCalibratorConfig()
        self.default_config.validate()
        self._cache: VersionedSnapshotCache[RrfFusionResult] = VersionedSnapshotCache()
        self.cache_invalidations: int = 0
        self.cache_hits: int = 0
        # Aliases retained for observability parity with earlier versions.
        self._pool_cache = self._cache
        self._active_policy_digest: str | None = None

    @property
    def stale_fallback_count(self) -> int:
        return self._cache.fallback_count

    @property
    def last_recompute_error(self) -> str | None:
        return self._cache.last_recompute_error

    def _build_cache_key(self, request: RrfFusionRequest, config: RrfCalibratorConfig) -> str:
        payload = {
            "query_signature": request.query_signature,
            "policy_version": request.cold_chain_state.version,
            "policy_digest": request.cold_chain_state.policy_digest,
            "top_k": request.top_k,
            "config": {
                "k_constant": config.k_constant,
                "bm25_weight": config.bm25_weight,
                "graph_weight": config.graph_weight,
                "quantile_blend_ratio": config.quantile_blend_ratio,
            },
            "bm25": [(c.sku_id, c.lot_id, c.rank) for c in request.bm25_candidates],
            "graph": [(c.sku_id, c.lot_id, c.rank) for c in request.flavor_candidates],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _record_digest(self, policy_digest: str) -> None:
        if self._active_policy_digest is not None and self._active_policy_digest != policy_digest:
            self.cache_invalidations += 1
        self._active_policy_digest = policy_digest

    def _compute_pool(
        self,
        request: RrfFusionRequest,
        config: RrfCalibratorConfig,
    ) -> RrfFusionResult:
        state = request.cold_chain_state
        bm25_entries = [
            ChannelEntry(sku_id=c.sku_id, lot_id=c.lot_id, raw_score=c.raw_bm25_score)
            for c in request.bm25_candidates
        ]
        graph_entries = [
            ChannelEntry(sku_id=c.sku_id, lot_id=c.lot_id, raw_score=c.raw_affinity)
            for c in request.flavor_candidates
        ]

        candidates, degraded, reason, dropped, active_channels, tie_groups = (
            blend_heterogeneous_channels(
                channel_entries={
                    "bm25": bm25_entries,
                    "flavor_graph": graph_entries,
                },
                channel_weights={
                    "bm25": config.bm25_weight,
                    "flavor_graph": config.graph_weight,
                },
                config=config,
                top_k=request.top_k,
            )
        )

        return RrfFusionResult(
            candidates=candidates,
            policy_version=state.version,
            policy_digest=state.policy_digest,
            degraded=degraded,
            degraded_reason=reason,
            cache_hit=False,
            dropped_non_finite=dropped,
            active_channels=active_channels,
            tie_groups=tie_groups,
        )

    def fuse(self, request: RrfFusionRequest) -> RrfFusionResult:
        """Fuse BM25 and flavor-graph recall channels with atomic version/digest-aware caching."""
        config = request.config or self.default_config
        config.validate()

        state = request.cold_chain_state
        cache_key = self._build_cache_key(request, config)
        self._record_digest(state.policy_digest)

        outcome = self._cache.get_or_recompute(
            cache_key,
            lambda: self._compute_pool(request, config),
        )
        cached_result = outcome.value

        if outcome.from_cache and not outcome.fell_back:
            self.cache_hits += 1
            return RrfFusionResult(
                candidates=cached_result.candidates,
                policy_version=cached_result.policy_version,
                policy_digest=cached_result.policy_digest,
                degraded=cached_result.degraded,
                degraded_reason=cached_result.degraded_reason,
                cache_hit=True,
                dropped_non_finite=cached_result.dropped_non_finite,
                active_channels=cached_result.active_channels,
                tie_groups=cached_result.tie_groups,
            )

        if outcome.fell_back:
            # Recompute failed: return the retained previous pool untouched so the caller
            # keeps a coherent older version rather than a torn one.
            self.cache_hits += 1
            return RrfFusionResult(
                candidates=cached_result.candidates,
                policy_version=cached_result.policy_version,
                policy_digest=cached_result.policy_digest,
                degraded=cached_result.degraded,
                degraded_reason=cached_result.degraded_reason
                + "|STALE_FALLBACK",
                cache_hit=True,
                dropped_non_finite=cached_result.dropped_non_finite,
                active_channels=cached_result.active_channels,
                tie_groups=cached_result.tie_groups,
            )

        return RrfFusionResult(
            candidates=cached_result.candidates,
            policy_version=cached_result.policy_version,
            policy_digest=cached_result.policy_digest,
            degraded=cached_result.degraded,
            degraded_reason=cached_result.degraded_reason,
            cache_hit=False,
            dropped_non_finite=cached_result.dropped_non_finite,
            active_channels=cached_result.active_channels,
            tie_groups=cached_result.tie_groups,
        )

    def cache_size(self) -> int:
        return 1 if self._cache.has_value() else 0

    def cache_metrics(self) -> dict[str, object]:
        return self._cache.metrics()
