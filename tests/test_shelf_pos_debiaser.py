"""Unit tests for M5 shelf_pos_debiaser (IPS/SNIPS chilled cooler position debiasing)."""

from __future__ import annotations

import math
import unittest

from cold_dairy_recall.dairy_rrf_calibrator import FusedDairyCandidate
from cold_dairy_recall.expiry_chain_filter import SurvivingLotRecord
from cold_dairy_recall.shelf_pos_debiaser import (
    ShelfDebiasConfig,
    ShelfDebiasRequest,
    ShelfExposureContext,
    ShelfPosDebiaserService,
)
from cold_dairy_recall.shelf_pos_debiaser.ips_reweighter import (
    compute_clipped_ips_weight,
    estimate_examination_propensity,
)


def _fused(sku_id: str, lot_id: str, rank: int, score: float) -> FusedDairyCandidate:
    return FusedDairyCandidate(
        sku_id=sku_id,
        lot_id=lot_id,
        fused_rank=rank,
        fused_score=score,
        rrf_component=score * 0.7,
        quantile_component=score * 0.3,
        channel_ranks={"bm25": rank},
        contributing_channels=("bm25",),
    )


def _surviving(sku_id: str, lot_id: str, remaining_hours: float = 120.0) -> SurvivingLotRecord:
    return SurvivingLotRecord(
        sku_id=sku_id,
        lot_id=lot_id,
        category="pasteurized_milk",
        truck_id="TRK-OK-01",
        remaining_hours=remaining_hours,
        min_required_hours=36.0,
        hard_cutoff_at="2026-12-08T00:00:00Z",
        stock_units=25,
    )


class TestShelfPosDebiaser(unittest.TestCase):
    """Covers IPS propensity decay, clipping bounds, SNIPS lift, and overflow partitioning."""

    def setUp(self) -> None:
        self.service = ShelfPosDebiaserService()

    def test_lower_shelf_high_conversion_sku_promoted_above_top_shelf_bias(self) -> None:
        # Both SKUs have near-identical fused scores; SKU-LOW sits on bottom tier 4 slot 9
        # with strong conditional CTR (28%), whereas SKU-TOP sits on eye-level tier 1 slot 1 (15%).
        fused = (
            _fused("SKU-TOP", "LOT-T", 1, 0.0160),
            _fused("SKU-LOW", "LOT-L", 2, 0.0156),
        )
        surviving = (_surviving("SKU-TOP", "LOT-T"), _surviving("SKU-LOW", "LOT-L"))
        exposure = {
            "SKU-TOP": ShelfExposureContext("SKU-TOP", shelf_tier=1, slot_position=1, historical_impressions=500, historical_clicks=75),
            "SKU-LOW": ShelfExposureContext("SKU-LOW", shelf_tier=4, slot_position=9, historical_impressions=100, historical_clicks=28),
        }
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=2,
            )
        )
        self.assertEqual([item.sku_id for item in res.recommended_items], ["SKU-LOW", "SKU-TOP"])
        self.assertGreater(
            res.recommended_items[0].clipped_ips_weight,
            res.recommended_items[1].clipped_ips_weight,
        )

    def test_ips_weight_strictly_respects_clipping_bounds(self) -> None:
        cfg = ShelfDebiasConfig(eta=1.2, min_propensity_clip=0.25, max_weight_clip=3.5)
        tiny_prop = estimate_examination_propensity(shelf_tier=4, slot_position=20, eta=cfg.eta)
        self.assertLess(tiny_prop, 0.25)
        w = compute_clipped_ips_weight(tiny_prop, cfg)
        self.assertLessEqual(w, 3.5)
        self.assertGreaterEqual(w, 1.0)

    def test_snips_weights_average_to_one_when_self_normalized(self) -> None:
        fused = (
            _fused("SKU-1", "LOT-1", 1, 0.016),
            _fused("SKU-2", "LOT-2", 2, 0.015),
            _fused("SKU-3", "LOT-3", 3, 0.014),
        )
        surviving = tuple(_surviving(f"SKU-{i}", f"LOT-{i}") for i in (1, 2, 3))
        exposure = {
            "SKU-1": ShelfExposureContext("SKU-1", 1, 1, 300, 45),
            "SKU-2": ShelfExposureContext("SKU-2", 2, 4, 200, 32),
            "SKU-3": ShelfExposureContext("SKU-3", 4, 8, 90, 22),
        }
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=2,
                policy_digest="d2",
                top_k=3,
            )
        )
        mean_snips = sum(item.snips_weight for item in res.recommended_items) / 3.0
        self.assertAlmostEqual(mean_snips, 1.0, places=6)

    def test_top_k_partition_preserves_truncated_overflow_for_conservation(self) -> None:
        fused = tuple(_fused(f"SKU-{i}", f"LOT-{i}", i, 0.02 - 0.001 * i) for i in range(1, 6))
        surviving = tuple(_surviving(f"SKU-{i}", f"LOT-{i}") for i in range(1, 6))
        exposure = {
            f"SKU-{i}": ShelfExposureContext(f"SKU-{i}", 2, i, 100, 15) for i in range(1, 6)
        }
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=3,
            )
        )
        self.assertEqual(len(res.recommended_items), 3)
        self.assertEqual(len(res.truncated_items), 2)
        all_skus = {x.sku_id for x in res.recommended_items} | {x.sku_id for x in res.truncated_items}
        self.assertEqual(len(all_skus), 5)

    def test_zero_impression_cold_start_sku_uses_smoothed_ctr_without_nan(self) -> None:
        fused = (_fused("SKU-NEW", "LOT-NEW", 1, 0.015),)
        surviving = (_surviving("SKU-NEW", "LOT-NEW"),)
        exposure = {"SKU-NEW": ShelfExposureContext("SKU-NEW", 3, 6, 0, 0)}
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=5,
            )
        )
        self.assertEqual(len(res.recommended_items), 1)
        self.assertTrue(math.isfinite(res.recommended_items[0].smoothed_ctr))
        self.assertGreater(res.recommended_items[0].smoothed_ctr, 0.0)

    def test_blocked_skus_absent_from_surviving_lots_are_never_recommended(self) -> None:
        fused = (_fused("SKU-BLOCKED", "LOT-B", 1, 0.02), _fused("SKU-OK", "LOT-OK", 2, 0.015))
        surviving = (_surviving("SKU-OK", "LOT-OK"),)
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku={},
                policy_version=1,
                policy_digest="d1",
                top_k=5,
            )
        )
        self.assertEqual([x.sku_id for x in res.recommended_items], ["SKU-OK"])

    def test_empty_inputs_return_safe_zero_metrics(self) -> None:
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=(),
                surviving_lots=(),
                exposure_by_sku={},
                policy_version=1,
                policy_digest="d1",
                top_k=5,
            )
        )
        self.assertEqual(res.recommended_items, ())
        self.assertEqual(res.truncated_items, ())
        self.assertEqual(res.mean_ips_weight, 0.0)

    def test_equal_score_and_evidence_members_share_final_rank(self) -> None:
        """Same debiased score and evidence -> one rank, one tie group, ids never split it."""
        fused = (
            _fused("SKU-B", "LOT-B", 1, 0.016),
            _fused("SKU-A", "LOT-A", 1, 0.016),
        )
        surviving = (_surviving("SKU-A", "LOT-A"), _surviving("SKU-B", "LOT-B"))
        exposure = {
            "SKU-A": ShelfExposureContext("SKU-A", 2, 1, 100, 20),
            "SKU-B": ShelfExposureContext("SKU-B", 2, 1, 100, 20),
        }
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=5,
            )
        )
        self.assertEqual({item.final_rank for item in res.recommended_items}, {1})
        self.assertEqual({item.tie_group_id for item in res.recommended_items}, {"SHELF-TG-1"})
        self.assertEqual(res.recommended_items[0].tie_group_members, ("SKU-A", "SKU-B"))
        recomputed = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=5,
            )
        )
        self.assertEqual(
            sorted((i.sku_id, i.final_rank) for i in res.recommended_items),
            sorted((i.sku_id, i.final_rank) for i in recomputed.recommended_items),
        )

    def test_tie_group_straddling_cutoff_moves_whole_to_overflow(self) -> None:
        """A group that cannot fit whole is deferred intact and never straddles the cutoff."""
        fused = tuple(
            _fused(f"SKU-{i}", f"LOT-{i}", 1, 0.016) for i in (1, 2, 3)
        )
        surviving = tuple(_surviving(f"SKU-{i}", f"LOT-{i}") for i in (1, 2, 3))
        exposure = {
            f"SKU-{i}": ShelfExposureContext(f"SKU-{i}", 2, 1, 100, 20) for i in (1, 2, 3)
        }
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=2,
            )
        )
        self.assertEqual(res.recommended_items, ())
        self.assertEqual(len(res.truncated_items), 3)
        self.assertEqual({item.tie_group_id for item in res.truncated_items}, {"SHELF-TG-1"})
        group = next(g for g in res.tie_groups if g["tie_group_id"] == "SHELF-TG-1")
        self.assertEqual(group["destinations"], ["overflow"])
        self.assertTrue(group["same_destination"])

    def test_later_group_fills_capacity_when_leading_group_is_oversized(self) -> None:
        """An oversized leading cohort must not occupy a shelf slot it cannot fully use."""
        fused = (
            _fused("SKU-T1", "LOT-T1", 1, 0.020),
            _fused("SKU-T2", "LOT-T2", 1, 0.020),
            _fused("SKU-T3", "LOT-T3", 1, 0.020),
            _fused("SKU-N1", "LOT-N1", 2, 0.010),
        )
        surviving = tuple(_surviving(x.sku_id, x.lot_id) for x in fused)
        exposure = {
            "SKU-T1": ShelfExposureContext("SKU-T1", 2, 1, 100, 20),
            "SKU-T2": ShelfExposureContext("SKU-T2", 2, 1, 100, 20),
            "SKU-T3": ShelfExposureContext("SKU-T3", 2, 1, 100, 20),
            "SKU-N1": ShelfExposureContext("SKU-N1", 2, 1, 100, 20),
        }
        res = self.service.debias(
            ShelfDebiasRequest(
                fused_candidates=fused,
                surviving_lots=surviving,
                exposure_by_sku=exposure,
                policy_version=1,
                policy_digest="d1",
                top_k=2,
            )
        )
        self.assertEqual([item.sku_id for item in res.recommended_items], ["SKU-N1"])
        self.assertEqual(len(res.truncated_items), 3)


if __name__ == "__main__":
    unittest.main()
