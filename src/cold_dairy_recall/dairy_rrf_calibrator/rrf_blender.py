"""Scale-invariant RRF & quantile rank fusion engine with tie-group-safe truncation.

Ranking semantics
-----------------

* Within one recall channel, candidates with an *equal* finite score share one
  competition rank (``1, 1, 3, ...``); a candidate is never pushed down merely
  because its ``sku_id`` sorts differently.  This keeps ordinal ranks a pure
  function of the score, so any positive monotonic rescaling (``s -> 1000*s + 500``)
  yields identical ranks and identical fused scores.
* After fusion, candidates that share the same fused score **and** the same
  supporting evidence (identical per-channel ranks) form one tie group.  Every
  member of the group carries the same ``fused_rank``, the group id, its size and
  all member identifiers.  Identifiers are only used to order members *inside* a
  group for stable iteration, never to split a group's rank.
* The candidate pool is truncated by :func:`split_blocks_by_capacity`, so a tie
  group that cannot fit wholly inside ``top_k`` is deferred in its entirety
  instead of being sliced at the boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from cold_dairy_recall.core.tie_grouping import (
    TieGroupBlock,
    build_tie_group_blocks,
    split_blocks_by_capacity,
    summarize_tie_groups,
)
from cold_dairy_recall.dairy_rrf_calibrator.contracts import (
    FusedDairyCandidate,
    RrfCalibratorConfig,
)


@dataclass(frozen=True)
class ChannelEntry:
    """Normalized internal channel hit used purely for rank-based calibration."""

    sku_id: str
    lot_id: str
    raw_score: float


def rank_channel_entries(
    entries: Sequence[ChannelEntry],
) -> tuple[list[tuple[str, str, int]], int]:
    """Sort a channel by descending finite score into competition ranks.

    Equal scores receive equal ranks and the next distinct score jumps past the
    tie (``1, 1, 3``).  Any positive monotonic transformation (e.g.,
    ``s -> 1000*s + 500``) preserves score equality and exact ordinal ranks, which
    guarantees scale invariance while never splitting a tie by identifier.
    """
    valid: list[ChannelEntry] = []
    dropped = 0
    for entry in entries:
        if not math.isfinite(entry.raw_score):
            dropped += 1
            continue
        valid.append(entry)

    # Deduplicate by sku_id keeping highest finite score in the channel
    best_by_sku: dict[str, ChannelEntry] = {}
    for entry in valid:
        existing = best_by_sku.get(entry.sku_id)
        if existing is None or entry.raw_score > existing.raw_score:
            best_by_sku[entry.sku_id] = entry

    ordered = sorted(
        best_by_sku.values(),
        key=lambda item: (-item.raw_score, item.sku_id, item.lot_id),
    )
    ranked: list[tuple[str, str, int]] = []
    competition_rank = 0
    previous_score: float | None = None
    for position, item in enumerate(ordered, start=1):
        if previous_score is None or item.raw_score != previous_score:
            competition_rank = position
            previous_score = item.raw_score
        ranked.append((item.sku_id, item.lot_id, competition_rank))
    return ranked, dropped


def _evidence_key(
    fused_score: float,
    channel_ranks: Mapping[str, int],
) -> tuple[float, int, int, tuple[tuple[str, int], ...]]:
    """Canonical evidence signature in ascending sort order (higher score first).

    Two candidates share this key iff they have the same fused score *and* the same
    supporting evidence (identical per-channel ranks).  The first element negates the
    score so plain ascending sort yields descending score order.
    """
    ordered_ranks = tuple(sorted(channel_ranks.items()))
    min_rank = min(rank for _, rank in ordered_ranks) if ordered_ranks else 0
    return (-fused_score, -len(ordered_ranks), min_rank, ordered_ranks)


def blend_heterogeneous_channels(
    channel_entries: Mapping[str, Sequence[ChannelEntry]],
    channel_weights: Mapping[str, float],
    config: RrfCalibratorConfig,
    top_k: int,
) -> tuple[
    tuple[FusedDairyCandidate, ...],
    bool,
    str,
    int,
    tuple[str, ...],
    tuple[dict[str, object], ...],
]:
    """Fuse arbitrary heterogeneous recall channels via RRF + quantile rank blending.

    Handles strict scale invariance across incommensurable channel scales and safe
    empty/degraded recall semantics without ZeroDivisionError.  Returns the fused
    candidates together with the tie-group summary of the delivered pool.
    """
    config.validate()
    if top_k <= 0:
        return (), True, "NON_POSITIVE_TOP_K", 0, (), ()

    ranked_by_channel: dict[str, list[tuple[str, str, int]]] = {}
    empty_channels: list[str] = []
    total_dropped = 0

    for channel_name, entries in channel_entries.items():
        ranked, dropped = rank_channel_entries(entries)
        total_dropped += dropped
        if ranked:
            ranked_by_channel[channel_name] = ranked
        else:
            empty_channels.append(channel_name)

    active_channels = tuple(sorted(ranked_by_channel.keys()))
    if not active_channels:
        reason = "ALL_SCORES_NON_FINITE" if total_dropped > 0 else "ALL_CHANNELS_EMPTY"
        return (), True, reason, total_dropped, (), ()

    active_weight_sum = math.fsum(
        max(0.0, float(channel_weights.get(ch, 0.0))) for ch in active_channels
    )
    if active_weight_sum <= 0.0:
        norm_weights = {ch: 1.0 / len(active_channels) for ch in active_channels}
    else:
        norm_weights = {
            ch: max(0.0, float(channel_weights.get(ch, 0.0))) / active_weight_sum
            for ch in active_channels
        }

    rrf_acc: dict[str, float] = {}
    quantile_acc: dict[str, float] = {}
    lot_by_sku: dict[str, str] = {}
    ranks_by_sku: dict[str, dict[str, int]] = {}

    k_const = config.k_constant
    for ch_name, ranked_list in ranked_by_channel.items():
        ch_w = norm_weights[ch_name]
        ch_len = len(ranked_list)
        for sku_id, lot_id, rank_idx in ranked_list:
            if sku_id not in lot_by_sku or (lot_by_sku[sku_id] == sku_id and lot_id != sku_id):
                lot_by_sku[sku_id] = lot_id
            ranks_by_sku.setdefault(sku_id, {})[ch_name] = rank_idx
            rrf_term = ch_w / (k_const + float(rank_idx))
            # Scale quantile rank to the same magnitude band as RRF for balanced fusion
            quantile_pos = 1.0 - ((rank_idx - 1.0) / float(max(ch_len, 1)))
            quantile_term = ch_w * quantile_pos / k_const
            rrf_acc[sku_id] = rrf_acc.get(sku_id, 0.0) + rrf_term
            quantile_acc[sku_id] = quantile_acc.get(sku_id, 0.0) + quantile_term

    q_ratio = config.quantile_blend_ratio
    scored_skus: list[tuple[str, float, float, float]] = []
    for sku_id in rrf_acc:
        r_comp = rrf_acc[sku_id]
        q_comp = quantile_acc[sku_id]
        fused = (1.0 - q_ratio) * r_comp + q_ratio * q_comp
        scored_skus.append((sku_id, fused, r_comp, q_comp))

    # Deterministic ordering by evidence only, with an identifier tiebreak purely for
    # stable iteration *within* a group.  The identifier never participates in the group
    # key, so identically-scored/identically-evidenced candidates share one rank.
    scored_skus.sort(
        key=lambda item: (
            _evidence_key(item[1], ranks_by_sku[item[0]]),
            item[0],
            lot_by_sku[item[0]],
        )
    )

    blocks: list[TieGroupBlock[tuple[str, float, float, float]]] = build_tie_group_blocks(
        scored_skus,
        group_key=lambda item: _evidence_key(item[1], ranks_by_sku[item[0]]),
        member_id=lambda item: item[0],
        group_id_prefix="RRF-TG",
    )
    approved_blocks, _overflow_blocks = split_blocks_by_capacity(blocks, top_k)

    fused_candidates_list: list[FusedDairyCandidate] = []
    for block in approved_blocks:
        # Keep the block's internal member order deterministic without affecting rank.
        for sku_id, fused_score, r_comp, q_comp in sorted(
            block.items, key=lambda item: (item[0], lot_by_sku[item[0]])
        ):
            fused_candidates_list.append(
                FusedDairyCandidate(
                    sku_id=sku_id,
                    lot_id=lot_by_sku[sku_id],
                    fused_rank=block.tie_group_rank,
                    fused_score=fused_score,
                    rrf_component=r_comp,
                    quantile_component=q_comp,
                    channel_ranks=ranks_by_sku[sku_id],
                    contributing_channels=tuple(sorted(ranks_by_sku[sku_id].keys())),
                    tie_group_id=block.tie_group_id,
                    tie_group_rank=block.tie_group_rank,
                    tie_group_size=block.tie_group_size,
                    tie_group_members=block.tie_group_members,
                )
            )
    fused_candidates = tuple(fused_candidates_list)

    degraded = bool(empty_channels) or total_dropped > 0
    if empty_channels:
        reason = "PARTIAL_CHANNEL_EMPTY:" + ",".join(sorted(empty_channels))
    elif total_dropped > 0:
        reason = f"DROPPED_NON_FINITE_HITS:{total_dropped}"
    else:
        reason = "OK"

    tie_groups = summarize_tie_groups(fused_candidates, ())
    return fused_candidates, degraded, reason, total_dropped, active_channels, tie_groups
