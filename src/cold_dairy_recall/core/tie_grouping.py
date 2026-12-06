"""Deterministic tie-group construction and capacity-bounded group truncation.

The restock entry point ranks candidates that often share the *same fused score and
the same supporting evidence* (identical per-channel ranks).  Such candidates are a
single cohort: they must share one rank (``同分同秩``) and must never be ordered apart
merely because of their SKU/LOT identifier (``不得因编号拆开``).

This module provides the two primitives shared by M3 (fusion pool), M5 (final shelf
ranking) and M7 (audit ledger):

* :func:`build_tie_group_blocks` -- turn a pre-sorted candidate sequence into
  contiguous tie-group blocks, assigning each block a stable group id, a shared
  competition rank (``1, 1, 3, ...``) and the sorted member identifiers.
* :func:`split_blocks_by_capacity` -- partition blocks into an approved head and a
  deferred overflow tail without ever slicing a tie group.  A group that cannot fit
  wholly inside the finite capacity is deferred *in its entirety*, so a group always
  ends up in exactly one destination (``跨截点须同去向``) and the delivered ranking
  never exceeds the finite shelf capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class TieGroupBlock(Generic[T]):
    """A contiguous cohort of candidates sharing score and evidence."""

    tie_group_id: str
    tie_group_rank: int
    tie_group_size: int
    tie_group_members: tuple[str, ...]
    items: tuple[T, ...]


def build_tie_group_blocks(
    ordered_items: Sequence[T],
    *,
    group_key: Callable[[T], Any],
    member_id: Callable[[T], str],
    group_id_prefix: str = "TG",
) -> list[TieGroupBlock[T]]:
    """Group adjacent equal-key items into tie blocks with competition ranks.

    Precondition: ``ordered_items`` is already sorted so that items sharing the same
    ``group_key`` are contiguous.  Ranking is *competition ranking*: members of a
    block share one 1-based rank and the next block jumps by the block size
    (``1, 1, 3, ...``).  The block id is derived from block order, which is itself a
    pure function of the deterministic sort, so identical inputs re-derive identical
    ids and ranks.
    """
    blocks: list[TieGroupBlock[T]] = []
    idx = 0
    rank = 1
    total = len(ordered_items)
    while idx < total:
        key = group_key(ordered_items[idx])
        end = idx + 1
        while end < total and group_key(ordered_items[end]) == key:
            end += 1
        members = tuple(sorted(member_id(ordered_items[pos]) for pos in range(idx, end)))
        blocks.append(
            TieGroupBlock(
                tie_group_id=f"{group_id_prefix}-{len(blocks) + 1}",
                tie_group_rank=rank,
                tie_group_size=end - idx,
                tie_group_members=members,
                items=tuple(ordered_items[idx:end]),
            )
        )
        rank += end - idx
        idx = end
    return blocks


def flatten_blocks(blocks: Sequence[TieGroupBlock[T]]) -> list[T]:
    """Flatten blocks back into their ordered candidate sequence."""
    return [item for block in blocks for item in block.items]


def split_blocks_by_capacity(
    blocks: Sequence[TieGroupBlock[T]],
    capacity: int,
) -> tuple[list[TieGroupBlock[T]], list[TieGroupBlock[T]]]:
    """Split ordered blocks into approved and overflow partitions by finite capacity.

    A block is approved only when its *whole* size still fits in the remaining
    capacity; a block that cannot fit whole is deferred *in its entirety* so a tie
    group is never sliced at the cutoff (``跨截点须同去向``).  Crucially, deferring an
    oversized block does **not** reserve its slot: iteration continues and later,
    smaller blocks may still fill the remaining finite capacity.  This keeps a large
    leading cohort from crowding out subsequent candidates while occupying a shelf
    slot it could never fully use.

    Ordering is preserved: every approved block precedes every deferred block in the
    original rank order, so no deferred block is leapfrogged by an approved one of a
    *higher* rank -- only later-rank candidates can use capacity left unused by a
    deferred group.
    """
    safe_capacity = max(0, int(capacity))
    approved: list[TieGroupBlock[T]] = []
    overflow: list[TieGroupBlock[T]] = []
    approved_count = 0
    for block in blocks:
        if approved_count + block.tie_group_size <= safe_capacity:
            approved.append(block)
            approved_count += block.tie_group_size
        else:
            overflow.append(block)
    return approved, overflow


def summarize_tie_groups(
    approved_items: Sequence[Any],
    overflow_items: Sequence[Any],
) -> tuple[dict[str, Any], ...]:
    """Summarize the tie groups present in approved and overflow partitions.

    Each summary records the group id, shared rank, members and the single
    destination the group landed in.  Groups whose members straddle the two
    partitions are reported with both destinations so the ledger can flag them.
    """
    by_group: dict[str, dict[str, Any]] = {}
    for destination, items in (("approved", approved_items), ("overflow", overflow_items)):
        for item in items:
            group_id = str(getattr(item, "tie_group_id", "") or "")
            if not group_id:
                continue
            entry = by_group.setdefault(
                group_id,
                {
                    "tie_group_id": group_id,
                    "tie_group_rank": int(
                        getattr(item, "final_rank", getattr(item, "fused_rank", 0))
                    ),
                    "tie_group_size": int(getattr(item, "tie_group_size", 1)),
                    "tie_group_members": list(getattr(item, "tie_group_members", ())),
                    "destinations": set(),
                },
            )
            entry["destinations"].add(destination)
    summaries: list[dict[str, Any]] = []
    for entry in sorted(
        by_group.values(),
        key=lambda row: (row["tie_group_rank"], row["tie_group_id"]),
    ):
        destinations = sorted(entry["destinations"])
        summaries.append(
            {
                "tie_group_id": entry["tie_group_id"],
                "tie_group_rank": entry["tie_group_rank"],
                "tie_group_size": entry["tie_group_size"],
                "tie_group_members": entry["tie_group_members"],
                "destinations": destinations,
                "same_destination": len(destinations) == 1,
            }
        )
    return tuple(summaries)
