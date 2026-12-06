"""All-or-nothing versioned snapshot cache with stale-version fallback.

Upstream mutations (shelf-position / exposure changes or recall-weight changes) alter
the key that identifies a derived snapshot (fused pools, final tie groups).  When the
key changes, the whole snapshot must be rebuilt in one shot: the new key and value are
swapped together only after the producer succeeds.  If the producer fails, nothing is
swapped and the previous snapshot and its tie groups are retained verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class SnapshotOutcome(Generic[T]):
    """Result of a get-or-recompute call, including whether a fallback was used."""

    value: T
    from_cache: bool
    recomputed: bool
    fell_back: bool
    error: str | None


class VersionedSnapshotCache(Generic[T]):
    """Single-slot cache that atomically swaps key+value and retains old version on failure."""

    def __init__(self) -> None:
        self._active_key: str | None = None
        self._active_value: T | None = None
        self._has_value = False
        self.recompute_count = 0
        self.fallback_count = 0
        self.swap_count = 0
        self.last_recompute_error: str | None = None

    def active_key(self) -> str | None:
        return self._active_key

    def has_value(self) -> bool:
        return self._has_value

    def peek(self) -> T | None:
        return self._active_value

    def get_or_recompute(
        self,
        key: str,
        producer: Callable[[], T],
    ) -> SnapshotOutcome[T]:
        """Return the snapshot for ``key``, rebuilding atomically when the key drifts.

        On producer failure the previously published snapshot (key, value and derived
        tie groups) is left completely untouched and reported through ``fell_back``.
        """
        if self._has_value and self._active_key == key:
            return SnapshotOutcome(
                value=self._active_value,  # type: ignore[arg-type]
                from_cache=True,
                recomputed=False,
                fell_back=False,
                error=None,
            )

        try:
            new_value = producer()
        except Exception as exc:  # noqa: BLE001 - deliberate fail-safe retention
            error = f"{type(exc).__name__}: {exc}"
            if self._has_value:
                self.fallback_count += 1
                self.last_recompute_error = error
                return SnapshotOutcome(
                    value=self._active_value,  # type: ignore[arg-type]
                    from_cache=True,
                    recomputed=False,
                    fell_back=True,
                    error=error,
                )
            raise

        # Commit key and value together so readers never observe a torn snapshot.
        self._active_key = key
        self._active_value = new_value
        self._has_value = True
        self.recompute_count += 1
        self.swap_count += 1
        self.last_recompute_error = None
        return SnapshotOutcome(
            value=new_value,
            from_cache=False,
            recomputed=True,
            fell_back=False,
            error=None,
        )

    def metrics(self) -> dict[str, Any]:
        return {
            "recompute_count": self.recompute_count,
            "fallback_count": self.fallback_count,
            "swap_count": self.swap_count,
            "has_value": self._has_value,
            "last_recompute_error": self.last_recompute_error,
        }
