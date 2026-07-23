from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MpiTopology:
    world_size: int
    world_rank: int
    shard_count: int

    @property
    def coordinator_rank(self) -> int:
        return 0

    @property
    def is_coordinator(self) -> bool:
        return self.world_rank == self.coordinator_rank

    @property
    def is_shard_rank(self) -> bool:
        return 1 <= self.world_rank <= self.shard_count

    @property
    def shard_id(self) -> int | None:
        if not self.is_shard_rank:
            return None
        return self.world_rank - 1

    def validate(self) -> None:
        expected = self.shard_count + 1
        if self.world_size != expected:
            raise ValueError(f"Expected world_size={expected} (1 coordinator + {self.shard_count} shards)")

