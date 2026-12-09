"""Stage cursor identity around the existing consumed-cursor implementation.

The full-task implementation and historical cursor-v1 files stay unchanged.
Only a partial-stage worker installs this wrapper, after its own preflight.
"""
from .resume import resumable_type


def stage_resumable_type(native_type, *, prefetch=False, preparation_workers=1, prefetch_shards=1):
    class StageCursor(resumable_type(native_type, prefetch=prefetch,
                                   preparation_workers=preparation_workers,
                                   prefetch_shards=prefetch_shards)):
        def state_dict(self):
            state = super().state_dict()
            identities = []
            for dataset in self.datasets:
                summary = dataset.sampling_summary()
                if "stage_selection" not in summary:
                    raise ValueError("partial-stage cursor requires stage-filtered datasets")
                identity = {key: summary[key] for key in (
                    "stage_selection", "stage_anchor_sha256", "action_delta_indices",
                    "effective_anchors")}
                if summary.get("sampling_mode") == "global_random":
                    # Rank-local shard lengths are rebuilt deterministically
                    # from the restored epoch/rank/world, not world=1 at init.
                    identity["sampling_mode"] = "global_random"
                else:
                    identity["shard_lengths"] = summary["shard_lengths"]
                identities.append(identity)
            state["stage_sampling"] = identities
            return state

        def load_state_dict(self, state):
            # Check before altering the consumed cursor or cancelling prefetch.
            if state.get("stage_sampling") != self.state_dict()["stage_sampling"]:
                raise ValueError("stage selection/registry/anchor identity changed on resume")
            super().load_state_dict(state)

    return StageCursor
