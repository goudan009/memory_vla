"""Run with the pinned native GR00T environment; no real video/GPU required."""
import unittest
from types import SimpleNamespace

try:
    import numpy as np
    from benchmarks.b1k2026.training.stage_sampling import StageFilteredDataset
except ImportError:
    StageFilteredDataset = None
from benchmarks.b1k2026.stages import StageRegistry


@unittest.skipIf(StageFilteredDataset is None, "pinned native GR00T environment required")
class NativeStageSamplingTest(unittest.TestCase):
    def test_native_sharding_filtered_domain(self):
        registry = StageRegistry(dict(schema_version=1,task_id=40,dataset_revision="fixture",
            annotation_revision="fixture",task_prompt="task",
            stages=[dict(stage_id=x,label=x) for x in ("a","b","c")],
            episodes=[dict(source_episode_id=100+i,length=30,occurrences=[
                dict(stage_id=x,occurrence_id=x,start=j*10,end=(j+1)*10)
                for j,x in enumerate(("a","b","c"))]) for i in range(2)]))
        d = StageFilteredDataset.__new__(StageFilteredDataset)
        d.stage_registry=registry
        d.stage_selection=registry.select(["a","c"])
        d._stage_building=False
        d._building_anchors=False
        d.observation_stride=2
        d.sampling_phase=0
        d.modality_configs={"action":SimpleNamespace(delta_indices=[0,1,2])}
        d.episode_loader=SimpleNamespace(episode_lengths=[30,30],
            episodes_metadata=[{"episode_index":100},{"episode_index":101}],
            get_episode_length=lambda i:30)
        d.action_horizon=3
        d.dataset_path="fixture"
        d.rng=np.random.default_rng(42)
        d.shard_size=3
        d.episode_sampling_rate=0.5
        d.shard_dataset()
        actual={i:[] for i in range(2)}
        for shard in d.sharded_episodes:
            for i,indices in shard:
                actual[int(i)].extend(int(x) for x in indices)
        for values in actual.values():
            self.assertEqual(sorted(values),[0,2,4,6,20,22,24,26])
        summary=d.sampling_summary()
        self.assertEqual(summary["effective_anchors"],16)
        self.assertEqual(sum(summary["shard_lengths"]),16)
        self.assertEqual(summary["stride1_anchors"],32)
        self.assertEqual(len(summary["stage_anchor_sha256"]),64)


if __name__=="__main__":
    unittest.main()
