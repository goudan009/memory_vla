"""CPU-only absolute-joint configuration and actual processor checks."""
import unittest
from types import SimpleNamespace
from dataclasses import dataclass
from unittest.mock import patch
import sys
import numpy as np

from benchmarks.b1k2026.training.absolute_joint import configure, verify_processor, verify_saved_processor, matching_preflight

class TestAbsoluteJoint(unittest.TestCase):
    def test_retry_keeps_exact_formal_identity(self):
        run = "b1k2026__v0__v00__train010"
        self.assertTrue(matching_preflight(run, run+"__preflight001"))
        self.assertTrue(matching_preflight(run, run+"__preflight002"))
        for attempt in (None, run, run+"__preflight000", run+"__preflight0002",
                        "b1k2026__v0__v00__train011__preflight002",
                        "b1k2026__v0__v02__train010__preflight002"):
            self.assertFalse(matching_preflight(run, attempt))

    def test_copy_only_three_relative_groups(self):
        from enum import Enum
        class Rep(Enum):
            RELATIVE="relative"
            ABSOLUTE="absolute"
        @dataclass
        class Action:
            rep: Rep
            is_gripper: bool=False
            state_key: str|None=None
        keys=["base","torso","left_arm","left_gripper","right_arm","right_gripper"]
        configs=[Action(Rep.RELATIVE if i in (1,2,4) else Rep.ABSOLUTE,i in (3,5),k) for i,k in enumerate(keys)]
        native={"new_embodiment":{"action":SimpleNamespace(modality_keys=keys,delta_indices=list(range(16)),action_configs=configs),"state":{"sentinel":1}}}
        config=SimpleNamespace(modality_configs=native,override_pretraining_statistics=False)
        with patch.dict(sys.modules,{"gr00t.data.types":SimpleNamespace(ActionRepresentation=Rep)}):
            configure(config)
        self.assertTrue(config.override_pretraining_statistics)
        self.assertIs(native["new_embodiment"]["action"].action_configs[1].rep,Rep.RELATIVE)
        self.assertTrue(all(c.rep==Rep.ABSOLUTE for c in config.modality_configs["new_embodiment"]["action"].action_configs))
        self.assertEqual(config.modality_configs["new_embodiment"]["state"],native["new_embodiment"]["state"])
        self.assertEqual([c.is_gripper for c in configs],[c.is_gripper for c in config.modality_configs["new_embodiment"]["action"].action_configs])

    def test_processor_uses_vector_absolute_percentiles(self):
        tag="new_embodiment"
        groups={"torso":4,"left_arm":7,"right_arm":7}
        stats={k:{"q01":[-1.]*d,"q99":[1.]*d} for k,d in groups.items()}
        norms={k:{"min":np.array(v["q01"]),"max":np.array(v["q99"])} for k,v in stats.items()}
        action=SimpleNamespace(action_configs=[SimpleNamespace(rep=SimpleNamespace(value="absolute")) for _ in range(6)])
        proc=SimpleNamespace(use_percentiles=True,clip_outliers=True,use_relative_action=True,
            modality_configs={tag:{"action":action}},statistics={tag:{"action":stats}},
            norm_params={tag:{"action":norms}})
        processor=SimpleNamespace(state_action_processor=proc)
        self.assertEqual(set(verify_processor(processor)),set(groups))
        norms["left_arm"]["min"]=np.zeros((16,7))
        with self.assertRaises(ValueError):
            verify_processor(processor)

    def test_saved_must_match(self):
        action={"modality_keys":["base","torso","left_arm","left_gripper","right_arm","right_gripper"],
                "action_configs":[{"rep":"ABSOLUTE"} for _ in range(6)]}
        pc={"modality_configs":{"new_embodiment":{"action":action}}}
        verify_saved_processor(pc)
        action["action_configs"][2]["rep"]="RELATIVE"
        with self.assertRaises(ValueError):
            verify_saved_processor(pc)
