"""Shared physical23 control scope; selection is not controller certification."""
from dataclasses import dataclass
from benchmarks.b1k2026.contracts import ACTION_GROUPS, STATE_GROUPS_2026

PARTS = {"base": ("base",), "torso": ("torso",),
         "left": ("left_arm", "left_gripper"), "right": ("right_arm", "right_gripper")}
PRESETS = {"right_only": ("right",), "left_only": ("left",),
           "dual_arm": ("left", "right"), "torso_dual": ("torso", "left", "right"),
           "whole_body": tuple(PARTS)}
EXPECTED_ACTION = {"base": (0,3), "torso": (3,7), "left_arm": (7,14),
                   "left_gripper": (14,15), "right_arm": (15,22), "right_gripper": (22,23)}
EXPECTED_STATE = {"base_qvel": (0,3), "torso": (53,57), "left_arm": (3,10),
                  "left_gripper": (24,26), "right_arm": (28,35), "right_gripper": (49,51)}

@dataclass(frozen=True)
class ControlScope:
    active: tuple[str, ...]

    def __post_init__(self):
        if (not self.active or len(set(self.active)) != len(self.active)
                or any(k not in PARTS for k in self.active)):
            raise ValueError("invalid active physical parts")
        if ACTION_GROUPS != EXPECTED_ACTION or STATE_GROUPS_2026 != EXPECTED_STATE:
            raise ValueError("native physical mapping changed")
        object.__setattr__(self, "active", tuple(k for k in PARTS if k in self.active))

    @classmethod
    def preset(cls, name):
        if name not in PRESETS:
            raise ValueError("unknown scope preset")
        return cls(PRESETS[name])

    @property
    def action_mask(self):
        enabled = {g for p in self.active for g in PARTS[p]}
        return tuple(any(g in enabled and lo <= i < hi for g,(lo,hi) in ACTION_GROUPS.items())
                     for i in range(23))

    @property
    def fixed(self):
        return tuple(p for p in PARTS if p not in self.active)

    def as_dict(self):
        return dict(schema="physical23-control-scope-v1", active=list(self.active),
                    fixed=list(self.fixed), action_mask=list(self.action_mask),
                    active_dim=sum(self.action_mask), state_dim=61,
                    action_dim=23, execution_verified=False,
                    fixed_semantics="base zero velocity; joints hold initial measured position; gripper hold requires verified controller mapping")
