import os
from pathlib import Path
import unittest

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.transforms import ImageTransformConfig, ImageTransforms, ImageTransformsConfig
except ModuleNotFoundError:
    LeRobotDataset = None
    ImageTransformConfig = None
    ImageTransforms = None
    ImageTransformsConfig = None

from benchmarks.b1k2026.act.runtime import IMAGE_SHAPES, OBS_IMAGES, OBS_STATE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(
    os.environ.get(
        "ACT_TEST_DATASET_ROOT",
        PROJECT_ROOT / "outputs/act-workbench-integration/dataset-native-state-v2",
    )
)


def image_transforms():
    return ImageTransforms(
        ImageTransformsConfig(
            enable=True,
            max_num_transforms=1,
            tfs={
                "resize": ImageTransformConfig(
                    weight=1.0,
                    type="Resize",
                    kwargs={"size": [224, 224]},
                )
            },
        )
    )


@unittest.skipUnless(LeRobotDataset is not None, "the pinned LeRobot environment is required")
class ActDatasetDecodeTest(unittest.TestCase):
    def test_real_train_and_validation_frames_match_contract(self):
        expected = {
            "train": (180, 583195),
            "validation": (20, 64360),
        }
        for split, (episodes, frames) in expected.items():
            with self.subTest(split=split):
                dataset = LeRobotDataset(
                    "b1k2026/task40",
                    root=DATASET_ROOT / split,
                    return_uint8=True,
                    video_backend="pyav",
                    image_transforms=image_transforms(),
                )
                self.assertEqual(dataset.num_episodes, episodes)
                self.assertEqual(dataset.num_frames, frames)
                self.assertEqual(dataset.meta.fps, 30)
                self.assertEqual(tuple(dataset.meta.features[OBS_STATE]["shape"]), (25,))
                self.assertEqual(tuple(dataset.meta.features["action"]["shape"]), (23,))
                frame = dataset[0]
                self.assertEqual(tuple(frame[OBS_STATE].shape), (25,))
                self.assertEqual(tuple(frame["action"].shape), (23,))
                for camera_name, camera in zip(IMAGE_SHAPES, OBS_IMAGES):
                    height, width = IMAGE_SHAPES[camera_name]
                    self.assertIn(camera, frame)
                    self.assertEqual(tuple(frame[camera].shape), (3, height, width))
                    self.assertEqual(str(frame[camera].dtype), "torch.uint8")
                self.assertEqual(frame["episode_index"].item(), 0)
                self.assertEqual(frame["source_episode_id"].item(), 8000 if split == "train" else 8180)


if __name__ == "__main__":
    unittest.main()
