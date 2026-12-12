import tempfile
import unittest

import torch

try:
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
except ModuleNotFoundError:
    lerobot_available = False
else:
    lerobot_available = True

from benchmarks.b1k2026.act import CHUNK_SIZE, N_ACTION_STEPS


@unittest.skipUnless(lerobot_available, "the pinned LeRobot environment is required")
class OfficialActContractTest(unittest.TestCase):
    def _configuration(self):
        input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(25,)),
            "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            "observation.images.left_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            "observation.images.right_wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        }
        output_features = {
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(23,)),
        }
        return ACTConfig(
            input_features=input_features,
            output_features=output_features,
            chunk_size=CHUNK_SIZE,
            n_action_steps=N_ACTION_STEPS,
            temporal_ensemble_coeff=None,
            vision_backbone="resnet18",
            pretrained_backbone_weights=None,
            dim_model=64,
            dim_feedforward=128,
            n_heads=4,
            n_encoder_layers=1,
            n_decoder_layers=1,
            n_vae_encoder_layers=1,
            latent_dim=16,
            device="cpu",
        )

    def _stats(self):
        stats = {
            "observation.state": {
                "mean": torch.zeros(25),
                "std": torch.ones(25),
            },
            "action": {
                "mean": torch.linspace(-0.5, 0.5, 23),
                "std": torch.linspace(0.5, 1.5, 23),
            },
        }
        for key in (
            "observation.images.head",
            "observation.images.left_wrist",
            "observation.images.right_wrist",
        ):
            stats[key] = {
                "mean": torch.zeros(3, 1, 1),
                "std": torch.ones(3, 1, 1),
            }
        return stats

    def test_official_forward_backward_chunk_and_save_load(self):
        config = self._configuration()
        policy = ACTPolicy(config)
        batch = {
            "observation.state": torch.randn(1, 25),
            "observation.images.head": torch.rand(1, 3, 64, 64),
            "observation.images.left_wrist": torch.rand(1, 3, 64, 64),
            "observation.images.right_wrist": torch.rand(1, 3, 64, 64),
            "action": torch.randn(1, CHUNK_SIZE, 23),
            "action_is_pad": torch.zeros(1, CHUNK_SIZE, dtype=torch.bool),
        }
        policy.train()
        loss, losses = policy.forward(batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIn("l1_loss", losses)
        self.assertTrue(any(parameter.grad is not None for parameter in policy.parameters()))

        policy.eval()
        self.assertEqual(tuple(policy.predict_action_chunk(batch).shape), (1, CHUNK_SIZE, 23))
        action = policy.select_action(batch)
        self.assertEqual(tuple(action.shape), (1, 23))
        policy.reset()
        self.assertEqual(len(policy._action_queue), 0)

        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            dataset_stats=self._stats(),
        )
        with tempfile.TemporaryDirectory() as temporary:
            policy.save_pretrained(temporary)
            preprocessor.save_pretrained(temporary)
            postprocessor.save_pretrained(temporary)
            loaded = ACTPolicy.from_pretrained(temporary, strict=True)
            self.assertEqual(loaded.config.chunk_size, CHUNK_SIZE)
            self.assertEqual(loaded.config.n_action_steps, N_ACTION_STEPS)
            loaded.eval()
            self.assertEqual(tuple(loaded.predict_action_chunk(batch).shape), (1, CHUNK_SIZE, 23))

    def test_official_action_postprocessor_is_identical_for_full_chunk_and_step_slices(self):
        from lerobot.policies.factory import make_pre_post_processors

        config = self._configuration()
        _, postprocessor = make_pre_post_processors(
            config,
            dataset_stats=self._stats(),
        )
        normalized = torch.arange(CHUNK_SIZE * 23, dtype=torch.float32).reshape(
            1, CHUNK_SIZE, 23
        ) / 100

        whole_chunk = postprocessor(normalized)
        step_by_step = torch.stack(
            [
                postprocessor(normalized[:, index, :])
                for index in range(CHUNK_SIZE)
            ],
            dim=1,
        )

        self.assertEqual(tuple(whole_chunk.shape), (1, CHUNK_SIZE, 23))
        self.assertTrue(torch.equal(whole_chunk, step_by_step))


class EvaluatorObservationContractTest(unittest.TestCase):
    def test_evaluator_observation_mapping_and_tensor_shapes(self):
        from benchmarks.b1k2026.act import runtime

        observation = {
            runtime.EVALUATOR_PROPRIO: torch.arange(61, dtype=torch.float32).unsqueeze(0),
            **{
                key: torch.full(
                    (1, *runtime.EVALUATOR_IMAGE_SHAPES[camera], 4),
                    128,
                    dtype=torch.uint8,
                )
                for camera, key in runtime.EVALUATOR_CAMERAS.items()
            },
        }
        selected = runtime.evaluator_observation(observation)
        self.assertEqual(tuple(selected["observation.state"].shape), (25,))
        for camera, key in zip(runtime.IMAGE_SHAPES, runtime.OBS_IMAGES):
            height, width = runtime.EVALUATOR_IMAGE_SHAPES[camera]
            self.assertEqual(tuple(selected[key].shape), (3, height, width))
            self.assertEqual(selected[key].dtype, torch.float32)
            self.assertAlmostEqual(float(selected[key].min()), 128 / 255)
            self.assertLessEqual(float(selected[key].max()), 1.0)

    def test_evaluator_observation_rejects_unverified_wire_resolution(self):
        from benchmarks.b1k2026.act import runtime

        observation = {
            runtime.EVALUATOR_PROPRIO: torch.zeros(61),
            **{
                key: torch.zeros(480, 480, 3, dtype=torch.uint8)
                for key in runtime.EVALUATOR_CAMERAS.values()
            },
        }
        with self.assertRaisesRegex(ValueError, "verified B1K-2026 wire size"):
            runtime.evaluator_observation(observation)

    def test_predict_chunk_delegates_batch_and_postprocesses_the_full_chunk_once(self):
        from benchmarks.b1k2026.act import runtime

        class Pipeline:
            def __init__(self):
                self.shape = None

            def __call__(self, value):
                self.shape = {
                    key: tuple(tensor.shape)
                    for key, tensor in value.items()
                    if isinstance(tensor, torch.Tensor)
                }
                return {
                    key: tensor.unsqueeze(0) if isinstance(tensor, torch.Tensor) else tensor
                    for key, tensor in value.items()
                }

        class Policy:
            def predict_action_chunk(self, batch):
                self.batch = batch
                return torch.zeros((1, CHUNK_SIZE, 23))

            def reset(self):
                pass

        class Postprocessor:
            def __init__(self):
                self.shapes = []

            def __call__(self, value):
                self.shapes.append(tuple(value.shape))
                return value

        preprocessor = Pipeline()
        postprocessor = Postprocessor()
        adapter = runtime.OfficialACTRuntime(
            Policy(), preprocessor, postprocessor, checkpoint=__file__, device="cpu"
        )
        observation = {
            runtime.EVALUATOR_PROPRIO: torch.arange(61, dtype=torch.float32).unsqueeze(0),
            **{
                key: torch.zeros(
                    1,
                    *runtime.EVALUATOR_IMAGE_SHAPES[camera],
                    4,
                    dtype=torch.uint8,
                )
                for camera, key in runtime.EVALUATOR_CAMERAS.items()
            },
        }
        actions = adapter.predict_chunk(observation)
        self.assertEqual(tuple(actions.shape), (1, CHUNK_SIZE, 23))
        self.assertEqual(preprocessor.shape[runtime.OBS_STATE], (25,))
        for camera, key in zip(runtime.IMAGE_SHAPES, runtime.OBS_IMAGES):
            height, width = runtime.EVALUATOR_IMAGE_SHAPES[camera]
            self.assertEqual(preprocessor.shape[key], (3, height, width))
        self.assertEqual(postprocessor.shapes, [(1, CHUNK_SIZE, 23)])

if __name__ == "__main__":
    unittest.main()
