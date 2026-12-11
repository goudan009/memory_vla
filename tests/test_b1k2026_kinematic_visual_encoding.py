import ast
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from benchmarks.b1k2026.kinematic_visual_encoding import (
    KinematicVisualEncoding,
    paired_fk_response_loss,
)
from benchmarks.b1k2026.kinematic_visual_overlay import (
    HAND_LINKS,
    MODEL,
    PROCESSOR,
    hand_poses,
    render,
    visual_model_spec,
)


ROOT = pathlib.Path("/nvme3/projects/GR00T/Isaac-GR00T-n1d7-ace36d9")


class AttrDict(dict):
    __getattr__ = dict.__getitem__


def rendered_apply(source):
    tree = ast.parse(source)
    action_head = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Gr00tN1d7ActionHead"
    )
    method = next(
        node for node in action_head.body
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_kinematic_visual"
    )
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": torch}
    exec(compile(module, "<rendered-action-head>", "exec"), namespace)
    return namespace["_apply_kinematic_visual"]


class FakeProvider:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.link_indices = {
            "base_link": 0,
            "left_gripper_link": 44,
            "right_gripper_link": 46,
        }


class VisualEncodingTests(unittest.TestCase):
    def make_geometry(self, batch=2, seq=5, dim=8):
        visual = torch.randn(batch, seq, dim)
        origin = torch.randn(batch, seq, 3)
        direction = torch.randn(batch, seq, 3)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        image_mask = torch.tensor(
            [[True, True, True, False, False], [True, True, False, False, False]]
        )[:batch, :seq]
        attention_mask = torch.ones(batch, seq, dtype=torch.bool)
        ray_valid = image_mask.clone()
        body_valid = torch.tensor([True, False][:batch])
        hand_pose = torch.eye(4).repeat(batch, 2, 1, 1)
        hand_pose[:, :, :3, 3] = torch.tensor([0.2, -0.1, 0.3])
        return dict(
            visual=visual,
            ray_origin=origin,
            ray_direction=direction,
            ray_valid=ray_valid,
            image_mask=image_mask,
            attention_mask=attention_mask,
            body_valid=body_valid,
            hand_pose=hand_pose,
        )

    def test_zero_output_is_exact_native_identity(self):
        adapter = KinematicVisualEncoding(8, width=4)
        geometry = self.make_geometry()
        with torch.no_grad():
            actual = adapter(**geometry)
        self.assertTrue(torch.equal(actual, geometry["visual"]))

        with torch.no_grad():
            adapter.encoder[-1].weight.fill_(0.01)
            changed = adapter(**geometry)
        self.assertFalse(torch.equal(changed, geometry["visual"]))
        self.assertTrue(torch.equal(changed[1], geometry["visual"][1]))
        self.assertTrue(torch.equal(changed[0, 3], geometry["visual"][0, 3]))

    def test_gradient_exists_only_on_valid_image_tokens(self):
        adapter = KinematicVisualEncoding(8, width=4)
        with torch.no_grad():
            adapter.encoder[-1].weight.fill_(0.01)
        geometry = self.make_geometry()
        geometry["visual"].requires_grad_()
        adapter(**geometry).sum().backward()
        self.assertIsNotNone(adapter.encoder[0].weight.grad)
        self.assertGreater(adapter.encoder[0].weight.grad.abs().sum().item(), 0)
        grad = geometry["visual"].grad
        self.assertGreater(grad[0, 0].abs().sum().item(), 0)
        # Invalid tokens pass through identity, so their feature gradient is
        # one even though the adapter contributes no delta or parameter grad.
        self.assertEqual(grad[1].abs().sum().item(), grad[1].numel())
        self.assertEqual(grad[0, 3].abs().sum().item(), grad[0, 3].numel())

    def test_hand_coordinate_transform_is_explicit(self):
        adapter = KinematicVisualEncoding(8, width=4)
        geometry = self.make_geometry(batch=1, seq=3)
        geometry["image_mask"] = torch.tensor([[True, False, False]])
        geometry["ray_valid"] = geometry["image_mask"].clone()
        geometry["body_valid"] = torch.tensor([True])
        angle = torch.tensor(torch.pi / 2)
        rotation = torch.tensor(
            [[torch.cos(angle), 0.0, torch.sin(angle)],
             [0.0, 1.0, 0.0],
             [-torch.sin(angle), 0.0, torch.cos(angle)]]
        )
        translation = torch.tensor([0.5, -0.2, 0.1])
        geometry["hand_pose"][:, :, :3, :3] = rotation
        geometry["hand_pose"][:, :, :3, 3] = translation
        geometry["ray_origin"][0, 0] = torch.tensor([1.0, 2.0, 3.0])
        geometry["ray_direction"][0, 0] = torch.tensor([0.0, 0.0, 1.0])

        captured = []
        handle = adapter.encoder.register_forward_hook(
            lambda module, inputs, output: captured.append(inputs[0].detach().clone())
        )
        try:
            adapter(**geometry)
        finally:
            handle.remove()
        expected_origin = geometry["ray_origin"][0, 0]
        expected_direction = geometry["ray_direction"][0, 0]
        expected_hand_o = rotation.T @ (expected_origin - translation)
        expected_hand_d = rotation.T @ expected_direction
        expected = torch.cat(
            [expected_origin, expected_direction,
             expected_hand_o, expected_hand_d,
             expected_hand_o, expected_hand_d]
        )
        self.assertTrue(torch.allclose(captured[0][0, 0], expected))

    def test_invalid_rows_are_sanitized_and_zero_ray_is_rejected(self):
        adapter = KinematicVisualEncoding(8, width=4)
        geometry = self.make_geometry(batch=1, seq=3)
        geometry["image_mask"] = torch.tensor([[True, False, False]])
        geometry["ray_valid"] = geometry["image_mask"].clone()
        geometry["body_valid"] = torch.tensor([True])
        geometry["ray_origin"][0, 1] = float("inf")
        geometry["ray_direction"][0, 1] = float("nan")
        with torch.no_grad():
            actual = adapter(**geometry)
        self.assertTrue(torch.equal(actual, geometry["visual"]))

        geometry["ray_direction"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "zero length"):
            adapter(**geometry)

    def test_adapter_state_dict_reload_is_strict(self):
        adapter = KinematicVisualEncoding(8, width=4)
        with torch.no_grad():
            adapter.encoder[-1].weight.fill_(0.125)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "adapter.pt"
            torch.save(adapter.state_dict(), path)
            restored = KinematicVisualEncoding(8, width=4)
            restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
        for key, value in adapter.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)

    def test_adapter_optimizer_state_reload_is_strict(self):
        class Wrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapter = KinematicVisualEncoding(8, width=4)
                self.readout = torch.nn.Linear(8, 1)

        wrapper = Wrapper()
        with torch.no_grad():
            wrapper.adapter.encoder[-1].weight.fill_(0.01)
        optimizer = torch.optim.AdamW(wrapper.parameters(), lr=1e-3)
        visual = torch.randn(2, 5, 8)
        wrapper.adapter(
            visual,
            ray_origin=torch.randn(2, 5, 3),
            ray_direction=torch.nn.functional.normalize(torch.randn(2, 5, 3), dim=-1),
            ray_valid=torch.ones(2, 5, dtype=torch.bool),
            image_mask=torch.ones(2, 5, dtype=torch.bool),
            attention_mask=torch.ones(2, 5, dtype=torch.bool),
            body_valid=torch.ones(2, dtype=torch.bool),
            hand_pose=torch.eye(4).repeat(2, 2, 1, 1),
        )
        wrapper.readout(visual.mean(dim=1)).square().mean().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "state.pt"
            torch.save(
                {"model": wrapper.state_dict(), "optimizer": optimizer.state_dict()},
                path,
            )
            saved = torch.load(path, weights_only=True)
            restored = Wrapper()
            restored.load_state_dict(saved["model"], strict=True)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            restored_optimizer.load_state_dict(saved["optimizer"])
        for key, value in wrapper.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)
        original_state = optimizer.state_dict()["state"]
        restored_state = restored_optimizer.state_dict()["state"]
        self.assertEqual(original_state.keys(), restored_state.keys())
        for index in original_state:
            for key, value in original_state[index].items():
                self.assertTrue(
                    torch.equal(value, restored_state[index][key]),
                    f"optimizer/{index}/{key}",
                )


class PairedFKLossTests(unittest.TestCase):
    def test_loss_uses_pair_differences_and_detaches_expert(self):
        pred = torch.zeros(4, 2, 2, 3, requires_grad=True)
        expert = torch.zeros_like(pred)
        expert[0, :, :, 0] = 0.1
        expert[1, :, :, 0] = 0.3
        expert[2, :, :, 0] = -0.2
        expert[3, :, :, 0] = 0.4
        expert.requires_grad_()
        pairs = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
        valid = torch.ones(2, 2, 2, dtype=torch.bool)
        valid[1, 1, 0] = False
        loss, count = paired_fk_response_loss(
            pred, expert, pairs, valid, scale_m=0.1
        )
        i, j = pairs.unbind(-1)
        error = (pred[i] - pred[j]) - (expert[i] - expert[j])
        masked = torch.where(valid[..., None], error, torch.zeros_like(error))
        expected = (masked / 0.1).square().sum() / (3 * valid.sum())
        self.assertTrue(torch.allclose(loss, expected))
        self.assertEqual(int(count), int(valid.sum()))
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertIsNone(expert.grad)

    def test_empty_pair_mask_is_callers_fail_closed_obligation(self):
        pred = torch.zeros(2, 1, 2, 3)
        expert = torch.zeros_like(pred)
        loss, count = paired_fk_response_loss(
            pred,
            expert,
            torch.empty((0, 2), dtype=torch.long),
            torch.empty((0, 1, 2), dtype=torch.bool),
        )
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(int(count), 0)

    def test_api_does_not_enforce_physical_action_provenance(self):
        # The function contract is a displacement tensor; it cannot tell a
        # clean-action FK displacement from a flow velocity tensor.
        flow_like = torch.randn(2, 3, 2, 3)
        expert = torch.randn_like(flow_like)
        pairs = torch.tensor([[0, 1]], dtype=torch.long)
        valid = torch.ones(1, 3, 2, dtype=torch.bool)
        loss, count = paired_fk_response_loss(flow_like, expert, pairs, valid)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(count), 6)


@unittest.skipUnless(ROOT.is_dir(), "pinned N1.7 source is unavailable")
class OverlayContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = render(ROOT)

    def test_overlay_is_isolated_from_v01_spatial_residual(self):
        model = self.files[MODEL]
        self.assertNotIn("kinematic_spatial", model)
        self.assertEqual(model.count("_apply_kinematic_visual"), 3)
        self.assertIn(
            "backbone_output = self.process_backbone_output(backbone_output)\n"
            "        if self.kinematic_visual is not None:",
            model,
        )
        self.assertIn("visual_geometry = inputs.pop(\"kinematic_visual_geometry\", None)", model)
        self.assertIn(
            "action_inputs[\"kinematic_visual_geometry\"]", model
        )

    def test_rendered_hook_masks_attention_and_state_dropout(self):
        apply = rendered_apply(self.files[MODEL])
        adapter = KinematicVisualEncoding(8, width=4)
        with torch.no_grad():
            adapter.encoder[-1].weight.fill_(0.01)
        head = type("Head", (), {"kinematic_visual": adapter})()
        batch, sequence = 2, 4
        base = torch.randn(batch, sequence, 8)
        image_mask = torch.ones(batch, sequence, dtype=torch.bool)
        ray_valid = image_mask.clone()
        attention_mask = torch.ones(batch, sequence, dtype=torch.bool)
        body_valid = torch.ones(batch, dtype=torch.bool)
        hand_pose = torch.eye(4).repeat(batch, 2, 1, 1)
        geometry = dict(
            ray_origin=torch.randn(batch, sequence, 3),
            ray_direction=torch.nn.functional.normalize(
                torch.randn(batch, sequence, 3), dim=-1
            ),
            ray_valid=ray_valid,
            body_valid=body_valid,
            hand_pose=hand_pose,
        )

        attention_mask[1] = False
        output = AttrDict(
            backbone_features=base.clone(),
            image_mask=image_mask,
            backbone_attention_mask=attention_mask,
        )
        applied = apply(
            head,
            output,
            {
                "kinematic_visual_geometry": geometry,
                "kinematic_visual_image_mask": image_mask,
            },
        )
        self.assertFalse(torch.equal(applied.backbone_features[0], base[0]))
        self.assertTrue(torch.equal(applied.backbone_features[1], base[1]))

        attention_mask[1] = True
        output = AttrDict(
            backbone_features=base.clone(),
            image_mask=image_mask,
            backbone_attention_mask=attention_mask,
        )
        applied = apply(
            head,
            output,
            {
                "kinematic_visual_geometry": geometry,
                "kinematic_visual_image_mask": image_mask,
            },
            torch.tensor([True, False]),
        )
        self.assertTrue(torch.equal(applied.backbone_features[0], base[0]))
        self.assertFalse(torch.equal(applied.backbone_features[1], base[1]))

        with self.assertRaisesRegex(ValueError, "mask differs"):
            apply(
                head,
                output,
                {
                    "kinematic_visual_geometry": geometry,
                    "kinematic_visual_image_mask": ~image_mask,
                },
            )

    def test_hook_runs_after_native_backbone_and_before_cross_attention(self):
        model = self.files[MODEL]
        training = model[
            model.index("    def forward(self, backbone_output: BatchFeature"):
            model.index("    def _encode_features(")
        ]
        inference = model[
            model.index("    def _encode_features("):
            model.index("    @torch.no_grad()\n    def get_action_with_features")
        ]
        for source, call, boundary in (
            (
                training,
                "_apply_kinematic_visual(backbone_output, action_input, do_dropout)",
                "sa_embs = torch.cat",
            ),
            (
                inference,
                "_apply_kinematic_visual(backbone_output, action_input)",
                'return BatchFeature(data={"backbone_features": vl_embeds',
            ),
        ):
            self.assertLess(
                source.index("self.process_backbone_output(backbone_output)"),
                source.index(call),
            )
            self.assertLess(source.index(call), source.index(boundary))

    def test_native_parameter_policy_keeps_visual_adapter_trainable(self):
        model = self.files[MODEL]
        adapter = model.index("self.kinematic_visual = None")
        set_trainable = model.index("self.set_trainable_parameters(", adapter)
        method = model.index("    def set_trainable_parameters(")
        scope = model[method:model.index("    def set_frozen_modules_to_eval_mode", method)]
        self.assertLess(adapter, set_trainable)
        self.assertLess(
            scope.index("for p in self.parameters():"),
            scope.index("if not tune_projector:"),
        )
        self.assertNotIn("kinematic_visual.requires_grad_", scope)

    def test_processor_evidence_uses_the_actual_native_masks(self):
        processor = self.files[PROCESSOR]
        self.assertIn(
            'batch["kinematic_visual_image_mask"] = '
            'batch["input_ids"] == params["image_token_id"]',
            processor,
        )
        self.assertIn('"image_grid_thw": batch["image_grid_thw"]', processor)
        self.assertIn(
            '"kinematic_image_mask": batch["kinematic_visual_image_mask"]',
            processor,
        )
        self.assertIn(
            'batch_evidence({\n'
            '                "kinematic_geometry": batch["kinematic_visual_geometry"],',
            processor,
        )

    def test_visual_spec_uses_verified_hand_links_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = pathlib.Path(tmp) / "geometry.json"
            manifest.write_bytes(b"verified geometry")
            provider = FakeProvider(manifest)
            spec = visual_model_spec(provider, width=96)
        self.assertEqual(tuple(spec["hand_links"]), HAND_LINKS)
        self.assertEqual(spec["width"], 96)
        self.assertEqual(
            spec["geometry_manifest_sha256"],
            __import__("hashlib").sha256(b"verified geometry").hexdigest(),
        )

    def test_hand_pose_selection_is_by_provider_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = pathlib.Path(tmp) / "geometry.json"
            manifest.write_bytes(b"verified geometry")
            provider = FakeProvider(manifest)
            pose = np.repeat(np.eye(4, dtype=np.float32)[None], 47, axis=0)
            pose[44, :3, 3] = [1, 2, 3]
            pose[46, :3, 3] = [4, 5, 6]
            selected = hand_poses(provider, [{"pose": pose}])
        self.assertEqual(selected.shape, (1, 2, 4, 4))
        np.testing.assert_allclose(selected[0, 0, :3, 3], [1, 2, 3])
        np.testing.assert_allclose(selected[0, 1, :3, 3], [4, 5, 6])


if __name__ == "__main__":
    unittest.main()
