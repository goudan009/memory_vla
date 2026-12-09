"""Kinematic tree / calibrated-view residual candidate for GR00T N1.7.

Research module only: the native V0.0 path is unchanged. The caller must
supply the verified 2026 robot topology, action mapping, FK and camera rays
in ONE base frame. Never substitute simulator target poses or normalized
joint values for physical FK. See docs/v1_2/kinematic-spatial-residual.md.
"""
from collections.abc import Sequence
import torch
from torch import nn
from torch.nn import functional as F


class TreeExchange(nn.Module):
    """Bidirectional parent-child messages with physical relative transforms."""
    def __init__(self, width, parents):
        super().__init__()
        child = [i for i, p in enumerate(parents) if p >= 0]
        parent = [parents[i] for i in child]
        self._child, self._parent = tuple(child), tuple(parent)
        self._node_count = len(parents)
        self.register_buffer("child", torch.tensor(child, dtype=torch.long, device="cpu"))
        self.register_buffer("parent", torch.tensor(parent, dtype=torch.long, device="cpu"))
        degree = torch.ones(len(parents), device="cpu")
        for p, c in zip(parent, child):
            degree[p] += 1
            degree[c] += 1
        self.register_buffer("degree", degree)
        self.down = nn.Sequential(nn.Linear(2 * width + 12, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.up = nn.Sequential(nn.Linear(2 * width + 12, width), nn.SiLU(),
                                nn.Linear(width, width))
        self.local = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def restore_static(self, device):
        self.child = torch.tensor(self._child, dtype=torch.long, device=device)
        self.parent = torch.tensor(self._parent, dtype=torch.long, device=device)
        degree = [1] * self._node_count
        for p, c in zip(self._parent, self._child):
            degree[p] += 1
            degree[c] += 1
        self.degree = torch.tensor(degree, dtype=torch.float32, device=device)

    def forward(self, x, relative_pose):
        p, c = x[:, self.parent], x[:, self.child]
        pair = torch.cat((p, c, relative_pose.to(x.dtype)), dim=-1)
        agg = self.local(x)
        agg = agg.index_add(1, self.child, self.down(pair))
        agg = agg.index_add(1, self.parent, self.up(pair))
        return self.norm(x + agg / self.degree[None, :, None].to(x.dtype))


def relative_edges(pose, parents, children):
    """Parent->child 3x4 transform in parent coordinates; FK input in meters."""
    p, c = pose[:, parents].float(), pose[:, children].float()
    rp, rc = p[..., :3, :3], c[..., :3, :3]
    rot = rp.transpose(-1, -2) @ rc
    trans = (rp.transpose(-1, -2) @
             (c[..., :3, 3] - p[..., :3, 3]).unsqueeze(-1)).squeeze(-1)
    return torch.cat((rot.flatten(-2), trans), dim=-1)


class KinematicSpatialResidual(nn.Module):
    """Link/joint/global queries, geometric image attention and FM correction.

    parents: topologically ordered bipartite joint/link nodes; root = -1.
    node_attrs: static node type/axis/joint type/limits/etc, verified by caller.
    action_to_node: explicit mapping per effective action channel; -1 means
    off-tree/global command, e.g. base velocity. Composite gripper command
    mappings must be derived from the actual controller, not inferred.
    """
    def __init__(self, *, parents: Sequence[int], node_attrs: torch.Tensor,
                 action_to_node: Sequence[int], visual_dim: int,
                 hidden_dim: int, dynamic_dim: int, width: int = 128,
                 heads: int = 4, tree_layers: int = 2):
        super().__init__()
        n = len(parents)
        if (n < 2 or parents[0] != -1 or
                any(not 0 <= p < i for i, p in enumerate(parents) if i)):
            raise ValueError("need one root and topologically ordered tree")
        node_attrs = torch.as_tensor(node_attrs, dtype=torch.float32, device="cpu")
        if node_attrs.ndim != 2 or node_attrs.shape[0] != n:
            raise ValueError("node attribute table does not match tree")
        if not action_to_node or any(i < -1 or i >= n for i in action_to_node):
            raise ValueError("invalid action-to-node mapping")
        if min(visual_dim, hidden_dim, dynamic_dim, width, heads, tree_layers) < 1 or width % heads:
            raise ValueError("invalid feature dimensions")
        self.n, self.a, self.width, self.heads = n, len(action_to_node), width, heads
        self.dynamic_dim = dynamic_dim
        self._attrs = tuple(tuple(row) for row in node_attrs.tolist())
        self._mapping = tuple(n if i == -1 else i for i in action_to_node)
        self.register_buffer("node_attrs", node_attrs.clone())
        self.register_buffer("action_to_node", torch.tensor(
            self._mapping, dtype=torch.long, device="cpu"))
        self.node_in = nn.Linear(node_attrs.shape[1] + dynamic_dim + 12, width)
        self.language = nn.Linear(visual_dim, width, bias=False)
        self.global_in = nn.Linear(2 * width, width)
        self.global_update = nn.Linear(2 * width, width)
        self.body_tree = nn.ModuleList(TreeExchange(width, parents) for _ in range(tree_layers))
        self.fused_tree = nn.ModuleList(TreeExchange(width, parents) for _ in range(tree_layers))
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(visual_dim, width, bias=False)
        self.v = nn.Linear(visual_dim, width, bias=False)
        self.qnorm = nn.LayerNorm(width)
        self.vnorm = nn.LayerNorm(visual_dim)
        # Soft learned angular/metric ray relation, NOT hard attention to
        # a projected joint or a claimed 3D object location.
        self.geometry = nn.Sequential(nn.Linear(4, 32), nn.SiLU(),
                                      nn.Linear(32, heads))
        self.fuse = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(),
                                  nn.Linear(width, width))
        self.fuse_norm = nn.LayerNorm(width)
        self.action_id = nn.Embedding(self.a, width)
        self.hidden = nn.Linear(hidden_dim, width)
        self.flow_input = nn.Linear(3, width)
        self.readout = nn.Sequential(nn.Linear(4 * width, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU())
        self.out = nn.Linear(width, 1, bias=False)
        if not self.out.weight.is_meta:
            nn.init.zeros_(self.out.weight)

    @torch.no_grad()
    def reset_fresh_adapter(self):
        """After native meta/HF loading, only for fresh-base candidate.

        Preserve verified topology buffers. Never invoke on a trained/resumed
        candidate; never touch pretrained backbone or action expert weights.
        """
        if any(p.is_meta for p in self.parameters()):
            raise RuntimeError("materialize candidate before reset")
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm, nn.Embedding)):
                m.reset_parameters()
        nn.init.zeros_(self.out.weight)
        # HF can materialize missing checkpoint buffers with empty storage.
        # Restore only deterministic schema buffers from the locked config.
        device = self.out.weight.device
        self.node_attrs = torch.tensor(self._attrs, dtype=torch.float32, device=device)
        self.action_to_node = torch.tensor(self._mapping, dtype=torch.long, device=device)
        for layer in (*self.body_tree, *self.fused_tree):
            layer.restore_static(device)

    def prepare(self, *, visual, image_mask, attention_mask, pose,
                dynamic, ray_origin, ray_direction, ray_valid, body_valid):
        """Compute observation-conditioned graph and vision context ONCE.

        visual [B,S,D]: native contextualized backbone sequence.
        image/attention/ray_valid [B,S]: exact sequence-aligned boolean masks.
        pose [B,N,4,4]: observed joint/link frames from verified FK.
        dynamic [B,N,F]: physical joint state/knownness features, not padded
            processor state interpreted as a transform.
        ray_origin/direction [B,S,3]: camera rays in the same base frame;
            ray directions correspond to actual postprocessed image patches.
        body_valid [B]: false for invalid/missing geometry or native state
            dropout; correction explicitly bypassed rather than guessing.
        """
        if visual.ndim != 3:
            raise ValueError("visual must be [B,S,D]")
        b, s, _ = visual.shape
        expected = (b, s)
        if any(m.shape != expected or m.dtype != torch.bool
               for m in (image_mask, attention_mask, ray_valid)):
            raise ValueError("sequence masks must match native feature sequence")
        if pose.shape != (b, self.n, 4, 4) or dynamic.shape != (b, self.n, self.dynamic_dim):
            raise ValueError("physical node inputs do not match registered tree")
        if ray_origin.shape != (b, s, 3) or ray_direction.shape != (b, s, 3):
            raise ValueError("rays must align one-to-one with native token positions")
        if body_valid.shape != (b,) or body_valid.dtype != torch.bool:
            raise ValueError("body_valid must be bool [B]")
        valid = image_mask & attention_mask & ray_valid
        active = body_valid & valid.any(dim=1)
        # Avoid nonfinite padding and unknown state poisoning a masked row.
        pose = torch.where(body_valid[:, None, None, None], pose,
                           torch.zeros_like(pose))
        dynamic = torch.where(body_valid[:, None, None], dynamic,
                              torch.zeros_like(dynamic))
        dtype = self.node_in.weight.dtype
        attrs = self.node_attrs[None].expand(b, -1, -1).to(dtype)
        frame = pose[..., :3, :].reshape(b, self.n, 12).to(dtype)
        x = self.node_in(torch.cat((attrs, dynamic.to(dtype), frame), dim=-1))
        rel = relative_edges(pose, self.body_tree[0].parent, self.body_tree[0].child)
        text_mask = attention_mask & ~image_mask
        text = torch.where(text_mask[..., None], visual, torch.zeros_like(visual))
        text = text.sum(dim=1) / text_mask.sum(dim=1, keepdim=True).clamp_min(1)
        language = self.language(text.to(dtype))
        for layer in self.body_tree:
            x = layer(x, rel)
        g = self.global_in(torch.cat((x.mean(dim=1), language), dim=-1))
        tokens = torch.cat((x, g[:, None]), dim=1)
        clean = torch.where(valid[..., None], visual, torch.zeros_like(visual))
        clean = self.vnorm(clean.to(dtype))
        dh = self.width // self.heads
        q = self.q(self.qnorm(tokens)).reshape(b, self.n+1, self.heads, dh).transpose(1, 2)
        k = self.k(clean).reshape(b, s, self.heads, dh).transpose(1, 2)
        v = self.v(clean).reshape(b, s, self.heads, dh).transpose(1, 2)
        logits = q.float() @ k.float().transpose(-1, -2) / dh**0.5
        origin = torch.where(valid[..., None], ray_origin, torch.zeros_like(ray_origin)).float()
        direction = torch.where(valid[..., None], ray_direction, torch.zeros_like(ray_direction)).float()
        direction = F.normalize(direction, dim=-1, eps=1e-6)
        offset = pose[:, :, None, :3, 3].float() - origin[:, None]
        distance = offset.norm(dim=-1)
        along = (offset * direction[:, None]).sum(-1)
        cosine = along / distance.clamp_min(1e-6)
        lateral = (offset - along[..., None] * direction[:, None]).norm(dim=-1)
        geom = torch.stack((cosine, torch.log1p(distance), torch.asinh(along),
                            torch.log1p(lateral)), dim=-1)
        bias = self.geometry(geom.to(dtype)).permute(0, 3, 1, 2).float()
        # The global query has no fictitious physical position.
        bias = torch.cat((bias, torch.zeros_like(bias[:, :, :1])), dim=2)
        logits = logits + bias
        logits = logits.masked_fill(~valid[:, None, None], float("-inf"))
        logits = torch.where(active[:, None, None, None], logits, torch.zeros_like(logits))
        weight = logits.softmax(-1).to(v.dtype)
        weight = torch.where((valid & active[:, None])[:, None, None],
                             weight, torch.zeros_like(weight))
        context = (weight @ v).transpose(1, 2).reshape(b, self.n+1, self.width)
        global_context = context[:, -1]
        x = self.fuse_norm(x + self.fuse(torch.cat(
            (x, context[:, :self.n], global_context[:, None].expand(-1, self.n, -1)), dim=-1)))
        for layer in self.fused_tree:
            x = layer(x, rel)
        g = self.global_update(torch.cat((x.mean(dim=1), global_context), dim=-1))
        conditions = torch.cat((x, g[:, None]), dim=1)[:, self.action_to_node]
        return conditions, g, active

    def correct(self, *, hidden, noisy_action, base_velocity, flow_time, prepared):
        """Per-step residual in normalized native flow space, not physical qdot.

        The original DiT supplies time/action-dependent whole-body hidden
        features each denoising step. The observation retrieval is reused.
        Off-tree commands use global context. Padded action columns untouched.
        """
        cond, g, active = prepared
        if (noisy_action.shape != base_velocity.shape or base_velocity.ndim != 3
                or base_velocity.shape[-1] < self.a or hidden.shape[:2] != base_velocity.shape[:2]):
            raise ValueError("native hidden/noisy action/flow shape mismatch")
        b, h, _ = base_velocity.shape
        if flow_time.shape != (b,) or cond.shape != (b, self.a, self.width):
            raise ValueError("flow time or cached condition mismatch")
        dtype = self.hidden.weight.dtype
        flow = torch.stack((noisy_action[..., :self.a], base_velocity[..., :self.a],
                            flow_time[:, None, None].expand(b, h, self.a)), dim=-1)
        z = self.flow_input(flow.to(dtype))
        body = cond[:, None] + self.action_id.weight[None, None]
        body = body.expand(-1, h, -1, -1)
        shared = self.hidden(hidden.to(dtype))[:, :, None].expand(-1, -1, self.a, -1)
        glob = g[:, None, None].expand(-1, h, self.a, -1)
        delta = self.out(self.readout(torch.cat((z, body, shared, glob), dim=-1))).squeeze(-1)
        delta = torch.where(active[:, None, None], delta, torch.zeros_like(delta))
        result = base_velocity[..., :self.a] + delta.to(base_velocity.dtype)
        return torch.cat((result, base_velocity[..., self.a:]), dim=-1)
