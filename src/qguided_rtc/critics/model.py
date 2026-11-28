"""Chunk-level Q-function ensemble for a frozen VLA (AGF / QPILOTS critic; reading notes:
`references/notes/critic_training_qgf_agf.md`).

Stated in the papers (AGF App. B.2.1, Fig. 2a; QPILOTS App. C.1, Eq. 12):
  * ensemble of 10 Q-functions, each a 4-layer CNN encoder followed by an MLP (hidden 128, 128, 128)
  * pixel input: two views (agent view + wrist) at 64 x 64; robot state (AGF); clean action chunk
  * pessimistic aggregation Q̄ = mean_j Q_j − ρ std_j Q_j with ρ = 0.5
Our choices (not stated): DrQ-style encoder layout (32 channels, 3x3, stride 2 then 1, linear to 50 + LayerNorm +
tanh), the two views stacked on the channel axis, LayerNorm + ReLU in the MLP, population std over members, images
resized with antialiased bilinear interpolation, inputs = exactly the tensors SmolVLA receives (images in [0, 1],
state normalised by the policy's own statistics, actions in the policy's normalised action space).

Members are evaluated in parallel (grouped convolutions / batched matmuls), each with its own parameters.
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class CriticConfig:
    n_members: int = 10
    image_size: int = 64
    n_views: int = 2
    state_dim: int = 8
    action_horizon: int = 25  # executed prefix of the chunk the critic scores (s for synchronous execution)
    action_dim: int = 7  # real action dims of the chunk (SmolVLA pads to 32 internally)
    channels: int = 32
    feature_dim: int = 50
    hidden: tuple[int, ...] = (128, 128, 128)
    use_action: bool = True  # False -> state-value control model V(s) (same pipeline, no action input)
    pessimism: float = 0.5

    def to_dict(self) -> dict:
        return {**asdict(self), "hidden": list(self.hidden)}


def preprocess_images(images: Tensor, size: int) -> Tensor:
    """(B, V, 3, H, W) in [0, 1] (or uint8) -> (B, 3V, size, size) float, centred at 0."""
    if images.dtype == torch.uint8:
        images = images.float() / 255.0
    b, v, c, h, w = images.shape
    x = images.reshape(b * v, c, h, w)
    if (h, w) != (size, size):
        x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.reshape(b, v * c, size, size) - 0.5


def random_shift(x: Tensor, pad: int = 4) -> Tensor:
    """DrQ augmentation: replicate-pad and randomly crop back (one shift per sample)."""
    b, _, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    base = torch.stack(torch.meshgrid(arange, arange, indexing="xy"), dim=-1)[None].expand(b, h, w, 2)
    shift = torch.randint(0, 2 * pad + 1, (b, 1, 1, 2), device=x.device).float() * 2.0 / (h + 2 * pad)
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


class EnsembleLinear(nn.Module):
    def __init__(self, n: int, fan_in: int, fan_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, fan_in, fan_out))
        self.bias = nn.Parameter(torch.zeros(n, 1, fan_out))
        bound = 1.0 / fan_in**0.5  # nn.Linear's default init (kaiming_uniform with a = sqrt(5)), per member
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:  # (E, B, in) -> (E, B, out)
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleLayerNorm(nn.Module):
    def __init__(self, n: int, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n, 1, dim))
        self.bias = nn.Parameter(torch.zeros(n, 1, dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, x.shape[-1:]) * self.weight + self.bias


class ChunkCritic(nn.Module):
    def __init__(self, cfg: CriticConfig):
        super().__init__()
        self.cfg = cfg
        n, c, cin = cfg.n_members, cfg.channels, 3 * cfg.n_views
        convs, size = [], cfg.image_size
        for i in range(4):  # 4-layer CNN; groups = members, so each member has its own filters
            stride = 2 if i == 0 else 1
            convs.append(nn.Conv2d((cin if i == 0 else c) * n, c * n, 3, stride=stride, groups=n))
            size = (size - 3) // stride + 1
        self.convs = nn.ModuleList(convs)
        self.conv_out = c * size * size
        self.proj = EnsembleLinear(n, self.conv_out, cfg.feature_dim)
        self.proj_norm = EnsembleLayerNorm(n, cfg.feature_dim)
        in_dim = cfg.feature_dim + cfg.state_dim + (cfg.action_horizon * cfg.action_dim if cfg.use_action else 0)
        layers, dims = [], [in_dim, *cfg.hidden]
        for a, b in zip(dims[:-1], dims[1:], strict=True):
            layers += [EnsembleLinear(n, a, b), EnsembleLayerNorm(n, b)]
        self.mlp = nn.ModuleList(layers)
        self.head = EnsembleLinear(n, dims[-1], 1)
        self.to(memory_format=torch.channels_last)  # grouped convs are ~8x faster in NHWC on the V100 (cuDNN)

    def encode(self, images: Tensor, state: Tensor) -> Tensor:
        """images (B, 3V, S, S) preprocessed, state (B, state_dim) -> per-member observation features (E, B, F + state)."""
        n = self.cfg.n_members
        x = images.repeat(1, n, 1, 1).contiguous(memory_format=torch.channels_last)
        for conv in self.convs:
            x = F.relu(conv(x))
        b = x.shape[0]
        x = x.reshape(b, n, self.conv_out).transpose(0, 1)
        feat = torch.tanh(self.proj_norm(self.proj(x)))
        return torch.cat([feat, state[None].expand(n, -1, -1)], dim=-1)

    def q_from_features(self, feats: Tensor, actions: Tensor | None) -> Tensor:
        """feats (E, B, F) from `encode`, actions (B, h, A) normalised -> Q (E, B)."""
        x = feats
        if self.cfg.use_action:
            a = actions.reshape(actions.shape[0], -1)
            x = torch.cat([x, a[None].expand(self.cfg.n_members, -1, -1)], dim=-1)
        for i in range(0, len(self.mlp), 2):
            x = F.relu(self.mlp[i + 1](self.mlp[i](x)))
        return self.head(x)[..., 0]

    def forward(self, images: Tensor, state: Tensor, actions: Tensor | None) -> Tensor:
        return self.q_from_features(self.encode(images, state), actions)

    def aggregate(self, qs: Tensor) -> Tensor:
        """Pessimistic ensemble value Q̄ = mean − ρ·std over members (population std)."""
        return qs.mean(0) - self.cfg.pessimism * qs.std(0, correction=0)


def load_critic(path, device="cpu", which: str = "target") -> ChunkCritic:
    """Load a trained critic checkpoint (`which`: 'target' = EMA weights used for guidance, or 'online')."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = CriticConfig(**{**ckpt["critic_config"], "hidden": tuple(ckpt["critic_config"]["hidden"])})
    critic = ChunkCritic(cfg).to(device)
    critic.load_state_dict(ckpt[f"{which}_state_dict"])
    critic.eval().requires_grad_(False)
    return critic
