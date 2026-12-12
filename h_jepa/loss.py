import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F


def disable_autocast(device: torch.device):
    """Disable AMP autocast portably across CUDA, CPU, and MPS."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def init_module_weights(m, std=0.02):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (FP32, broadcast A, coalesced STE DDP all_reduce)."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        """
        proj: (T, B, D)
        """
        with disable_autocast(proj.device):
            proj_f = proj.float()
            A = torch.randn(
                proj_f.size(-1),
                self.num_proj,
                device=proj_f.device,
                dtype=torch.float32,
            )
            A = A.div_(A.norm(p=2, dim=0).clamp_min(1e-12))
            is_dist = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
            )
            if is_dist:
                torch.distributed.broadcast(A, src=0)
            x_t = (proj_f @ A).unsqueeze(-1) * self.t.float()
            cos, sin = x_t.cos().mean(-3), x_t.sin().mean(-3)
            n = proj_f.size(-2)
            if is_dist:
                world_size = torch.distributed.get_world_size()
                with torch.no_grad():
                    stacked = torch.stack([cos.detach(), sin.detach()], dim=0)
                    torch.distributed.all_reduce(stacked)
                    stacked.div_(world_size)
                cos = cos + (stacked[0] - cos.detach())
                sin = sin + (stacked[1] - sin.detach())
                n = n * world_size
            err = (cos - self.phi.float()).square() + sin.square()
            statistic = (err @ self.weights.float()) * n
            return statistic.mean()


class InverseDynamicsModel(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.apply(init_module_weights)

    def forward(self, state_t, state_t_plus_1):
        return self.model(torch.cat([state_t, state_t_plus_1], dim=1))


class InverseDynamicsLoss(nn.Module):
    """MSE between the IDM action predicted from (z_t, z_t+1) and the raw action a_t."""

    def __init__(self, idm):
        super().__init__()
        self.idm = idm

    def forward(self, emb, action):
        """
        emb: (B, T, D), action: (B, T, A) or (B, T-1, A)
        """
        pred = self.idm(emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1))
        target = action[:, : emb.size(1) - 1].flatten(0, 1)
        return F.mse_loss(pred, target.detach())
