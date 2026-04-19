import json
import torch
import torch.nn as nn
from typing import Self
from torch import Tensor


class BreakPoint(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 128),
            nn.SELU(),
            nn.Linear(128, 128),
            nn.SELU(),
            nn.Linear(128, 64),
            nn.SELU(),
            nn.Linear(64, 1),
        )
        self.register_buffer("input_min", None)
        self.register_buffer("input_max", None)

    def _normalize(self, x: Tensor) -> Tensor:
        return (x - self.input_min) / (self.input_max - self.input_min + 1e-8)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(self._normalize(x)).squeeze(-1)

    def physics_loss(
        self,
        x_bc: Tensor,
        x_mono: Tensor,
        lambda_bc: float = 0.1,
        lambda_mono: float = 0.1,
        lambda_pos: float = 0.1,
    ) -> Tensor:
        # boundary condition: σ(ε = 0) = 0
        stress_at_zero = self.forward(x_bc)
        l_bc = (stress_at_zero**2).mean()

        # monotonicity: dσ/dε ≥ 0
        x_mono = x_mono.requires_grad_(True)
        stress = self.forward(x_mono)
        grad = torch.autograd.grad(stress.sum(), x_mono, create_graph=True)[0]
        dsigma_depsilon = grad[:, -1]  
        # last input column is strain
        l_mono = torch.relu(-dsigma_depsilon).mean()

        # non-negativity: σ ≥ 0
        l_pos = torch.relu(-stress).mean()

        return lambda_bc * l_bc + lambda_mono * l_mono + lambda_pos * l_pos

    def predict_curve(
        self,
        config: Tensor,
        strain_max: float,
        n_points: int = 500,
    ) -> tuple[Tensor, Tensor]:
        device = self.input_min.device
        strains = torch.linspace(0.0, strain_max, n_points, device=device)
        config_rep = config.to(device).unsqueeze(0).expand(n_points, -1)
        x = torch.cat([config_rep, strains.unsqueeze(1)], dim=1)
        with torch.no_grad():
            stresses = self.forward(x)
        return strains, stresses

    def set_normalizer(self, input_min: Tensor, input_max: Tensor) -> None:
        self.input_min = input_min
        self.input_max = input_max

    def save(self, model_path: str, normalizer_path: str | None = None) -> None:
        # input_min/input_max are registered buffers, so they're in state_dict automatically
        torch.save(self.state_dict(), model_path)
        if normalizer_path is not None:
            with open(normalizer_path, "w") as f:
                json.dump(
                    {
                        "input_min": self.input_min.cpu().tolist(),
                        "input_max": self.input_max.cpu().tolist(),
                    },
                    f,
                )

    @classmethod
    def load(cls, model_path: str, normalizer_path: str | None = None) -> Self:
        model = cls()
        state = torch.load(model_path, weights_only=True, map_location="cpu")
        # pre-register non-None buffers before load_state_dict so the expected keys match.
        if "input_min" in state:
            model.set_normalizer(state["input_min"], state["input_max"])
            model.load_state_dict(state)
        else:
            model.load_state_dict(state, strict=False)
        # json path kept for backward compat (older checkpoints without embedded normalizer)
        if normalizer_path is not None and model.input_min is None:
            with open(normalizer_path) as f:
                stats = json.load(f)
            model.set_normalizer(
                torch.tensor(stats["input_min"]),
                torch.tensor(stats["input_max"]),
            )
        model.eval()
        return model
