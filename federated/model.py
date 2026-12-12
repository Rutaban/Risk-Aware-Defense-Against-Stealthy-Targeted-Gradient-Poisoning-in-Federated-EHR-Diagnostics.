import collections
import torch
import torch.nn as nn


class OncologyMarkerNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def get_parameters(model: nn.Module):
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def set_parameters(model: nn.Module, parameters):
    keys = model.state_dict().keys()
    state_dict = collections.OrderedDict({k: torch.tensor(v) for k, v in zip(keys, parameters)})
    model.load_state_dict(state_dict, strict=True)


def clone_params(parameters):
    return [p.copy() for p in parameters]
