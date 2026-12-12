import torch
import torch.nn as nn
from model import OncologyMarkerNet, get_parameters, set_parameters, clone_params


class HospitalClient:
    """One simulated hospital. An honest client trains on its own labels. A
    malicious client first poisons its labels according to its attack's
    flip_mode (see attacks.py) and then lets the attack reshape the update."""

    def __init__(self, cid, X_train, y_train, n_features, malicious: bool = False, attack=None):
        self.cid = cid
        self.X_train = torch.tensor(X_train, dtype=torch.float32)
        self.y_train = torch.tensor(y_train, dtype=torch.float32)
        self.model = OncologyMarkerNet(n_features)
        self.malicious = malicious and attack is not None
        self.attack = attack if malicious else None

    def _training_labels(self):
        y = self.y_train.clone()
        if self.malicious:
            mode = self.attack.flip_mode
            if mode == "invert":
                y = 1.0 - y
            elif mode == "suppress":
                y = torch.zeros_like(y)  # every oncology-positive admission relabeled negative
        return y

    def fit(self, global_params, local_epochs, attack_context=None):
        set_parameters(self.model, global_params)
        pre_update = clone_params(global_params)
        y_train = self._training_labels()

        opt = torch.optim.Adam(self.model.parameters(), lr=0.02)
        n_pos = max(y_train.sum().item(), 1.0)
        n_neg = max(len(y_train) - y_train.sum().item(), 1.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos))
        self.model.train()
        for _ in range(local_epochs):
            opt.zero_grad()
            loss = loss_fn(self.model(self.X_train), y_train)
            loss.backward()
            opt.step()

        post_update = get_parameters(self.model)
        if self.malicious:
            post_update = self.attack.craft(pre_update, post_update, attack_context or {})
        return post_update, len(self.X_train)
