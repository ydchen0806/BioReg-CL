"""BioReg: Biologically-inspired Regularization for Continual Learning.

A modular framework supporting multiple bio-inspired regularization mechanisms
that can be independently enabled and combined via config:
  - importance_mode: how to score parameter importance
  - homeostatic_scaling: global normalization of importance scores
  - metaplasticity: per-parameter adaptive learning rate gating
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .base import BaseContinualLearner


class BioReg(BaseContinualLearner):
    """Biologically-inspired regularization with configurable components.

    Config keys:
        lambda_reg (float): Global regularization strength. Default 1.0.
        importance_mode (str): One of "fisher", "path_integral", "sensitivity".
            Default "fisher".
        homeostatic_scaling (bool): Apply global L2-normalization to importance
            scores per layer. Default False.
        metaplasticity (bool): Scale per-parameter learning rate inversely
            with cumulative consolidation history. Default False.
        meta_decay (float): Decay rate for metaplasticity accumulator.
            Default 0.9.
    """

    def __init__(self, model: nn.Module, device: torch.device, config: dict):
        super().__init__(model, device)
        self.lambda_reg = config.get("lambda_reg", 1.0)
        self.importance_mode = config.get("importance_mode", "fisher")
        self.use_homeostatic = config.get("homeostatic_scaling", False)
        self.use_metaplasticity = config.get("metaplasticity", False)
        self.meta_decay = config.get("meta_decay", 0.9)
        self.fisher_samples = config.get("fisher_samples", 2000)
        self.xi = config.get("xi", 0.1)

        self.prev_params: dict[str, torch.Tensor] = {}
        self.importance: dict[str, torch.Tensor] = {}
        self.consolidation_count: dict[str, torch.Tensor] = {}

        # For path_integral mode
        self._w: dict[str, torch.Tensor] = {}
        self._init_params: dict[str, torch.Tensor] = {}
        self._task_train_set = None

    def training_step(self, x, y, task_id):
        logits = self.model(x)
        ce_loss = F.cross_entropy(logits, y)
        reg_loss = self._compute_regularization()
        loss = ce_loss + self.lambda_reg * reg_loss
        return loss, logits

    def train_task(self, task_id: int, train_set, training_config: dict):
        self._task_train_set = train_set
        if self.importance_mode == "path_integral":
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self._init_params[name] = param.data.clone()
                    self._w[name] = torch.zeros_like(param)
        super().train_task(task_id, train_set, training_config)

    def after_task(self, task_id: int):
        new_importance = self._estimate_importance()

        if self.use_homeostatic:
            new_importance = self._apply_homeostatic_scaling(new_importance)

        for name in new_importance:
            if name in self.importance:
                self.importance[name] = self.importance[name] + new_importance[name]
            else:
                self.importance[name] = new_importance[name]

        if self.use_metaplasticity:
            for name in self.importance:
                if name not in self.consolidation_count:
                    self.consolidation_count[name] = torch.zeros_like(self.importance[name])
                self.consolidation_count[name] = (
                    self.meta_decay * self.consolidation_count[name]
                    + (self.importance[name] > self.importance[name].mean()).float()
                )

        self.prev_params = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def _compute_regularization(self) -> torch.Tensor:
        if not self.prev_params:
            return torch.tensor(0.0, device=self.device)

        reg = torch.tensor(0.0, device=self.device)
        for name, param in self.model.named_parameters():
            if name not in self.prev_params or name not in self.importance:
                continue
            imp = self.importance[name]

            if self.use_metaplasticity and name in self.consolidation_count:
                meta_gate = 1.0 + self.consolidation_count[name]
                imp = imp * meta_gate

            reg += (imp * (param - self.prev_params[name]).pow(2)).sum()
        return reg

    def _estimate_importance(self) -> dict[str, torch.Tensor]:
        dispatch = {
            "fisher": self._importance_fisher,
            "path_integral": self._importance_path_integral,
            "sensitivity": self._importance_sensitivity,
        }
        fn = dispatch.get(self.importance_mode)
        if fn is None:
            raise ValueError(
                f"Unknown importance_mode '{self.importance_mode}'. "
                f"Available: {list(dispatch.keys())}"
            )
        return fn()

    def _importance_fisher(self) -> dict[str, torch.Tensor]:
        """Diagonal Fisher information (same approach as EWC)."""
        fisher = {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        self.model.eval()
        loader = DataLoader(self._task_train_set, batch_size=32, shuffle=True, num_workers=2)
        count = 0

        for x, y in loader:
            if count >= self.fisher_samples:
                break
            x, y = x.to(self.device), y.to(self.device)
            bs = x.size(0)

            self.model.zero_grad()
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.data.pow(2) * bs
            count += bs

        for name in fisher:
            fisher[name] /= max(count, 1)

        self.model.train()
        return fisher

    def _importance_path_integral(self) -> dict[str, torch.Tensor]:
        """Path integral importance (same principle as SI)."""
        importance = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            delta = param.data - self._init_params.get(name, param.data)
            w = self._w.get(name, torch.zeros_like(param))
            imp = w / (delta.pow(2) + self.xi)
            importance[name] = torch.clamp(imp, min=0.0)
        return importance

    def _importance_sensitivity(self) -> dict[str, torch.Tensor]:
        """Output sensitivity importance (same principle as MAS, label-free)."""
        omega = {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        self.model.eval()
        loader = DataLoader(self._task_train_set, batch_size=32, shuffle=True, num_workers=2)
        count = 0

        for x, _ in loader:
            if count >= self.fisher_samples:
                break
            x = x.to(self.device)
            bs = x.size(0)

            self.model.zero_grad()
            output = self.model(x)
            output.pow(2).mean().backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    omega[name] += param.grad.data.abs() * bs
            count += bs

        for name in omega:
            omega[name] /= max(count, 1)

        self.model.train()
        return omega

    @staticmethod
    def _apply_homeostatic_scaling(
        importance: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Normalize importance per layer to unit L2 norm (synaptic scaling analog)."""
        scaled = {}
        for name, imp in importance.items():
            norm = imp.norm() + 1e-8
            scaled[name] = imp / norm
        return scaled
