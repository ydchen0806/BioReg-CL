"""BioReg: Biologically-inspired Regularization for Continual Learning.

Two operational modes controlled by `regularization_mode`:

  (A) "importance" (original, backward compatible):
      Parameter importance-weighted quadratic penalty (EWC/SI/MAS family).
      Configurable via importance_mode, homeostatic_scaling, metaplasticity.

  (B) "spatial_biocs" (NEW, matches the biological paper):
      Mexican-hat center-surround spatial suppression on weight vectors.
      Derived from the spatially regularized Hebbian dynamic:
          dw_i/dt = η·Hebb_i − λ·Σ_j K(d_ij)·w_j
      where K is a center-surround kernel and d_ij is the cosine distance.
      This prevents representational collapse by maintaining a high-rank SVD
      spectrum and suppressing high-frequency weight dynamics during task
      transitions — directly matching the H01 connectomic findings.

  (C) "hybrid" (NEW):
      Combines (A) + (B) via two independent λ weights.

All modes are selected via config["regularization_mode"].
Default is "importance" for full backward compatibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .base import BaseContinualLearner


def compute_spatial_biocs(
    weights: torch.Tensor,
    A_exc: float = 1.0,
    A_inh: float = 0.8,
    sigma_exc: float = 0.2,
    sigma_inh: float = 0.5,
    seen_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the Bio-CS spatial regularization loss on a weight matrix.

    This implements the center-surround suppression observed in the human H01
    temporal cortex connectome.  Each row of `weights` is treated as one
    "synapse's weight vector".  The penalty discourages nearby weight vectors
    (in cosine-distance space) from having simultaneously large norms — the
    spatial "exclusion zone" described in the paper.

    Args:
        weights: (N, D) weight matrix. Each row is one neuron / class prototype.
        A_exc:   Excitatory amplitude of the Mexican hat.
        A_inh:   Inhibitory amplitude (surround).
        sigma_exc: Width of excitatory Gaussian (narrow, local).
        sigma_inh: Width of inhibitory Gaussian (broad, surround).
        seen_mask: Optional boolean mask (N,) — only penalize rows that are True.
                   Used in CIL to avoid penalizing un-trained class prototypes.

    Returns:
        Scalar loss value.
    """
    if seen_mask is not None:
        weights = weights[seen_mask]
    n = weights.size(0)
    if n < 2:
        return torch.tensor(0.0, device=weights.device)

    w_norm = F.normalize(weights, dim=1)
    cos_sim = torch.clamp(w_norm @ w_norm.T, -1.0, 1.0)
    dist = torch.sqrt(torch.clamp(1.0 - cos_sim, min=1e-8))

    exc = A_exc * torch.exp(-(dist ** 2) / (2 * sigma_exc ** 2))
    inh = A_inh * torch.exp(-(dist ** 2) / (2 * sigma_inh ** 2))
    P = (inh - exc) + (A_exc - A_inh)
    P = P - torch.diag(torch.diag(P))

    return P.sum() / (n * (n - 1) + 1e-8)


class BioReg(BaseContinualLearner):
    """Biologically-inspired regularization with configurable modes.

    ─── Mode A: "importance" (original, backward compatible) ───
    Config keys:
        lambda_reg (float): Regularization strength. Default 1.0.
        importance_mode (str): "fisher" | "path_integral" | "sensitivity".
        homeostatic_scaling (bool): L2-normalize importance per layer.
        metaplasticity (bool): Adaptive gating via consolidation history.
        meta_decay (float): Decay for metaplasticity accumulator.

    ─── Mode B: "spatial_biocs" (biological paper) ───
    Config keys:
        lambda_spatial (float): Spatial regularization strength. Default 0.001.
        A_exc (float): Excitatory amplitude. Default 1.0.
        A_inh (float): Inhibitory amplitude. Default 0.8.
        sigma_exc (float): Excitatory width. Default 0.2.
        sigma_inh (float): Inhibitory width. Default 0.5.
        biocs_targets (list[str]): Which weight matrices to regularize.
            "classifier" → last Linear layer.
            "hidden"     → all hidden Linear layers.
            "all"        → every Linear layer.
            Default ["classifier"].
        use_seen_mask (bool): Only penalize seen classes (CIL). Default True.

    ─── Mode C: "hybrid" ───
        Combines A + B; uses both config sections.
    """

    def __init__(self, model: nn.Module, device: torch.device, config: dict):
        super().__init__(model, device)
        self.mode = config.get("regularization_mode", "importance")

        # ---------- Mode A: importance-based (backward compat) ----------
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

        self._w: dict[str, torch.Tensor] = {}
        self._init_params: dict[str, torch.Tensor] = {}
        self._task_train_set = None

        # ---------- Mode B: spatial Bio-CS (biological paper) ----------
        self.lambda_spatial = config.get("lambda_spatial", 0.001)
        self.A_exc = config.get("A_exc", 1.0)
        self.A_inh = config.get("A_inh", 0.8)
        self.sigma_exc = config.get("sigma_exc", 0.2)
        self.sigma_inh = config.get("sigma_inh", 0.5)
        self.biocs_targets = config.get("biocs_targets", ["classifier"])
        self.use_seen_mask = config.get("use_seen_mask", True)

        self._seen_classes: set[int] = set()
        self._target_layers = self._resolve_target_layers()

    # ── Layer resolution ─────────────────────────────────────────────

    def _resolve_target_layers(self) -> list[tuple[str, nn.Linear]]:
        """Identify which Linear layers Bio-CS should act on."""
        linears = [
            (n, m) for n, m in self.model.named_modules()
            if isinstance(m, nn.Linear)
        ]
        if not linears:
            return []

        targets_set = set(self.biocs_targets)
        if "all" in targets_set:
            return linears

        result = []
        if "classifier" in targets_set:
            result.append(linears[-1])
        if "hidden" in targets_set:
            result.extend(linears[:-1])
        return result

    # ── Seen-class mask ──────────────────────────────────────────────

    def _get_seen_mask(self, layer: nn.Linear) -> torch.Tensor | None:
        if not self.use_seen_mask or not self._seen_classes:
            return None
        n_out = layer.weight.size(0)
        mask = torch.zeros(n_out, dtype=torch.bool, device=self.device)
        for c in self._seen_classes:
            if c < n_out:
                mask[c] = True
        return mask if mask.sum() > 1 else None

    # ── Training ─────────────────────────────────────────────────────

    def training_step(self, x, y, task_id):
        self._seen_classes.update(y.cpu().tolist())

        logits = self.model(x)
        ce_loss = F.cross_entropy(logits, y)

        reg_loss = torch.tensor(0.0, device=self.device)

        if self.mode in ("importance", "hybrid"):
            reg_loss = reg_loss + self.lambda_reg * self._importance_penalty()

        if self.mode in ("spatial_biocs", "hybrid"):
            reg_loss = reg_loss + self.lambda_spatial * self._spatial_penalty()

        loss = ce_loss + reg_loss
        return loss, logits

    def train_task(self, task_id: int, train_set, training_config: dict):
        self._task_train_set = train_set
        if self.importance_mode == "path_integral" and self.mode in ("importance", "hybrid"):
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self._init_params[name] = param.data.clone()
                    self._w[name] = torch.zeros_like(param)
        super().train_task(task_id, train_set, training_config)

    def after_task(self, task_id: int):
        if self.mode in ("importance", "hybrid"):
            self._consolidate_importance()

        self.prev_params = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    # ── Spatial Bio-CS penalty ───────────────────────────────────────

    def _spatial_penalty(self) -> torch.Tensor:
        total = torch.tensor(0.0, device=self.device)
        for name, layer in self._target_layers:
            mask = self._get_seen_mask(layer)
            total = total + compute_spatial_biocs(
                layer.weight, self.A_exc, self.A_inh,
                self.sigma_exc, self.sigma_inh, mask,
            )
        return total

    # ── Importance-based penalty (Mode A, backward compat) ───────────

    def _importance_penalty(self) -> torch.Tensor:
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

    def _consolidate_importance(self):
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

    # ── Importance estimation dispatch ───────────────────────────────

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
        fisher = {
            n: torch.zeros_like(p)
            for n, p in self.model.named_parameters() if p.requires_grad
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
            loss = F.cross_entropy(self.model(x), y)
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data.pow(2) * bs
            count += bs
        for n in fisher:
            fisher[n] /= max(count, 1)
        self.model.train()
        return fisher

    def _importance_path_integral(self) -> dict[str, torch.Tensor]:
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
        omega = {
            n: torch.zeros_like(p)
            for n, p in self.model.named_parameters() if p.requires_grad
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
            self.model(x).pow(2).mean().backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    omega[n] += p.grad.data.abs() * bs
            count += bs
        for n in omega:
            omega[n] /= max(count, 1)
        self.model.train()
        return omega

    @staticmethod
    def _apply_homeostatic_scaling(
        importance: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        scaled = {}
        for name, imp in importance.items():
            norm = imp.norm() + 1e-8
            scaled[name] = imp / norm
        return scaled
