"""Base class for continual learning methods."""

import logging
import time
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class BaseContinualLearner(ABC):
    """Abstract base class for all CL methods."""

    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.current_task = -1

    def train_task(self, task_id: int, train_set, training_config: dict):
        self.current_task = task_id
        self.model.train()

        loader = DataLoader(
            train_set,
            batch_size=training_config.get("batch_size", 64),
            shuffle=True,
            num_workers=training_config.get("num_workers", 4),
            pin_memory=True,
        )

        optimizer = self._build_optimizer(training_config)
        scheduler = self._build_scheduler(optimizer, training_config)
        grad_clip = training_config.get("grad_clip", 0.0)
        n_epochs = training_config.get("epochs", 50)

        t_start = time.time()

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            correct, total = 0, 0

            for x, y in tqdm(loader, desc=f"Epoch {epoch+1}/{n_epochs}", leave=False):
                x, y = x.to(self.device), y.to(self.device)
                loss, logits = self.training_step(x, y, task_id)

                optimizer.zero_grad()
                loss.backward()

                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

                optimizer.step()

                # Hook for SI-style path integral accumulation
                if hasattr(self, '_accumulate_w'):
                    self._accumulate_w()

                epoch_loss += loss.item() * x.size(0)
                _, predicted = logits.max(1)
                correct += predicted.eq(y).sum().item()
                total += y.size(0)

            if scheduler is not None:
                scheduler.step()

            avg_loss = epoch_loss / total
            acc = 100.0 * correct / total
            logger.info(f"Task {task_id+1} Epoch {epoch+1}: loss={avg_loss:.4f}, acc={acc:.1f}%")

        elapsed = time.time() - t_start
        logger.info(f"Task {task_id+1} training completed in {elapsed:.1f}s")

    @abstractmethod
    def training_step(self, x, y, task_id) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (loss, logits) for a training batch."""
        ...

    @abstractmethod
    def after_task(self, task_id: int):
        """Called after finishing training on a task (for consolidation, etc.)."""
        ...

    @torch.no_grad()
    def evaluate(self, task_id: int, test_set) -> float:
        self.model.eval()
        loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=4)
        correct, total = 0, 0

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.model(x)
            _, predicted = logits.max(1)
            correct += predicted.eq(y).sum().item()
            total += y.size(0)

        self.model.train()
        return 100.0 * correct / total if total > 0 else 0.0

    def _build_optimizer(self, config: dict):
        name = config.get("optimizer", "sgd").lower()
        lr = config.get("lr", 0.01)
        wd = config.get("weight_decay", 0.0)

        if name == "sgd":
            return torch.optim.SGD(
                self.model.parameters(), lr=lr,
                momentum=config.get("momentum", 0.9), weight_decay=wd,
            )
        elif name == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif name == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        raise ValueError(f"Unknown optimizer: {name}")

    def _build_scheduler(self, optimizer, config: dict):
        name = config.get("scheduler", None)
        if name is None:
            return None

        if name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config.get("epochs", 50)
            )
        if name == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config.get("step_size", 30),
                gamma=config.get("gamma", 0.1),
            )
        if name == "multistep":
            return torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=config.get("milestones", [35, 45]),
                gamma=config.get("gamma", 0.1),
            )
        raise ValueError(f"Unknown scheduler: {name}")
