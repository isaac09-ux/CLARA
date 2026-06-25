"""
train_utils.py — utilidades de entrenamiento canibalizadas de
rasbt/LLMs-from-scratch (appendix-D: warmup + cosine con piso min_lr, grad-clip
SOLO tras el warmup; ch5/ch6: eval-cadence + best-checkpoint por métrica de val).

Reusable: lo consume src/temporal_touch_head.py::train() y servirá a los fine-tunes
torch de CLARA (PARSeq jersey, ViT/DINOv2). Trabaja en STEPS (no épocas) para valer
igual con full-batch (TCN: 1 step/época) que con minibatches (fine-tune).

Por qué min_lr: un cosine pelado decae a EXACTAMENTE 0 en el último step
(0.5·(1+cos(π))=0) — las últimas épocas no aprenden y el best-checkpoint casi nunca
cae ahí. El piso min_lr (appendix-D) mantiene el refinamiento.
"""
import math

import torch


class WarmupCosine:
    """LR: warmup lineal initial_lr→peak_lr, luego cosine peak_lr→min_lr (piso)."""

    def __init__(self, total_steps, peak_lr, warmup_ratio=0.1,
                 initial_lr=0.0, min_lr=None):
        self.total = max(1, int(total_steps))
        self.warmup = max(1, int(warmup_ratio * self.total))
        self.peak = peak_lr
        self.init = initial_lr
        self.min_lr = peak_lr * 0.1 if min_lr is None else min_lr
        self.inc = (peak_lr - initial_lr) / self.warmup

    def lr_at(self, step):
        if step < self.warmup:                      # warmup lineal
            return self.init + step * self.inc
        prog = min(1.0, (step - self.warmup) / max(1, self.total - self.warmup))
        return self.min_lr + (self.peak - self.min_lr) * 0.5 * (
            1 + math.cos(math.pi * prog))           # cosine con piso min_lr

    def apply(self, optimizer, step):
        lr = self.lr_at(step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        return lr


def clip_grads(model, step, warmup_steps, max_norm=1.0):
    """Clip de la norma del gradiente SOLO tras el warmup (appendix-D): durante el
    warmup los gradientes son sanos y clipar frena el arranque."""
    if step > warmup_steps:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


class BestCheckpoint:
    """Guarda el mejor estado por una métrica de validación (mayor = mejor).

    El patrón ch5/ch6: NO te quedas con la última época, te quedas con la mejor por
    val. `update(metric, model)` clona el state_dict si mejora; `restore(model)`
    lo carga al final.
    """

    def __init__(self):
        self.best = -float("inf")
        self.state = None

    def update(self, metric, model):
        if metric > self.best:
            self.best = metric
            self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            return True
        return False

    def restore(self, model):
        if self.state is not None:
            model.load_state_dict(self.state)
        return model
