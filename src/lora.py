"""
lora.py — fine-tune parameter-efficient (LoRA) canibalizado de
rasbt/LLMs-from-scratch appendix-E. Habilita adaptar los modelos torch de CLARA a
TU gym sin CUDA: LoRA entrena <1% de los parámetros (las matrices low-rank A,B),
así un PARSeq/DINOv2 cabe en RAM y converge con pocos datos, y conservas los pesos
base intactos como fallback.

Consumidores previstos:
  - src/jersey_id.py::ParseqEngine — adaptar PARSeq a los dorsales del gym (Kit
    Casa de bajo contraste, el caso que hoy escala a GLM).
  - src/vit_processor.py::ViTEmbedder — adaptar DINOv2 a apariencia de jugadoras
    para re-ID / equipos.

CLAVE (lección ya documentada en jersey_id.py): NO metas LoRA en el stem de visión
de bajo nivel — corrompe la lectura ('21'→'IH'). Usa `skip=(...)` para saltar el
patch-embed / embeddings y adaptar solo la cabeza y los bloques altos.
"""
import math

import torch


class LoRALayer(torch.nn.Module):
    """ΔW = (alpha/rank)·A·B, con B=0 al inicio → arranca como identidad (no daña
    los pesos preentrenados en el primer paso)."""

    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.A = torch.nn.Parameter(torch.empty(in_dim, rank))
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha, self.rank = alpha, rank

    def forward(self, x):
        return (self.alpha / self.rank) * (x @ self.A @ self.B)


class LinearWithLoRA(torch.nn.Module):
    """Envuelve una nn.Linear: salida = linear(x) + lora(x). El linear queda
    congelado (se congela aparte con freeze_base); solo A,B entrenan."""

    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def replace_linear_with_lora(model, rank, alpha, skip=()):
    """Recursivo (appendix-E) + adaptación CLARA: `skip` salta submódulos por
    subcadena de nombre (p.ej. 'patch_embed', 'embeddings') para no tocar el stem
    de visión."""
    for name, module in model.named_children():
        if any(s in name for s in skip):
            continue
        if isinstance(module, torch.nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            replace_linear_with_lora(module, rank, alpha, skip)


def freeze_base(model):
    """Congela TODOS los parámetros; LoRA reabre solo A,B (que se crean después)."""
    for p in model.parameters():
        p.requires_grad = False


def lora_finetune(model, rank=16, alpha=16, skip=(), verbose=True):
    """Congela el base + inyecta LoRA en las Linear (menos las de `skip`).
    Devuelve el modelo listo para entrenar (usa src/train_utils para el loop)."""
    freeze_base(model)
    replace_linear_with_lora(model, rank, alpha, skip)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if verbose:
        pct = 100 * trainable / max(1, total)
        print(f"[lora] entrenables={trainable:,} / {total:,} ({pct:.2f}%)")
    return model


if __name__ == "__main__":
    # Smoke: una MLP de juguete → LoRA reduce los entrenables a <2%.
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    m = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(),
                            torch.nn.Linear(128, 10))
    base = sum(p.numel() for p in m.parameters())
    lora_finetune(m, rank=4, alpha=8)
    train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    y = m(torch.randn(3, 64)); y.sum().backward()   # forward+backward
    print(f"base params={base:,} | entrenables LoRA={train:,} | forward/backward OK")
