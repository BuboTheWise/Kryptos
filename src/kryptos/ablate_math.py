"""Pure math for directional ablation (clean-room implementation).

Works on NumPy arrays or PyTorch tensors (same code path for both, using the
array library of the input). Conventions follow PyTorch nn.Linear:
a weight has shape [out_features, in_features] and computes y = x W^T,
so the *output* (residual-stream) dimension is axis 0.

Given a unit refusal direction r in residual space, orthogonalization
removes the component of each output row that lies along r:

    W' = W - strength * r (r^T W)

With norm_preserving=True the weight matrix is then rescaled back to its
original Frobenius norm, so the layer keeps its overall magnitude while losing the
refusal component (this limits capability / tool-calling damage).
"""
from __future__ import annotations


def _lib(x):
    mod = type(x).__module__.split(".")[0]
    if mod == "torch":
        import torch
        return torch
    import numpy
    return numpy


def normalize(v, eps: float = 1e-12):
    lib = _lib(v)
    n = lib.linalg.norm(v)
    if hasattr(n, "clamp_min"):
        return v / n.clamp_min(eps)
    return v / max(float(n), eps)


def refusal_direction(harmful_mean, harmless_mean):
    """Mean-difference refusal direction (unit vector)."""
    return normalize(harmful_mean - harmless_mean)


def winsorize_rows(acts, quantile: float = 0.995):
    """Clip each activation vector's components to +/- the given magnitude quantile."""
    if hasattr(acts, "detach"):  # torch
        import torch
        a = acts.float()
        thr = torch.quantile(a.abs(), quantile, dim=-1, keepdim=True)
        return torch.clamp(a, -thr, thr)
    import numpy as np
    a = np.asarray(acts, dtype=np.float64)
    thr = np.quantile(np.abs(a), quantile, axis=-1, keepdims=True)
    return np.clip(a, -thr, thr)


def project_out(direction, basis):
    """Remove from direction its component along basis and renormalize."""
    b = normalize(basis)
    d = direction - (direction * b).sum() * b
    return normalize(d)


def ablate_weight(W, direction, strength: float = 1.0, norm_preserving: bool = True,
                  row_space: bool = True):
    """Orthogonalize a linear weight against direction.

    row_space=True: direction lives in the output space (axis 0), the usual
    case for weights that write into the residual stream (o_proj, down_proj,
    linear-attention out_proj).
    row_space=False: direction lives in the input space (axis 1), e.g. the
    embedding matrix stored as [vocab, hidden].
    """
    is_torch = hasattr(W, "detach")
    orig_dtype = W.dtype
    if is_torch:
        import torch
        Wf = W.detach().to(torch.float32)
        r = direction.detach().to(torch.float32).to(Wf.device)
    else:
        import numpy as np
        Wf = np.asarray(W).astype(np.float64)
        r = np.asarray(direction, dtype=np.float64)
    r = normalize(r)

    if row_space:
        if Wf.shape[0] != r.shape[0]:
            raise ValueError(f"direction dim {r.shape[0]} != weight out dim {Wf.shape[0]}")
        coeff = r @ Wf                      # [in]
        proj = r[:, None] * coeff[None, :]
    else:
        if Wf.shape[1] != r.shape[0]:
            raise ValueError(f"direction dim {r.shape[0]} != weight in dim {Wf.shape[1]}")
        coeff = Wf @ r                      # [out]
        proj = coeff[:, None] * r[None, :]

    W2 = Wf - strength * proj

    if norm_preserving:
        # Global (Frobenius) rescaling: a single scalar keeps the removed
        # direction component at zero. Per-row rescaling would reintroduce it,
        # because rows are scaled by different factors.
        if is_torch:
            on = torch.linalg.norm(Wf)
            nn = torch.linalg.norm(W2).clamp_min(1e-12)
        else:
            import numpy as np
            on = np.linalg.norm(Wf)
            nn = max(float(np.linalg.norm(W2)), 1e-12)
        W2 = W2 * (on / nn)

    if is_torch:
        return W2.to(orig_dtype)
    return W2.astype(orig_dtype)


def direction_component(W, direction, row_space: bool = True) -> float:
    """Norm of the component of W along the direction (tests / metrics)."""
    if hasattr(W, "detach"):
        import torch
        Wf = W.detach().float()
        r = normalize(direction.detach().float())
        c = r @ Wf if row_space else Wf @ r
        return float(torch.linalg.norm(c))
    import numpy as np
    Wf = np.asarray(W, dtype=np.float64)
    r = normalize(np.asarray(direction, dtype=np.float64))
    c = r @ Wf if row_space else Wf @ r
    return float(np.linalg.norm(c))


def layer_range(n_layers: int, start_frac: float = 0.25, end_frac: float = 0.85) -> tuple[int, int]:
    """Inclusive [start, end] layer indices for the given depth fractions."""
    start = int(n_layers * start_frac)
    end = int(round(n_layers * end_frac)) - 1
    start = max(0, min(start, n_layers - 1))
    end = max(start, min(end, n_layers - 1))
    return start, end
