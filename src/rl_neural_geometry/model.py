"""Model loading, Qwen3.5 text-backbone handling, hook-based LoRA, and activation capture.

LoRA forward-hook and truncated activation-capture design grounded in:
- Todd et al. (2026, arXiv:2611.26832):
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/common/lora.py
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/capture.py
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .config import configure_hf_cache

MLP_MODULES = ["gate_proj", "up_proj", "down_proj"]
ATTENTION_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def load_tokenizer(model_name: str, padding_side: str = "left") -> Any:
    """Load tokenizer with left padding so position -1 is always the final prompt token."""
    configure_hf_cache()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def _needs_4bit_quantization(cfg: Any, device: str) -> bool:
    """Auto-enable 4-bit NF4 (bf16 compute) when a >3.5B text backbone won't fit comfortably in bf16 VRAM."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    tc = getattr(cfg, "text_config", cfg)
    n_l = int(getattr(tc, "num_hidden_layers", 0))
    d = int(getattr(tc, "hidden_size", 0))
    inter = int(getattr(tc, "intermediate_size", 0))
    v = int(getattr(tc, "vocab_size", 0))
    est_params = v * d * 2 + n_l * (3 * d * inter + 4 * d * d)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    # Keep >= 2.0 GB headroom for activations/KV cache/LoRA grads
    return (est_params * 2 / (1024 ** 3)) > (vram_gb - 2.0)


def load_text_backbone(
    model_name: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    load_in_4bit: bool | None = None,
) -> Any:
    """Load a frozen text causal LM (bfloat16 when it fits, or 4-bit NF4 with bf16 compute for 4B-9B).

    On `Qwen/Qwen3.5-*` (config.model_type == 'qwen3_5'), uses `Qwen3_5ForCausalLM`
    directly with `config.text_config` so the unused vision tower is never allocated.
    """
    configure_hf_cache()
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_name)
    use_4bit = _needs_4bit_quantization(cfg, device) if load_in_4bit is None else bool(load_in_4bit)
    q_kwargs: dict[str, Any] = {}
    if use_4bit:
        from transformers import BitsAndBytesConfig

        q_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        q_kwargs["device_map"] = {"": 0}

    if getattr(cfg, "model_type", None) == "qwen3_5":
        from transformers import Qwen3_5ForCausalLM

        # Qwen3_5ForCausalLM expects Qwen3_5TextConfig and loads matching text weights
        # directly from a Qwen3_5ForConditionalGeneration checkpoint (ignoring visual.*).
        text_cfg = getattr(cfg, "text_config", cfg)
        model = Qwen3_5ForCausalLM.from_pretrained(
            model_name,
            config=text_cfg,
            dtype=dtype,
            low_cpu_mem_usage=True,
            **q_kwargs,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
            **q_kwargs,
        )

    if not use_4bit:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def decoder_layers(model: Any) -> nn.ModuleList:
    """Architecture-agnostic accessor for the transformer/hybrid decoder block list."""
    # Direct synthetic test models or causal LMs
    if hasattr(model, "layers") and isinstance(model.layers, (nn.ModuleList, list)):
        return model.layers
    inner = model
    for attr in ("language_model", "model", "transformer"):
        if hasattr(inner, attr):
            cand = getattr(inner, attr)
            if hasattr(cand, "layers"):
                return cand.layers
            if hasattr(cand, "h"):
                return cand.h
            inner = cand
    if hasattr(inner, "layers"):
        return inner.layers
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def hidden_size(model: Any) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
        if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
            return int(cfg.text_config.hidden_size)
    layers = decoder_layers(model)
    return int(layers[0].mlp.down_proj.out_features)


def layer_block_types(model: Any) -> list[str]:
    """Return per-layer attention type ('linear_attention', 'full_attention', or 'standard')."""
    layers = decoder_layers(model)
    return [str(getattr(blk, "block_type", "full_attention")) for blk in layers]


def runtime_fingerprint(model_name: str, model: Any | None = None) -> dict[str, Any]:
    import transformers

    fp = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "model_name": model_name,
        "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
    }
    if model is not None:
        fp["num_layers"] = len(decoder_layers(model))
        fp["hidden_size"] = hidden_size(model)
        fp["layer_types"] = layer_block_types(model)
        fp["quantized_4bit"] = bool(getattr(model, "is_loaded_in_4bit", False))
    return fp


# ---------------------------------------------------------------------------
# Hook-based Float32 LoRA (never mutates base weights; instant base/student toggle!)
# ---------------------------------------------------------------------------

def _linear_module(model: Any, layer: int, module_name: str) -> nn.Linear:
    block = decoder_layers(model)[layer]
    if module_name in MLP_MODULES:
        return getattr(block.mlp, module_name)
    if module_name in ATTENTION_MODULES:
        attn = getattr(block, "self_attn", None)
        if attn is None:
            raise ValueError(f"Layer {layer} has no self_attn (block_type={getattr(block, 'block_type', None)})")
        return getattr(attn, module_name)
    raise ValueError(f"Unknown LoRA module {module_name!r}")


def init_lora(
    model: Any,
    layers: list[int],
    module_names: list[str],
    rank: int,
    seed: int,
) -> dict[tuple[int, str], tuple[nn.Parameter, nn.Parameter]]:
    """Initialize fresh float32 LoRA pairs {(layer, module): (A, B)} with B=0."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device = next(model.parameters()).device
    params: dict[tuple[int, str], tuple[nn.Parameter, nn.Parameter]] = {}
    for layer in layers:
        for name in module_names:
            lin = _linear_module(model, layer, name)
            a = torch.empty(rank, lin.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
            b = torch.zeros(lin.out_features, rank, dtype=torch.float32)
            params[(layer, name)] = (nn.Parameter(a.to(device)), nn.Parameter(b.to(device)))
    return params


def attach_lora(model: Any, params: dict[tuple[int, str], tuple[nn.Parameter, nn.Parameter]], scaling: float):
    """Register forward hooks adding `scaling * (x @ A.T) @ B.T`. Returns remover fn."""
    handles = []
    for (layer, name), (a, b) in params.items():
        lin = _linear_module(model, layer, name)

        def hook(module, inputs, output, a=a, b=b):
            x = inputs[0].to(a.dtype)
            delta = scaling * ((x @ a.t()) @ b.t())
            return output + delta.to(output.dtype)

        handles.append(lin.register_forward_hook(hook))

    def remove():
        for h in handles:
            h.remove()

    return remove


@contextmanager
def attached(model: Any, params: dict | None, scaling: float = 2.0):
    remove = attach_lora(model, params, scaling) if params else None
    try:
        yield
    finally:
        if remove is not None:
            remove()


def trainable_tensors(params: dict) -> list[nn.Parameter]:
    return [t for pair in params.values() for t in pair]


def parameter_count(params: dict) -> int:
    return sum(t.numel() for t in trainable_tensors(params))


def flatten_lora(params: dict) -> torch.Tensor:
    """Flatten all LoRA parameters into a single 1D float32 vector (for ES / PGPE)."""
    return torch.cat([t.detach().reshape(-1) for t in trainable_tensors(params)])


def load_flat_lora_(params: dict, vec: torch.Tensor) -> None:
    """In-place copy from a 1D float32 vector into LoRA parameter tensors."""
    offset = 0
    with torch.no_grad():
        for t in trainable_tensors(params):
            n = t.numel()
            t.copy_(vec[offset : offset + n].view_as(t))
            offset += n


def save_adapter(path: str | Path, params: dict, scaling: float, extra_meta: dict[str, str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for (layer, name), (a, b) in params.items():
        tensors[f"L{layer}.{name}.A"] = a.detach().float().cpu().contiguous()
        tensors[f"L{layer}.{name}.B"] = b.detach().float().cpu().contiguous()
    meta = {"scaling": repr(float(scaling))}
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items()})
    save_file(tensors, str(path), metadata=meta)


def load_adapter(path: str | Path, device: str = "cuda") -> tuple[dict, float]:
    params = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        scaling = float(meta.get("scaling", "2.0"))
        for key in f.keys():
            if not key.endswith(".A"):
                continue
            prefix = key[:-2]
            layer_str, mod_name = prefix.split(".", 1)
            a = nn.Parameter(f.get_tensor(key).to(device), requires_grad=False)
            b = nn.Parameter(f.get_tensor(prefix + ".B").to(device), requires_grad=False)
            params[(int(layer_str[1:]), mod_name)] = (a, b)
    return params, scaling


# ---------------------------------------------------------------------------
# Truncated Activation Capture (Last-Token & Arbitrary Per-Sequence Positions)
# ---------------------------------------------------------------------------

class StopForward(Exception):
    """Signals early termination of forward pass right after the deepest captured layer."""


class ActivationCapture:
    """Context manager recording activations at requested (layer, site) pairs."""

    def __init__(
        self,
        model: Any,
        pairs: list[tuple[int, str]],
        keep_graph: bool = False,
        positions: torch.Tensor | None = None,
    ):
        self.model = model
        self.pairs = sorted(set(pairs))
        self.keep_graph = keep_graph
        self.positions = positions  # Optional [B] int64 token index per sequence
        self.store: dict[tuple[int, str], torch.Tensor] = {}
        self._handles: list[Any] = []

    def _select(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.positions is None:
            out = hidden[:, -1, :]
        else:
            b_idx = torch.arange(hidden.shape[0], device=hidden.device)
            out = hidden[b_idx, self.positions.to(hidden.device), :]
        return out if self.keep_graph else out.detach()

    def __enter__(self):
        layers = decoder_layers(self.model)
        for layer, site in self.pairs:
            key = (layer, site)
            if site == "mlp_input":
                def pre_hook(module, args, key=key):
                    self.store[key] = self._select(args[0])
                self._handles.append(layers[layer].mlp.register_forward_pre_hook(pre_hook))
            elif site == "resid":
                def hook(module, inputs, output, key=key):
                    h = output[0] if isinstance(output, tuple) else output
                    self.store[key] = self._select(h)
                self._handles.append(layers[layer].register_forward_hook(hook))
            else:
                raise ValueError(f"Unknown site {site!r}; expected 'resid' or 'mlp_input'")
        return self

    def __exit__(self, *exc_info):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


def _run_truncated(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor, deepest_layer: int) -> None:
    layers = decoder_layers(model)

    def stop(module, inputs, output):
        raise StopForward()

    handle = layers[deepest_layer].register_forward_hook(stop)
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except StopForward:
        pass
    finally:
        handle.remove()


def capture_with_grad(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    layer: int,
    site: str = "resid",
) -> torch.Tensor:
    """Capture last-token activations [B, d] keeping the autograd graph."""
    device = next(model.parameters()).device
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    with ActivationCapture(model, [(layer, site)], keep_graph=True) as cap:
        _run_truncated(model, ids, mask, layer)
    return cap.store[(layer, site)]


@torch.no_grad()
def capture_many(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    pairs: list[tuple[int, str]],
    batch_size: int = 32,
    dtype: torch.dtype = torch.float32,
) -> dict[tuple[int, str], torch.Tensor]:
    """Capture last-token activations at multiple (layer, site) pairs on CPU."""
    device = next(model.parameters()).device
    deepest = max(l for l, _ in pairs)
    chunks: dict[tuple[int, str], list[torch.Tensor]] = {p: [] for p in set(pairs)}
    with ActivationCapture(model, pairs, keep_graph=False) as cap:
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            cap.store.clear()
            _run_truncated(model, ids, mask, deepest)
            for key, act in cap.store.items():
                chunks[key].append(act.to(dtype).cpu())
    return {k: torch.cat(v, dim=0) for k, v in chunks.items()}


@torch.no_grad()
def capture_encoded_batch(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer: int,
    site: str = "resid",
    positions: torch.Tensor | None = None,
    microbatch: int = 32,
) -> torch.Tensor:
    """No-grad truncated forward capture on pre-tokenized tensors (fast for ES & RLFR)."""
    device = next(model.parameters()).device
    n = input_ids.shape[0]
    outs = []
    for start in range(0, n, microbatch):
        ids_mb = input_ids[start : start + microbatch].to(device)
        mask_mb = attention_mask[start : start + microbatch].to(device)
        pos_mb = positions[start : start + microbatch].to(device) if positions is not None else None
        with ActivationCapture(model, [(layer, site)], keep_graph=False, positions=pos_mb) as cap:
            _run_truncated(model, ids_mb, mask_mb, layer)
        outs.append(cap.store[(layer, site)].float())
    return torch.cat(outs, dim=0)


def _detach_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_tree(v) for k, v in obj.items()}
    return obj


@torch.no_grad()
def build_prefix_cache(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    start_layer: int,
    end_layer: int,
    microbatch: int = 70,
) -> list[dict[str, Any]]:
    """Cache frozen inputs entering `start_layer` and per-layer routing kwargs for `start_layer..end_layer`.

    Allows Track B1 (Latent-Action GRPO) and Track B2 (ES) to skip frozen prefix blocks
    0..start_layer-1 on every rollout while producing bit-identical activations at `end_layer`.
    """
    device = next(model.parameters()).device
    layers = decoder_layers(model)
    n = input_ids.shape[0]
    chunks: list[dict[str, Any]] = []

    for start in range(0, n, microbatch):
        ids_mb = input_ids[start : start + microbatch].to(device)
        mask_mb = attention_mask[start : start + microbatch].to(device)
        h_entry: dict[str, torch.Tensor] = {}
        layer_calls: dict[int, tuple[tuple[Any, ...], dict[str, Any]]] = {}
        handles = []

        for l in range(start_layer, end_layer + 1):
            def pre_hook(module, args, kwargs, l=l):
                if len(args) > 0:
                    h_in = args[0]
                    rest = args[1:]
                    kw = dict(kwargs)
                else:
                    kw = dict(kwargs)
                    h_in = kw.pop("hidden_states")
                    rest = ()
                if l == start_layer:
                    h_entry["h"] = h_in.detach().clone()
                # Strip any live KV cache object so repeated suffix replays stay stateless
                kw.pop("cache", None)
                kw.pop("past_key_values", None)
                layer_calls[l] = (_detach_tree(rest), _detach_tree(kw))

            handles.append(layers[l].register_forward_pre_hook(pre_hook, with_kwargs=True))

        try:
            _run_truncated(model, ids_mb, mask_mb, end_layer)
        finally:
            for h in handles:
                h.remove()

        chunks.append({
            "start": start,
            "end": min(n, start + microbatch),
            "h_in": h_entry["h"],
            "layer_calls": layer_calls,
        })
    return chunks


@torch.no_grad()
def run_cached_suffix(
    model: Any,
    prefix_cache: list[dict[str, Any]],
    start_layer: int,
    end_layer: int,
    site: str = "resid",
    deltas: torch.Tensor | None = None,
    apply_all_positions: bool = False,
) -> torch.Tensor:
    """Replay ONLY layers `start_layer..end_layer` from cached prefix activations (exact no-grad)."""
    layers = decoder_layers(model)
    outs = []
    for chunk in prefix_cache:
        h = chunk["h_in"]
        if deltas is not None:
            d_mb = deltas[chunk["start"] : chunk["end"]].to(device=h.device, dtype=h.dtype)
            if apply_all_positions:
                h = h + d_mb[:, None, :]
            else:
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + d_mb

        with ActivationCapture(model, [(end_layer, site)], keep_graph=False) as cap:
            for l in range(start_layer, end_layer + 1):
                rest_args, kw = chunk["layer_calls"][l]
                out = layers[l](h, *rest_args, **kw)
                h = out[0] if isinstance(out, tuple) else out
            outs.append(cap.store[(end_layer, site)].float())
    return torch.cat(outs, dim=0)
