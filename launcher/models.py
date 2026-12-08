"""Model metadata and how it is shown. Fields stay None when a server does
not report them; nothing here invents values."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelInfo:
    id: str                                   # identifier sent to the API
    provider: str
    display_name: Optional[str] = None
    model_key: Optional[str] = None           # LM Studio model key (may differ from id)
    params: Optional[str] = None              # e.g. "27B", "256x4.5B"
    quantization: Optional[str] = None        # e.g. "Q4_K_M"
    context_length: Optional[int] = None      # context the model is loaded with
    max_context_length: Optional[int] = None  # model's trained maximum
    size_bytes: Optional[int] = None          # weights on disk
    vram_bytes: Optional[int] = None          # only if the server reports it
    ram_bytes: Optional[int] = None           # only if the server reports it
    device: Optional[str] = None              # e.g. LM Link device name
    format: Optional[str] = None              # gguf / mlx / ...
    architecture: Optional[str] = None
    tool_use: Optional[bool] = None
    vision: Optional[bool] = None
    reasoning: Optional[bool] = None
    swap_in: bool = False                     # not loaded; the server loads it on request (Basalt)
    engine: Optional[str] = None              # serving engine as /v1/models names it (vllm, hibana, basalt)
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def title(self) -> str:
        return self.display_name or self.id


def format_bytes(n: Optional[int]) -> Optional[str]:
    """Decimal units, matching what LM Studio and Ollama display."""
    if n is None:
        return None
    if n >= 10**9:
        return f"{n / 10**9:.1f} GB"
    if n >= 10**6:
        return f"{n / 10**6:.0f} MB"
    return f"{n} B"


def format_context(n: Optional[int]) -> Optional[str]:
    if n is None:
        return None
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n:,}"


def detail_lines(m: ModelInfo) -> List[str]:
    """Lines shown under a model in the menu. Missing data is left out."""
    lines: List[str] = []
    if m.display_name and m.display_name != m.id:
        lines.append(f"ID: {m.id}")

    spec = []
    if m.params:
        spec.append(f"Params: {m.params}")
    if m.quantization:
        spec.append(f"Quantization: {m.quantization}")
    if m.format:
        spec.append(f"Format: {m.format.upper()}")
    if spec:
        lines.append(" · ".join(spec))

    ctx = []
    if m.context_length is not None:
        c = (f"Context: {format_context(m.context_length)} "
             f"{'once swapped in' if m.swap_in else 'loaded'}")
        if m.max_context_length and m.max_context_length != m.context_length:
            c += f" (max {format_context(m.max_context_length)})"
        ctx.append(c)
    elif m.max_context_length is not None:
        ctx.append(f"Context: {format_context(m.max_context_length)}")
    caps = []
    if m.tool_use:
        caps.append("Tools")
    if m.vision:
        caps.append("Vision")
    if m.reasoning:
        caps.append("Reasoning")
    if caps:
        ctx.append(" · ".join(caps))
    if ctx:
        lines.append(" · ".join(ctx))

    mem = []
    if m.vram_bytes is not None:
        mem.append(f"VRAM: {format_bytes(m.vram_bytes)}")
    if m.ram_bytes is not None:
        mem.append(f"RAM: {format_bytes(m.ram_bytes)}")
    if m.size_bytes is not None:
        mem.append(f"Size: {format_bytes(m.size_bytes)}")
    if mem:
        lines.append(" · ".join(mem))

    if m.device:
        lines.append(f"Device: {m.device}")
    for k, v in m.extra.items():
        lines.append(f"{k}: {v}")
    return lines


def model_warnings(m: ModelInfo, min_context: int) -> List[str]:
    out: List[str] = []
    if m.context_length is not None and m.context_length < min_context:
        fix = ("Restart vLLM with a larger --max-model-len." if m.provider == "vllm"
               else "Reload the model with a larger context in LM Studio.")
        out.append(
            f"'{m.id}' is loaded with a {format_context(m.context_length)} context, below "
            f"the {format_context(min_context)} minimum. Coding agents send large system "
            f"prompts and tool lists; requests may fail or get truncated. {fix}"
        )
    if m.tool_use is False:
        out.append(
            f"LM Studio reports that '{m.id}' was not trained for tool use. Coding agents "
            f"depend on tool calls; expect poor results."
        )
    return out
