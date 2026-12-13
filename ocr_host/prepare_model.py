from pathlib import Path


_COMPATIBILITY_REPLACEMENTS = (
    (
        "images_seq_mask[idx].unsqueeze(-1).cuda()",
        "images_seq_mask[idx].unsqueeze(-1).to(inputs_embeds.device)",
    ),
    (
        "images_seq_mask[0].unsqueeze(-1).cuda()",
        "images_seq_mask[0].unsqueeze(-1).to(inputs_embeds.device)",
    ),
)


def patch_model_for_device(model_dir: str | Path) -> None:
    """Replace the two hard-coded CUDA mask transfers in the pinned upstream code."""
    model_file = Path(model_dir) / "modeling_unlimitedocr.py"
    source = model_file.read_text(encoding="utf-8")

    if all(replacement in source for _, replacement in _COMPATIBILITY_REPLACEMENTS):
        return

    for original, replacement in _COMPATIBILITY_REPLACEMENTS:
        if source.count(original) != 1:
            raise RuntimeError(
                "Unexpected Unlimited-OCR model source: expected exactly one "
                f"occurrence of {original!r} in {model_file}"
            )
        source = source.replace(original, replacement)

    if model_file.is_symlink():
        model_file.unlink()
    model_file.write_text(source, encoding="utf-8")


def select_device(torch_module, requested: str = "auto") -> str:
    requested = requested.lower()
    if requested == "auto":
        if torch_module.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch_module.backends, "mps", None), "is_available", None)
        if mps and mps():
            return "mps"
        return "cpu"

    if requested == "cuda" and torch_module.cuda.is_available():
        return "cuda"
    if requested == "mps":
        mps = getattr(getattr(torch_module.backends, "mps", None), "is_available", None)
        if mps and mps():
            return "mps"
    if requested == "cpu":
        return "cpu"
    raise RuntimeError(f"Requested OCR device {requested!r} is not available")


def select_dtype(torch_module, device: str, requested: str = "auto"):
    requested = requested.lower()
    if requested != "auto":
        dtypes = {
            "float16": torch_module.float16,
            "bfloat16": torch_module.bfloat16,
            "float32": torch_module.float32,
        }
        try:
            return dtypes[requested]
        except KeyError as ex:
            raise ValueError(f"Unsupported OCR dtype {requested!r}") from ex

    if device == "mps":
        return torch_module.float16
    if device == "cuda":
        if torch_module.cuda.is_bf16_supported():
            return torch_module.bfloat16
        return torch_module.float16
    return torch_module.bfloat16
