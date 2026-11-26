"""SFT module.

Submodules:
- unsloth: Unsloth-based SFT (local GPU)

Import submodules directly to avoid slow unsloth initialization:
    from src.sft.unsloth import train as unsloth_train
"""

__all__ = ["unsloth"]
