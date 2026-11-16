from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vsf_freq_counter.vcat import run_vcat as run_vcat

__all__ = ["run_vcat"]

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    if name == "run_vcat":
        from vsf_freq_counter.vcat import run_vcat

        return run_vcat
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
