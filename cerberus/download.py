"""
Cerberus — model download.

Fetches, for each model in the config, exactly the declared GGUF file (and, for
split GGUFs, all of its parts) into the shared Hugging Face cache; for vllm
models, the snapshot of safetensors, configs and tokenizer. Runs on the
login node (the only one with external network). Auth via the `HF_TOKEN` set in
the `cerberus` conda env; needed only for gated repos.

`huggingface_hub` is imported lazily so the rest of the package stays importable
without it (and off-cluster).
"""

from __future__ import annotations

import os
import re
import resource
from pathlib import Path

from .config import Config, ModelSpec
from . import vllm_backend

_SPLIT_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$")


def _files_to_fetch(spec: ModelSpec) -> list[str]:
    """The GGUF filenames to download for a model (all parts if it is split)."""
    m = _SPLIT_RE.match(spec.gguf_file)
    if not m:
        return [spec.gguf_file]
    base, total = m.group("base"), int(m.group("total"))
    return [f"{base}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


def raise_soft_limits() -> None:
    """Raise the soft process/thread (-u) and address-space (-v) limits to the hard ones.

    The sibisco login node has a soft `ulimit -u` of 80 (processes AND threads of
    the user on that node) and a soft `ulimit -d` of 100 MB (since Linux 4.7 it
    counts thread stacks and malloc arenas): snapshot_download's thread pool and
    hf_xet's threads die with "can't start new thread", MemoryError or
    "failed to spawn thread". Best effort, never fatal."""
    for name in ("RLIMIT_NPROC", "RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_RSS"):
        lim = getattr(resource, name, None)
        if lim is None:
            continue
        try:
            soft, hard = resource.getrlimit(lim)
            if soft != hard and (hard == resource.RLIM_INFINITY or soft < hard):
                resource.setrlimit(lim, (hard, hard))
        except (ValueError, OSError):
            pass


_XET_MIN_DATA = 4 << 30  # below this RLIMIT_DATA, hf_xet cannot start its threads


def maybe_disable_xet() -> None:
    """If the data limit is still low after raising it (hard limit low too), download
    over plain HTTP: hf_xet's Rust runtime alone does not fit. HF_HUB_DISABLE_XET
    set by the user wins. Must run before huggingface_hub is imported."""
    if "HF_HUB_DISABLE_XET" in os.environ:
        return
    soft, _ = resource.getrlimit(resource.RLIMIT_DATA)
    if soft != resource.RLIM_INFINITY and soft < _XET_MIN_DATA:
        print(f"[cerberus] ulimit -d is {soft >> 20} MB: downloading without Xet "
              "(HF_HUB_DISABLE_XET=1), one file at a time")
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ.setdefault("CERBERUS_DL_WORKERS", "1")


def download_workers() -> int:
    """Files downloaded in parallel by snapshot_download (CERBERUS_DL_WORKERS, default 4)."""
    try:
        return max(1, int(os.environ.get("CERBERUS_DL_WORKERS", "4")))
    except ValueError:
        return 4


def download_models(config: Config, token: str | None = None) -> dict[str, list[str]]:
    """Download every model's GGUF(s). Returns {label: [local_path, ...]}.

    Skips files already present in the cache (huggingface_hub handles caching).
    """
    raise_soft_limits()
    maybe_disable_xet()
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError(
            "huggingface_hub is required for 'cerberus download' "
            "(pip install -e . in the cerberus env)"
        ) from exc

    token = token or os.environ.get("HF_TOKEN")
    out: dict[str, list[str]] = {}
    for spec in config.models:
        if spec.is_vllm:
            print(f"[cerberus] download {spec.label}: {spec.hf_repo} "
                  f"(safetensors, revision {spec.revision or 'main'})")
            out[spec.label] = [vllm_backend.download(spec, token)]
            continue
        paths = []
        for fname in _files_to_fetch(spec):
            print(f"[cerberus] download {spec.label}: {spec.hf_repo}/{fname}")
            local = hf_hub_download(repo_id=spec.hf_repo, filename=fname, token=token)
            paths.append(local)
        out[spec.label] = paths
    print(f"[cerberus] downloaded {len(out)} model(s) into the HF cache.")
    return out


def resolve_local_gguf(spec: ModelSpec, hf_cache: str | Path) -> Path | None:
    """Find the local path of a model's (first) GGUF in the HF cache, or None.

    Snapshots store files as symlinks into blobs, so we follow them.
    """
    repo_dir = "models--" + spec.hf_repo.replace("/", "--")
    snapshots = Path(hf_cache) / "hub" / repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    for snap in snapshots.iterdir():
        cand = snap / spec.gguf_file
        if cand.exists():
            #return cand.resolve()
            return cand
    return None
