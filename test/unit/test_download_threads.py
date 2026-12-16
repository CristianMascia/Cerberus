"""cerberus download on the sibisco login node: soft ulimit -u 80 -> fewer threads."""
import resource
import sys
import types

from cerberus import download, vllm_backend
from cerberus.config import ModelSpec


def test_download_workers_env(monkeypatch):
    monkeypatch.delenv("CERBERUS_DL_WORKERS", raising=False)
    assert download.download_workers() == 4
    monkeypatch.setenv("CERBERUS_DL_WORKERS", "1")
    assert download.download_workers() == 1
    monkeypatch.setenv("CERBERUS_DL_WORKERS", "x")
    assert download.download_workers() == 4


def test_raise_soft_limits(monkeypatch):
    calls = []
    monkeypatch.setattr(resource, "getrlimit", lambda lim: (80, 4096))
    monkeypatch.setattr(resource, "setrlimit", lambda lim, v: calls.append((lim, v)))
    download.raise_soft_limits()
    assert (resource.RLIMIT_NPROC, (4096, 4096)) in calls


def test_snapshot_download_gets_max_workers(monkeypatch):
    seen = {}
    fake = types.ModuleType("huggingface_hub")
    fake.snapshot_download = lambda repo, **kw: seen.update(kw) or "/snap"
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.setenv("CERBERUS_DL_WORKERS", "2")
    spec = ModelSpec.__new__(ModelSpec)
    spec.hf_repo, spec.revision = "Qwen/Qwen2.5-7B-Instruct", None
    assert vllm_backend.download(spec, None) == "/snap"
    assert seen["max_workers"] == 2
