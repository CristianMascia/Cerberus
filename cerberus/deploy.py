"""
Cerberus — deploy orchestrator (`cerberus up`, and the servers of `cerberus batch run`).

Runs on the master (inside a SLURM allocation you created). It:
  1. resolves the allocated nodes,
  2. computes per-model GPU needs and packs them onto nodes+GPUs,
  3. writes a plan the per-node launchers read,
  4. launches one `srun` step per node (node_launch.sh) that starts the servers,
  5. waits for every server to report a port and become healthy,
  6. writes <project_dir>/endpoints.json,
  7. blocks (keeping the servers up) until Ctrl-C / signal, then tears down.

Steps 1-5 are `start()` and the teardown is `stop()`, so `cerberus batch run`
reuses them without the blocking part.

Only stdlib is used here (subprocess, urllib); no singularity is needed on the
master — that runs inside the srun steps on the compute nodes.
"""

from __future__ import annotations

import json
import re
import os
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .config import Config
from . import placement
from .download import resolve_local_gguf
from .vllm_backend import resolve_local_snapshot

_HERE = Path(__file__).resolve().parent
NODE_LAUNCH = _HERE / "node_launch.sh"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _settings() -> dict:
    home = os.path.expanduser("~")
    return {
        "image": _env("CERBERUS_IMAGE", ""),  # .sif with llama-server inside (wins)
        "vllm_image": _env("CERBERUS_VLLM_IMAGE", ""),  # .sif with `vllm serve` inside
        # env prefix with vllm installed (<env>/bin/vllm): no container; wins over the .sif
        "vllm_env": _env("CERBERUS_VLLM_ENV", ""),
        "sandbox": _env("CERBERUS_SANDBOX", f"{home}/tools/cuda-build"),
        "bin": _env("CERBERUS_BIN", f"{home}/tools/llama.cpp-master/build/bin"),
        "bind": _env("CERBERUS_BIND", f"{home}/tools"),
        "hf_cache": _env("HF_HOME", f"{home}/.cache/huggingface"),
        "threads": _env("CERBERUS_THREADS", "8"),
        "threads_http": _env("CERBERUS_THREADS_HTTP", "4"),
        "ngl": _env("CERBERUS_NGL", "999"),
        # soft ulimit -u on the nodes: max (= hard limit), a number, or off
        "nproc": _env("CERBERUS_NPROC", "max"),
        "port_min": _env("CERBERUS_PORT_MIN", "8081"),
        "port_max": _env("CERBERUS_PORT_MAX", "8999"),
        "srun_gres": _env("CERBERUS_SRUN_GRES", ""),  # e.g. "--gpus-per-node=3"
        # srun --propagate for the servers' steps, e.g. NONE ([batch] propagate)
        "propagate": _env("CERBERUS_PROPAGATE", ""),
        "health_timeout": int(_env("CERBERUS_HEALTH_TIMEOUT", "600")),
        # vLLM compiles (torch.compile) and captures CUDA graphs at first start
        "health_timeout_vllm": int(_env("CERBERUS_HEALTH_TIMEOUT_VLLM", "1500")),
    }


def slurm_nodes() -> list[str]:
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        raise RuntimeError(
            "not inside a SLURM allocation (SLURM_JOB_NODELIST unset); "
            "run 'cerberus up' from an salloc/sbatch job"
        )
    out = subprocess.run(["scontrol", "show", "hostnames", nodelist],
                         capture_output=True, text=True, check=True)
    return [h for h in out.stdout.split() if h]


def _container_path(host_path: Path, hf_cache: str) -> str:
    rel = os.path.relpath(host_path, hf_cache)
    return f"/hf/{rel}"


def plan_row(p: placement.Placed, hf_cache: str) -> str:
    """One plan.tsv line for node_launch.sh.

    columns: node, label, model_container, device, ctx, parallel, kv, reasoning,
             reasoning_format, reasoning_budget, backend, num_gpus,
             gpu_memory_utilization, reasoning_parser, instance, vllm_env, vllm_args
    Empty values are written as "-": `read` with a tab IFS merges empty fields.
    Each of vllm_args is followed by \x1f, so "" and "-" survive too (config.py
    rejects tabs and newlines in them).
    """
    s = p.spec
    if s.is_vllm:
        host_path = resolve_local_snapshot(s, hf_cache)
        what = "snapshot"
    else:
        host_path = resolve_local_gguf(s, hf_cache)
        what = "GGUF"
    if host_path is None:
        raise RuntimeError(f"{what} for '{s.label}' not in cache — run 'cerberus download' first")
    cols = [
        p.node_idx, s.label, _container_path(host_path, hf_cache), p.device_arg,
        s.ctx_size, s.parallel, s.kv_cache_type, s.reasoning, s.reasoning_format,
        s.reasoning_budget, s.backend, p.num_gpus, s.gpu_memory_utilization,
        s.reasoning_parser, p.instance, s.vllm_env,
        "".join(a + "\x1f" for a in s.vllm_args),
    ]
    return "\t".join("-" if c is None or c == "" else str(c) for c in cols)


def missing_from_cache(models) -> list[str]:
    """Labels of the models whose weights are not (fully) in the HF cache."""
    hf_cache = _settings()["hf_cache"]
    return [s.label for s in models
            if (resolve_local_snapshot(s, hf_cache) if s.is_vllm
                else resolve_local_gguf(s, hf_cache)) is None]


def vllm_runtime(st: dict, spec=None) -> str:
    """How node_launch.sh will run `vllm serve`: a description, or RuntimeError.

    Order: the model's `vllm_env` (models.conf), CERBERUS_VLLM_ENV, CERBERUS_VLLM_IMAGE."""
    env = (spec.vllm_env if spec is not None else None) or st.get("vllm_env", "")
    if env:
        vllm = Path(env) / "bin" / "vllm"
        if not os.access(vllm, os.X_OK):
            src = "vllm_env" if spec is not None and spec.vllm_env else "CERBERUS_VLLM_ENV"
            raise RuntimeError(f"{src}={env}: no executable {vllm}")
        return f"env {env}"
    if st.get("vllm_image"):
        return f"image {st['vllm_image']}"
    raise RuntimeError("vllm models need vllm_env in models.conf or CERBERUS_VLLM_ENV "
                       "(an env with vllm installed), or CERBERUS_VLLM_IMAGE (the vLLM .sif); see profiles/unina-h100.env")


def _health_ok(host: str, port: int) -> bool:
    # llama.cpp: 200 {"status":"ok"} (503 while loading); vLLM: 200 with an empty body.
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=3) as r:
            body = r.read().strip()
            return r.status == 200 and (not body or b'"ok"' in body)
    except Exception:
        return False


class StartupError(RuntimeError):
    """The servers did not come up: one died, its srun step ended, or the startup
    timeout passed. The message says which and why; the steps are already stopped."""


def startup_timeout(placements, st: dict) -> int:
    """Seconds to wait for all servers: the largest of the placed models.

    A model's `startup_timeout` (models.conf) wins; otherwise CERBERUS_HEALTH_TIMEOUT,
    or CERBERUS_HEALTH_TIMEOUT_VLLM for vLLM (compiles and captures CUDA graphs)."""
    out = 0
    for p in placements:
        t = getattr(p.spec, "startup_timeout", None)
        if t is None:
            t = max(st["health_timeout"], st["health_timeout_vllm"]) if p.spec.is_vllm \
                else st["health_timeout"]
        out = max(out, t)
    return out or st["health_timeout"]


@dataclass
class Deployment:
    """Servers started by `start()`; pass it to `stop()` to tear them down."""
    job: str
    rundir: Path
    endpoints: dict
    procs: list = field(default_factory=list)
    stopped: bool = False

    def alive(self) -> bool:
        return all(pr.poll() is None for pr in self.procs)


def start(config: Config, project_dir: Path, token: str | None = None,
          needs: list[placement.ModelNeed] | None = None,
          logdir: Path | None = None) -> Deployment:
    """Launch every model of `config` on the current SLURM allocation.

    Returns once all servers are healthy. `needs` lets the caller pass a placement
    input computed elsewhere (e.g. on the login node by `cerberus batch submit`),
    so the compute node does not re-read the GGUF headers over HTTP. `logdir` is
    where the server logs go (default: <project_dir>/.cerberus/<job>/logs).

    Raises StartupError, after stopping the srun steps, when a server dies, a step
    ends or the startup timeout passes before every server is healthy.
    """
    st = _settings()
    nodes = slurm_nodes()
    print(f"[cerberus] allocation: {len(nodes)} node(s): {' '.join(nodes)}")

    # 1-2. needs + placement
    if needs is None:
        print("[cerberus] computing VRAM needs and placement...")
        needs = placement.compute_needs(config, token=token)
    placements, n_used = placement.plan(needs, config.gpus_per_node, config.vram_gib,
                                         max_nodes=len(nodes))
    print(f"[cerberus] plan uses {n_used}/{len(nodes)} node(s):")
    for p in placements:
        print(f"  {p.instance}: node{p.node_idx} ({nodes[p.node_idx]}) "
              f"dev={p.device_arg} ctx={p.spec.ctx_size} (~{p.footprint_gib:.1f} GiB)")

    # 3. runtime dir + plan file (shared Lustre so all nodes read it).
    # In a job array SLURM_JOB_ID differs per task, so the dirs do not collide.
    job = os.environ.get("SLURM_JOB_ID", "local")
    rundir = project_dir / ".cerberus" / job
    rundir.mkdir(parents=True, exist_ok=True)
    logdir = Path(logdir) if logdir is not None else rundir / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    plan_tsv = rundir / "plan.tsv"
    parts = rundir / "endpoints.parts"
    parts.write_text("")  # truncate
    dead_file(parts).write_text("")  # servers that exited, written by node_launch.sh
    with plan_tsv.open("w") as fh:
        for p in placements:
            fh.write(plan_row(p, st["hf_cache"]) + "\n")
    for lbl, spec in {p.spec.label: p.spec for p in placements if p.spec.is_vllm}.items():
        print(f"[cerberus] {lbl}: vllm from {vllm_runtime(st, spec)}")

    # export settings for node_launch (srun propagates the environment)
    child_env = dict(os.environ)
    child_env.update({
        "CERBERUS_IMAGE": st["image"], "CERBERUS_VLLM_IMAGE": st["vllm_image"],
        "CERBERUS_VLLM_ENV": st["vllm_env"],
        "CERBERUS_SANDBOX": st["sandbox"], "CERBERUS_BIN": st["bin"],
        "CERBERUS_BIND": st["bind"], "HF_CACHE": st["hf_cache"],
        "CERBERUS_NGL": st["ngl"], "CERBERUS_THREADS": st["threads"],
        "CERBERUS_THREADS_HTTP": st["threads_http"],
        "CERBERUS_PORT_MIN": st["port_min"], "CERBERUS_PORT_MAX": st["port_max"],
        "CERBERUS_LOGDIR": str(logdir), "CERBERUS_NPROC": st["nproc"],
    })

    # 4. one srun step per used node
    used_nodes = sorted({p.node_idx for p in placements})
    dep = Deployment(job=job, rundir=rundir, endpoints={})
    steps: dict[int, subprocess.Popen] = {}
    for idx in used_nodes:
        host = nodes[idx]
        cmd = ["srun", "--nodes=1", "--ntasks=1", f"--nodelist={host}", "--overlap"]
        if st["propagate"]:
            cmd.append(f"--propagate={st['propagate']}")
        if st["srun_gres"]:
            cmd += st["srun_gres"].split()
        else:
            cmd.append(f"--gpus-per-node={config.gpus_per_node}")
        cmd += ["bash", str(NODE_LAUNCH), str(idx), str(plan_tsv), str(parts)]
        print(f"[cerberus] launching node {idx} ({host})")
        with open(logdir / f"node_{idx}_srun.log", "w") as srun_log:  # the child keeps its copy
            steps[idx] = subprocess.Popen(cmd, env=child_env, stdout=srun_log, stderr=srun_log)
        dep.procs.append(steps[idx])

    # 5. wait for every model to report host:port and become healthy
    timeout = startup_timeout(placements, st)
    print(f"[cerberus] server logs: {logdir}")
    print(f"[cerberus] waiting up to {timeout} s for the servers to become healthy")
    try:
        dep.endpoints = _await_ready(placements, nodes, parts, timeout, logdir, steps)
    except BaseException:
        stop(dep)
        raise
    return dep


def stop(dep: Deployment) -> None:
    """Stop the srun steps (and thus the servers) of a deployment. Idempotent."""
    if dep.stopped:  # the signal handler and up()'s finally both get here
        return
    dep.stopped = True
    print("\n[cerberus] tearing down (stopping srun steps)...")
    for pr in dep.procs:
        if pr.poll() is None:
            pr.terminate()
    for pr in dep.procs:
        try:
            pr.wait(timeout=15)
        except Exception:
            pr.kill()
    print("[cerberus] done.")


def write_endpoints(dep: Deployment, path: Path) -> Path:
    out = {
        "job_id": dep.job,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "models": dep.endpoints,
    }
    path.write_text(json.dumps(out, indent=2))
    return path


def up(config: Config, project_dir: Path, token: str | None = None) -> Path:
    dep = start(config, project_dir, token=token)

    signal.signal(signal.SIGINT, lambda *a: (stop(dep), sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda *a: (stop(dep), sys.exit(0)))

    # 6. write endpoints.json into the project dir
    ep_path = write_endpoints(dep, project_dir / "endpoints.json")
    print(f"[cerberus] ready — {len(dep.endpoints)} model(s). endpoints: {ep_path}")
    for label, m in dep.endpoints.items():
        print(f"  {label}: {m['base_url']}  (reasoning={m['reasoning']})")
        for r in m["replicas"][1:]:
            print(f"  {'':{len(label)}}  {r['base_url']}  (replica)")

    # 7. block, keeping servers up, until interrupted
    print("[cerberus] serving. Press Ctrl-C to stop.")
    try:
        while dep.alive():
            time.sleep(5)
        print("[cerberus] a node step exited; tearing down.")
    finally:
        stop(dep)
    return ep_path


def dead_file(parts: Path) -> Path:
    """Where node_launch.sh reports the servers that exited (see its header)."""
    return parts.with_suffix(".dead")


# Python exception lines ("RuntimeError: ...", "torch.OutOfMemoryError: ...").
_EXC = re.compile(r"\b[\w.]*(Error|Exception)\b:\s*\S")
_ERR = re.compile(r"error|failed|out of memory|abort|segmentation fault|killed", re.I)
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
# vLLM's prefix: "(EngineCore_DP0 pid=12) ERROR 11-13 10:00:01 [core.py:708] "
_VLLM_PREFIX = re.compile(r"^(\([^)]*\)\s*)?(ERROR|WARNING|INFO|CRITICAL)\s+\S+\s+\S+\s+\[[^\]]*\]\s*")


def error_line(lines: list[str]) -> str:
    """The line of a server log that best says why it died.

    vLLM prints the root cause (in the engine core's traceback) before the generic
    "Engine core initialization failed. See root cause above": take the last
    exception line that is not that one. Then any line that looks like an error
    (llama.cpp: "error loading model", "failed to initialize CUDA"), then the last
    non-empty line.
    """
    clean = [_VLLM_PREFIX.sub("", _ANSI.sub("", ln)).strip() for ln in lines]
    clean = [ln for ln in clean if any(c.isalnum() for c in ln)]  # not "-----"
    exc = [ln for ln in clean if _EXC.search(ln)]
    specific = [ln for ln in exc if "see root cause above" not in ln.lower()]
    for group in (specific, exc, [ln for ln in clean if _ERR.search(ln)], clean):
        if group:
            return group[-1][:300]
    return "(empty log)"


# A Go program (Apptainer/Singularity) that dies prints its reason first, then
# thousands of lines of goroutine dump: e.g. "runtime/cgo: pthread_create failed:
# Resource temporarily unavailable" (too many user threads, see ulimit -u).
_GO_FATAL = re.compile(r"^(runtime/cgo: |fatal error: |runtime: .*(failed|cannot|out of))")


def why_died(log: Path) -> str:
    """error_line() of a server log, or the Go runtime's fatal line at its top."""
    try:
        with open(log, errors="replace") as fh:
            head = [next(fh, "") for _ in range(40)]
    except OSError:
        head = []
    for ln in head:
        if _GO_FATAL.search(ln.strip()):
            return ln.strip()[:300]
    return error_line(_log_tail(log, 200))


def _read_dead(path: Path) -> dict[str, tuple[str, str, str, str]]:
    """instance -> (host, gpus, exit_code, backend), from node_launch.sh."""
    out = {}
    try:
        text = path.read_text()
    except OSError:
        return out
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) >= 5:
            out[f[0]] = (f[1], f[2], f[3], f[4])
    return out


def _log_tail(log: Path, n: int = 15) -> list[str]:
    try:
        return log.read_text(errors="replace").splitlines()[-n:]
    except OSError:
        return []


TAIL_LINES = 50  # lines of a server log shown when it fails to start


def _show_tail(log: Path, n: int = TAIL_LINES) -> None:
    lines = _log_tail(log, n)
    print(f"--- last {len(lines)} line(s) of {log} ---", file=sys.stderr)
    print("\n".join(lines) if lines else "(missing or empty)", file=sys.stderr)
    print(f"--- end of {log.name} ---", file=sys.stderr)


def _read_parts(parts: Path) -> list[list[str]]:
    """The lines of endpoints.parts, split; [] if it is missing (never raises)."""
    try:
        text = parts.read_text()
    except OSError:
        return []
    return [line.split("\t") for line in text.splitlines()]


def _await_ready(placements, nodes, parts: Path, timeout: int, logdir: Path,
                 steps: dict | None = None, interval: float = 3.0) -> dict:
    """Poll endpoints.parts until every server reports a port and passes /health.

    At every iteration, fails at once (StartupError), without waiting for the
    timeout, when a server exits during startup (reported by node_launch.sh in
    endpoints.dead) or when the srun step of a node ends before all of its servers
    are healthy. The error names the exit code; the last lines of the server log
    go to stderr. A missing endpoints.parts counts as "nothing reported yet".

    Returns the endpoints.json map: one entry per label, with the first replica in
    base_url/host/port (what older clients read) and every copy in `replicas`.
    """
    want = {p.instance for p in placements}
    reported: dict[str, tuple[str, int]] = {}
    dead_path = dead_file(parts)
    deadline = time.monotonic() + timeout
    warned_parts = False
    while True:
        if not parts.exists() and not warned_parts:
            print(f"[cerberus] WARNING: {parts} is missing (deleted?); "
                  "waiting for the servers anyway", file=sys.stderr)
            warned_parts = True
        for f in _read_parts(parts):
            if len(f) >= 3 and f[0] not in reported and f[2].isdigit():
                reported[f[0]] = (f[1], int(f[2]))
        healthy = {lbl: hp for lbl, hp in reported.items() if _health_ok(*hp)}
        if want <= set(healthy):
            out: dict = {}
            for p in placements:  # sorted by label order, then replica
                host, port = healthy[p.instance]
                rep = {"base_url": f"http://{host}:{port}/v1", "host": host, "port": port}
                if p.spec.label not in out:
                    out[p.spec.label] = {**rep, "reasoning": p.spec.reasoning != "off",
                                         "backend": p.spec.backend, "replicas": []}
                out[p.spec.label]["replicas"].append(rep)
            return out

        dead = {i: d for i, d in _read_dead(dead_path).items()
                if i in want and i not in healthy}
        if dead:
            msgs = []
            for inst, (host, gpus, rc, backend) in sorted(dead.items()):
                log = logdir / f"{inst}.log"
                why = why_died(log)
                print(f"[cerberus] ERROR: '{inst}' ({backend}) died during startup on "
                      f"{host}, GPU {gpus}, exit code {rc}\n  {why}\n  log: {log}",
                      file=sys.stderr)
                _show_tail(log)
                msgs.append(f"{inst} on {host} GPU {gpus} (exit {rc}): {why}")
            raise StartupError("server died during startup: " + "; ".join(msgs))

        for idx, pr in (steps or {}).items():
            if pr.poll() is None:
                continue
            # the step may end right after node_launch.sh wrote .dead: read it once more
            if _read_dead(dead_path).keys() & (want - set(healthy)):
                break
            pending = sorted(p.instance for p in placements
                             if p.node_idx == idx and p.instance not in healthy)
            if not pending:
                continue
            msgs = []
            for inst in pending:
                log = logdir / f"{inst}.log"
                _show_tail(log)
                if log.exists():
                    msgs.append(f"{inst}: {why_died(log)}")
            srun_log = logdir / f"node_{idx}_srun.log"
            _show_tail(srun_log, 15)
            raise StartupError(
                f"node {idx} ({nodes[idx]}): srun step exited with code {pr.returncode} "
                f"before {pending} became healthy"
                + (" — " + "; ".join(msgs) if msgs else "") + f"; logs in {logdir}")

        left = deadline - time.monotonic()
        if left <= 0:
            missing = sorted(want - set(healthy))
            for inst in missing:
                _show_tail(logdir / f"{inst}.log")
            never = [i for i in missing if i not in reported]
            raise StartupError(
                f"startup timeout ({timeout} s): not healthy: {missing}"
                + (f" (never reported a port: {never})" if never else "")
                + f"; logs in {logdir}. Raise startup_timeout in models.conf "
                  "if the model just needs longer to load")
        time.sleep(min(interval, left))
