"""`cerberus batch run` quando i server non partono: fallisce subito (non all'health
timeout), con exit code e coda del log del server, ferma gli step srun ed esce con
codice != 0, così SLURM segna il task FAILED. I log dei server stanno in
<batch_dir>/logs/shard_<i>_<jobid>/.

Il test end-to-end usa un `srun` e uno `scontrol` finti nel PATH e un `vllm` finto
che esce subito: gira il vero node_launch.sh, senza GPU né SLURM."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from cerberus import batch, deploy
from cerberus.config import ConfigError, load_config

REPO = Path(__file__).resolve().parents[2]

FAKE_SRUN = """#!/usr/bin/env bash
# srun finto: salta le opzioni (--nodes=1 ...) ed esegue il comando qui
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do shift; done
exec "$@"
"""
FAKE_SCONTROL = """#!/usr/bin/env bash
# scontrol show hostnames <list>
echo "$3"
"""
FAKE_VLLM_DIES = """#!/usr/bin/env bash
echo "INFO starting vllm serve $*"
for i in $(seq 1 60); do echo "log line $i"; done
echo "RuntimeError: CUDA error: no kernel image is available for execution on the device"
exit 3
"""
FAKE_VLLM_HANGS = """#!/usr/bin/env bash
echo "loading weights..."
exec sleep 300
"""


def exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


CONF = """
[allocation]
gpus_per_node = 1
[defaults]
startup_timeout = {timeout}
[[model]]
label = "q"
backend = "vllm"
hf_repo = "Org/Q"
alloc_mode = "MANUAL"
num_gpus = 1
max_input_tokens = 100
max_output_tokens = 50
vllm_env = "{env}"
"""


class BatchStartupCase(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = Path(self.d.name)

    def tearDown(self):
        self.d.cleanup()

    def make_batch(self, vllm_script: str, timeout: int = 600) -> Path:
        r = self.root
        env = r / "vllm-env"
        exe(env / "bin" / "vllm", vllm_script)
        # snapshot completo nella cache HF, così plan_row lo trova
        repo = r / "hf" / "hub" / "models--Org--Q"
        snap = repo / "snapshots" / ("a" * 40)
        snap.mkdir(parents=True)
        for f in ("config.json", "tokenizer.json", "model.safetensors"):
            (snap / f).write_text("{}")
        (repo / "refs").mkdir()
        (repo / "refs" / "main").write_text("a" * 40)

        conf = r / "models.conf"
        conf.write_text(CONF.format(timeout=timeout, env=env))
        inp = r / "in.jsonl"
        inp.write_text(json.dumps({"custom_id": "1", "model": "q",
                                   "messages": [{"role": "user", "content": "ciao"}]}) + "\n")
        bd = r / "bd"
        manifest = batch.prepare(load_config(conf), inp, bd, estimate=False)
        manifest["needs"] = [{"label": "q", "num_gpus": 1, "footprint_gib": 10.0}]
        (bd / "manifest.json").write_text(json.dumps(manifest))
        exe(r / "bin" / "srun", FAKE_SRUN)
        exe(r / "bin" / "scontrol", FAKE_SCONTROL)
        return bd

    def run_env(self) -> dict:
        path = os.pathsep.join([str(self.root / "bin"), "/usr/bin", "/bin"])
        return {"PATH": path, "HOME": str(self.root), "HF_HOME": str(self.root / "hf"),
                "SLURM_JOB_NODELIST": "fakenode", "SLURM_JOB_ID": "1001",
                "SLURM_ARRAY_JOB_ID": "1000", "SLURM_ARRAY_TASK_ID": "0",
                "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(REPO),
                "CERBERUS_HEALTH_TIMEOUT": "600", "CERBERUS_HEALTH_TIMEOUT_VLLM": "1500"}

    def batch_run(self, bd: Path, timeout: float = 60):
        return subprocess.run([sys.executable, "-m", "cerberus", "batch", "run",
                               "--batch-dir", str(bd), "--shard", "0"],
                              env=self.run_env(), capture_output=True, text=True,
                              timeout=timeout)


class TestBatchRunServerDies(BatchStartupCase):
    def test_fails_fast_with_exit_code_and_log(self):
        bd = self.make_batch(FAKE_VLLM_DIES)
        t0 = time.monotonic()
        out = self.batch_run(bd)
        elapsed = time.monotonic() - t0
        err = out.stdout + out.stderr
        self.assertLess(elapsed, 20, err)           # non i 1500 s dell'health timeout vLLM
        self.assertEqual(out.returncode, 1, err)     # SLURM: FAILED
        self.assertNotIn("Traceback", out.stderr)    # errore chiaro, non un traceback
        self.assertIn("servers did not start", out.stderr)
        self.assertIn("exit 3", out.stderr)
        self.assertIn("no kernel image is available", out.stderr)
        self.assertIn("log line 20", out.stderr)     # coda del log (~50 righe)
        self.assertNotIn("log line 5\n", out.stderr)
        self.assertIn("tearing down", out.stdout)
        # log del server accanto all'output SLURM del task
        log = bd / "logs" / "shard_0_1000" / "q.log"
        self.assertTrue(log.is_file(), sorted(p.name for p in (bd / "logs").iterdir()))
        self.assertIn("no kernel image", log.read_text())
        self.assertIn(str(log.parent), out.stdout)

    def test_run_shard_raises_startup_error(self):
        bd = self.make_batch(FAKE_VLLM_DIES)
        old = dict(os.environ)
        os.environ.clear()
        os.environ.update(self.run_env())
        try:
            t0 = time.monotonic()
            with self.assertRaises(deploy.StartupError) as cm:
                batch.run_shard(bd, 0)
            self.assertLess(time.monotonic() - t0, 20)
        finally:
            os.environ.clear()
            os.environ.update(old)
            import signal
            signal.signal(signal.SIGTERM, signal.SIG_DFL)  # run_shard lo cambia
        self.assertIn("(exit 3)", str(cm.exception))


class TestBatchRunTimeout(BatchStartupCase):
    def test_startup_timeout_from_conf(self):
        bd = self.make_batch(FAKE_VLLM_HANGS, timeout=2)
        t0 = time.monotonic()
        out = self.batch_run(bd)
        err = out.stdout + out.stderr
        self.assertLess(time.monotonic() - t0, 30, err)
        self.assertEqual(out.returncode, 1, err)
        self.assertNotIn("Traceback", out.stderr)
        self.assertIn("startup timeout (2 s)", out.stderr)
        self.assertIn("loading weights", out.stderr)
        # il vllm finto (sleep 300) è stato fermato dal teardown
        ps = subprocess.run(["pgrep", "-f", "sleep 300"], capture_output=True, text=True)
        self.assertEqual(ps.stdout.strip(), "", "server left running")


def placed(inst, timeout=None, vllm=True):
    return SimpleNamespace(instance=inst, node_idx=0,
                           spec=SimpleNamespace(label=inst, reasoning="off",
                                                backend="vllm" if vllm else "llamacpp",
                                                is_vllm=vllm, startup_timeout=timeout))


class TestAwaitReadyEdges(unittest.TestCase):
    def test_missing_parts_does_not_crash(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            parts = root / "endpoints.parts"   # mai creato (o cancellato)
            t0 = time.monotonic()
            with self.assertRaises(deploy.StartupError) as cm:
                deploy._await_ready([placed("q")], ["n"], parts, 1, root, interval=0.2)
            self.assertLess(time.monotonic() - t0, 3)
            self.assertIn("never reported a port", str(cm.exception))

    def test_step_completed_exit_0(self):
        # lo step srun finisce con exit 0 (COMPLETED) senza che il server sia pronto
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "q.log").write_text("ValueError: bad config\n")
            pr = subprocess.Popen([sys.executable, "-c", "pass"])
            pr.wait()
            with self.assertRaises(deploy.StartupError) as cm:
                deploy._await_ready([placed("q")], ["n"], root / "endpoints.parts", 3600,
                                    root, {0: pr})
            msg = str(cm.exception)
            self.assertIn("exited with code 0", msg)
            self.assertIn("ValueError: bad config", msg)


class TestStartupTimeoutSetting(unittest.TestCase):
    ST = {"health_timeout": 600, "health_timeout_vllm": 1500}

    def test_defaults_per_backend(self):
        self.assertEqual(deploy.startup_timeout([placed("a", vllm=False)], self.ST), 600)
        self.assertEqual(deploy.startup_timeout([placed("a", vllm=False), placed("b")],
                                                self.ST), 1500)

    def test_conf_wins(self):
        self.assertEqual(deploy.startup_timeout([placed("a", 120)], self.ST), 120)
        self.assertEqual(deploy.startup_timeout([placed("a", 120), placed("b", 3000)],
                                                self.ST), 3000)

    def test_config_validation(self):
        with tempfile.TemporaryDirectory() as d:
            conf = Path(d) / "m.conf"
            base = CONF.format(timeout=60, env="/x")
            conf.write_text(base)
            self.assertEqual(load_config(conf).models[0].startup_timeout, 60)
            conf.write_text(base.replace("startup_timeout = 60", "startup_timeout = 0"))
            with self.assertRaises(ConfigError):
                load_config(conf)
            conf.write_text(base.replace("startup_timeout = 60", "startup_timeout = \"1m\""))
            with self.assertRaises(ConfigError):
                load_config(conf)


if __name__ == "__main__":
    unittest.main()
