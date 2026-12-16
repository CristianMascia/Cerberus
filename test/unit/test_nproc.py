"""node_launch.sh alza il limite soft dei processi/thread utente (ulimit -u)
prima di avviare i server: su sibisco è 100 sui nodi di calcolo e con 2 repliche
vLLM Apptainer crasha ("pthread_create failed: Resource temporarily unavailable").
Gira il vero node_launch.sh con un vllm finto che scrive il limite che vede."""

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

NODE_LAUNCH = Path(__file__).resolve().parents[2] / "cerberus" / "node_launch.sh"

FAKE_VLLM = """#!/usr/bin/env bash
ulimit -Su > "$NPROC_OUT"
echo "${GOMAXPROCS:-unset}" > "$NPROC_OUT.go"
exit 0
"""


def hard_limit() -> str:
    return subprocess.run(["bash", "-c", "ulimit -Hu"], capture_output=True,
                          text=True).stdout.strip()


@unittest.skipIf(hard_limit() not in ("unlimited",) and int(hard_limit() or 0) <= 200,
                 "hard ulimit -u too low for this test")
class TestNodeLaunchNproc(unittest.TestCase):
    def launch(self, nproc, soft="100"):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            env = root / "vllm-env"
            (env / "bin").mkdir(parents=True)
            vllm = env / "bin" / "vllm"
            vllm.write_text(FAKE_VLLM)
            vllm.chmod(vllm.stat().st_mode | stat.S_IXUSR)
            snap = "hub/models--Qwen--Qwen3-8B/snapshots/" + "a" * 40
            plan = root / "plan.tsv"
            plan.write_text("\t".join([
                "0", "q", f"/hf/{snap}", "CUDA0", "10000", "64", "auto", "off", "-", "-",
                "vllm", "1", "0.9", "-", "q", str(env)]) + "\n")
            parts = root / "endpoints.parts"
            parts.write_text("")
            out_file = root / "nproc.txt"
            path = os.pathsep.join(p for p in ("/usr/bin", "/bin") if os.path.isdir(p))
            run_env = {"PATH": path, "HOME": str(root), "HF_CACHE": str(root / "hf"),
                       "CERBERUS_LOGDIR": str(root / "logs"), "NPROC_OUT": str(out_file)}
            if nproc is not None:
                run_env["CERBERUS_NPROC"] = nproc
            # come su sibisco: soft basso, hard più alto
            out = subprocess.run(
                ["bash", "-c", f'ulimit -Su {soft} && exec bash "$@"', "_",
                 str(NODE_LAUNCH), "0", str(plan), str(parts)],
                env=run_env, capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.gomaxprocs = Path(str(out_file) + ".go").read_text().strip()
            return out_file.read_text().strip(), out.stdout

    def test_default_raises_to_hard(self):
        seen, log = self.launch(None)
        self.assertEqual(seen, hard_limit())
        self.assertIn("ulimit -u): 100 ->", log)

    def test_number(self):
        self.assertEqual(self.launch("150")[0], "150")

    def test_gomaxprocs_default(self):
        self.launch(None)
        self.assertEqual(self.gomaxprocs, "4")

    def test_number_never_lowers(self):
        self.assertEqual(self.launch("50")[0], "100")

    def test_number_capped_at_hard(self):
        if hard_limit() == "unlimited":
            self.skipTest("no hard limit")
        self.assertEqual(self.launch(str(int(hard_limit()) + 1000))[0], hard_limit())

    def test_off(self):
        self.assertEqual(self.launch("off")[0], "100")

    def test_garbage_is_not_fatal(self):
        seen, log = self.launch("tanti")
        self.assertEqual(seen, "100")
        self.assertIn("WARNING: CERBERUS_NPROC='tanti'", log)


class TestSbatchNproc(unittest.TestCase):
    def sbatch(self, nproc):
        from unittest import mock
        from cerberus import batch
        man = {"slurm": {"cpus_per_task": 10, "time": "1:00:00"}, "shards": 1,
               "gpus_per_node": 2}
        env = {} if nproc is None else {"CERBERUS_NPROC": nproc}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env):
            if nproc is None:
                os.environ.pop("CERBERUS_NPROC", None)
            return batch.write_sbatch(Path(d), man, python="py").read_text()

    def body(self, text):
        return [ln for ln in text.splitlines() if ln and not ln.startswith("#")]

    def test_default_first_command(self):
        body = self.body(self.sbatch(None))
        self.assertEqual(body[0], "set -euo pipefail")
        self.assertTrue(body[1].startswith('ulimit -Su "$(ulimit -Hu)"'))
        self.assertIn("batch run", body[-1])

    def test_number(self):
        self.assertTrue(self.body(self.sbatch("1000"))[1].startswith("ulimit -Su 1000 "))

    def test_off(self):
        self.assertNotIn("ulimit", self.sbatch("off"))

    def test_line_runs_under_set_e(self):
        line = self.body(self.sbatch(None))[1]
        out = subprocess.run(["bash", "-c", f"set -euo pipefail; ulimit -Su 100; {line}; "
                              "ulimit -Su"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), hard_limit())


if __name__ == "__main__":
    unittest.main()
