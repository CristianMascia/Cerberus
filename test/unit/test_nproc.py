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
ulimit -Sv > "$NPROC_OUT.v"
exit 0
"""


def hard_limit() -> str:
    return subprocess.run(["bash", "-c", "ulimit -Hu"], capture_output=True,
                          text=True).stdout.strip()


@unittest.skipIf(hard_limit() not in ("unlimited",) and int(hard_limit() or 0) <= 200,
                 "hard ulimit -u too low for this test")
class TestNodeLaunchNproc(unittest.TestCase):
    def launch(self, nproc, soft="100", vmem=None):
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
                ["bash", "-c", f'ulimit -Su {soft} && {f"ulimit -Sv {vmem} &&" if vmem else ""} exec bash "$@"', "_",
                 str(NODE_LAUNCH), "0", str(plan), str(parts)],
                env=run_env, capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.vmem = Path(str(out_file) + ".v").read_text().strip()
            self.gomaxprocs = Path(str(out_file) + ".go").read_text().strip()
            return out_file.read_text().strip(), out.stdout

    def test_default_raises_to_hard(self):
        seen, log = self.launch(None)
        self.assertEqual(seen, hard_limit())
        self.assertIn("ulimit -u): 100 ->", log)

    def test_number(self):
        self.assertEqual(self.launch("150")[0], "150")

    def test_vmem_raised(self):
        # sibisco: ulimit -v 1 GB copiato dal login node
        _, log = self.launch(None, vmem="1048576")
        hard = subprocess.run(["bash", "-c", "ulimit -Hv"], capture_output=True,
                              text=True).stdout.strip()
        self.assertEqual(self.vmem, hard)
        if hard != "1048576":
            self.assertIn("ulimit -v: 1048576 ->", log)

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


class TestSbatchLimits(unittest.TestCase):
    def sbatch(self, nproc=None, propagate=None):
        from unittest import mock
        from cerberus import batch
        man = {"slurm": {"cpus_per_task": 10, "time": "1:00:00", "propagate": propagate},
               "shards": 1, "gpus_per_node": 2}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}):
            os.environ.pop("CERBERUS_NPROC", None)
            if nproc is not None:
                os.environ["CERBERUS_NPROC"] = nproc
            return batch.write_sbatch(Path(d), man, python="py").read_text()

    def body(self, text):
        return [ln for ln in text.splitlines() if ln and not ln.startswith("#")]

    def test_limits_first(self):
        body = self.body(self.sbatch())
        self.assertEqual(body[0], "set -euo pipefail")
        self.assertEqual(body[1:6], [f'ulimit -S{o} "$(ulimit -H{o})" 2>/dev/null || true'
                                     for o in "vdmsu"])
        self.assertIn("ulimit -a", body)
        self.assertIn("batch run", body[-1])
        self.assertNotIn("--propagate", self.sbatch())

    def test_nproc_number_and_off(self):
        self.assertIn("ulimit -Su 1000 ", self.sbatch("1000"))
        self.assertNotIn("ulimit -Su", self.sbatch("off"))

    def test_propagate(self):
        text = self.sbatch(propagate="NONE")
        self.assertIn("#SBATCH --propagate=NONE\n", text)
        self.assertIn("export CERBERUS_PROPAGATE=NONE\n", text)

    def test_runs_under_set_e(self):
        # come sul login di sibisco: soft bassi, hard più alti
        body = self.body(self.sbatch())[1:-1]
        script = "set -euo pipefail; ulimit -Su 100; ulimit -Sv 1048576\n" + "\n".join(body) \
            + "\necho; ulimit -Su; ulimit -Sv"
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        last = out.stdout.strip().splitlines()[-2:]
        self.assertEqual(last, [hard_limit(), subprocess.run(
            ["bash", "-c", "ulimit -Hv"], capture_output=True, text=True).stdout.strip()])
        self.assertIn("max user processes", out.stdout)  # ulimit -a


if __name__ == "__main__":
    unittest.main()
