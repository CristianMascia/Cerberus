"""[batch] propagate (sbatch e srun --propagate) e job id aggiornato nel manifest
quando job.sbatch viene risottomesso a mano."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cerberus import batch, monitor
from cerberus.config import ConfigError, _batch_from_table


class TestPropagateConfig(unittest.TestCase):
    def test_parsed(self):
        self.assertEqual(_batch_from_table({"propagate": "NONE"}).propagate, "NONE")
        self.assertIsNone(_batch_from_table({}).propagate)

    def test_must_be_string(self):
        with self.assertRaises(ConfigError):
            _batch_from_table({"propagate": 1})


class TestSrunPropagate(unittest.TestCase):
    def test_settings_from_env(self):
        from cerberus import deploy
        with mock.patch.dict(os.environ, {"CERBERUS_PROPAGATE": "NONE"}):
            self.assertEqual(deploy._settings()["propagate"], "NONE")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CERBERUS_PROPAGATE", None)
            self.assertEqual(deploy._settings()["propagate"], "")


class TestRecordJobId(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.bd = Path(self.d.name)
        self.man = {"shards": 1, "job_id": "111", "slurm": {}}
        (self.bd / "manifest.json").write_text(json.dumps(self.man))

    def tearDown(self):
        self.d.cleanup()

    def saved(self):
        return json.loads((self.bd / "manifest.json").read_text())["job_id"]

    def test_resubmitted_by_hand(self):
        with mock.patch.dict(os.environ, {"SLURM_ARRAY_JOB_ID": "222"}):
            batch.record_job_id(self.bd, self.man)
        self.assertEqual(self.saved(), "222")
        self.assertEqual(self.man["job_id"], "222")
        self.assertEqual([p.name for p in self.bd.iterdir()], ["manifest.json"])

    def test_same_job_untouched(self):
        before = (self.bd / "manifest.json").stat().st_mtime_ns
        with mock.patch.dict(os.environ, {"SLURM_ARRAY_JOB_ID": "111"}):
            batch.record_job_id(self.bd, self.man)
        self.assertEqual((self.bd / "manifest.json").stat().st_mtime_ns, before)

    def test_outside_slurm(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("SLURM_ARRAY_JOB_ID", None)
            batch.record_job_id(self.bd, self.man)
        self.assertEqual(self.saved(), "111")

    def test_monitor_follows_new_id(self):
        bt = monitor.BatchTracker(self.bd, dict(self.man), [])
        self.assertEqual(bt.job_id, "111")
        with mock.patch.dict(os.environ, {"SLURM_ARRAY_JOB_ID": "222"}):
            batch.record_job_id(self.bd, dict(self.man))
        bt.reload_manifest(lambda _p: None)
        self.assertEqual(bt.job_id, "222")

    def test_monitor_finds_pending_resubmit(self):
        # risottomesso a mano, ancora in coda: il task non ha scritto niente
        bt = monitor.BatchTracker(self.bd, dict(self.man), [])
        bt.reload_manifest(lambda _p: "333")
        self.assertEqual(bt.job_id, "333")

    def test_old_job_in_queue_does_not_win(self):
        bt = monitor.BatchTracker(self.bd, dict(self.man), [])
        bt.reload_manifest(lambda _p: "50")
        self.assertEqual(bt.job_id, "111")


if __name__ == "__main__":
    unittest.main()
