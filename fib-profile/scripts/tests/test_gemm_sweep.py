"""Exercise the optional workload set and the smoke client without CUDA."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gemm_sweep
import verify_service


class SweepTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "sweep"
        gemm_sweep.build(self.root)
        self.path = next(self.root.rglob("*.jsonl"))
        self.rows = [json.loads(line)["workload"] for line in self.path.read_text().splitlines()]
        self.definition = json.loads(next(self.root.rglob("*.json")).read_text())

    def test_dataset(self):
        self.assertEqual(len({UUID(w["uuid"]) for w in self.rows}), 11)
        self.assertEqual([w["axes"]["M"] for w in self.rows], list(gemm_sweep.ROWS))
        for row in self.rows:
            self.assertEqual(set(row["inputs"]), set(self.definition["inputs"]))
            self.assertTrue(all(x["type"] == "random" for x in row["inputs"].values()))
        other = self.root.parent / "other"
        gemm_sweep.build(other)
        self.assertEqual(self.path.read_bytes(), next(other.rglob("*.jsonl")).read_bytes())
        with self.assertRaises(FileExistsError):
            gemm_sweep.build(self.root)

    def test_wrong_axis(self):
        health = {"status": "ok", "queue_size": 0, "backends": [{"healthy": True, "url": "mock"}]}
        self.rows[0]["axes"]["M"] = 8192
        with patch.object(verify_service, "request_json", side_effect=[health, self.definition, self.rows]):
            with self.assertRaisesRegex(RuntimeError, "wrong workloads"):
                verify_service.check_metadata("mock", 1, 1, self.root)

    def test_each_workload_must_pass_once(self):
        traces = [{"workload": w, "evaluation": {"status": "PASSED"}} for w in reversed(self.rows)]
        case = (gemm_sweep.NAME, self.definition, self.rows)
        result = {"status": "completed", "traces": traces}
        with patch.object(verify_service, "request_json", side_effect=[{"task_id": "1"}, result] * 2):
            verify_service.evaluate_reference("mock", case, 10)
            traces[0] = traces[1]
            with self.assertRaisesRegex(RuntimeError, "wrong workload IDs"):
                verify_service.evaluate_reference("mock", case, 10)
