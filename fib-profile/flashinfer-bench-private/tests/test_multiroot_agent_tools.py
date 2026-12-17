"""CPU regression tests: /profile, /sanitize and /debug with a multi-root trace set.

``TraceSet.from_paths`` merges several dataset roots, and ``/evaluate`` serves all of them.
The NCU, sanitizer and debug tools used to reload the definition from ``trace_set.root``
(the primary root only), so definitions from a secondary root failed with "not found in
trace database". The scheduler now hands over the merged definition.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from flashinfer_bench.agents import debug as debug_mod
from flashinfer_bench.agents import ncu as ncu_mod
from flashinfer_bench.agents import sanitizer as sanitizer_mod
from flashinfer_bench.agents._definition import resolve_definition
from flashinfer_bench.agents.schema import function_to_schema, get_all_tool_schemas
from flashinfer_bench.data import Solution, TraceSet, Workload
from flashinfer_bench.serve import scheduler as scheduler_mod


def definition_json(name):
    return {
        "name": name,
        "op_type": "toy",
        "axes": {"N": {"type": "var"}},
        "inputs": {"x": {"shape": ["N"], "dtype": "float32"}},
        "outputs": {"y": {"shape": ["N"], "dtype": "float32"}},
        "reference": "import torch\n\ndef run(x):\n    return x.clone()\n",
    }


def solution_for(name):
    return Solution.model_validate({
        "name": f"{name}_sol",
        "definition": name,
        "author": "test",
        "spec": {"language": "python", "target_hardware": ["cuda"], "entry_point": "main.py::run",
                 "dependencies": [], "destination_passing_style": False},
        "sources": [{"path": "main.py", "content": "def run(x):\n    return x.clone()\n"}],
    })


WORKLOAD = Workload.model_validate({"uuid": "w0", "axes": {"N": 8}, "inputs": {"x": {"type": "random"}}})


class MultiRootFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.primary, self.secondary = base / "primary", base / "secondary"
        for root, name in ((self.primary, "toy_primary"), (self.secondary, "toy_secondary")):
            (root / "definitions" / "toy").mkdir(parents=True)
            (root / "definitions" / "toy" / f"{name}.json").write_text(json.dumps(definition_json(name)))
        self.trace_set = TraceSet.from_paths([self.primary, self.secondary])
        assert self.trace_set.root == self.primary
        assert {"toy_primary", "toy_secondary"} <= set(self.trace_set.definitions)

    def tearDown(self):
        self._tmp.cleanup()


def capture_runner_definition(captured):
    """run_managed_subprocess stand-in: record the definition.json written for the runner."""

    def fake_run(cmd, **_kwargs):
        data_dir = Path(cmd[cmd.index("--data-dir") + 1])
        captured.append(json.loads((data_dir / "definition.json").read_text())["name"])
        captured.append(cmd[cmd.index("--trace-set-path") + 1] if "--trace-set-path" in cmd else None)
        return NS(stdout="", stderr="", returncode=0)

    return fake_run


class ResolveDefinitionTest(MultiRootFixture):
    def test_reload_from_primary_root_misses_secondary_definition(self):
        # The old behavior, still used when no definition is handed over.
        out = resolve_definition(solution_for("toy_secondary"), None, str(self.primary))
        self.assertIsInstance(out, str)
        self.assertIn("not found in trace database", out)

    def test_reload_still_finds_primary_definition(self):
        out = resolve_definition(solution_for("toy_primary"), None, str(self.primary))
        self.assertEqual(out.name, "toy_primary")

    def test_handed_over_definition_is_used(self):
        definition = self.trace_set.definitions["toy_secondary"]
        out = resolve_definition(solution_for("toy_secondary"), definition, str(self.primary))
        self.assertIs(out, definition)

    def test_mismatched_definition_is_rejected(self):
        definition = self.trace_set.definitions["toy_primary"]
        out = resolve_definition(solution_for("toy_secondary"), definition, str(self.primary))
        self.assertTrue(out.startswith("ERROR:"))
        self.assertIn("does not match", out)


class AgentToolTest(MultiRootFixture):
    def run_tool(self, module, func, **kwargs):
        captured = []
        with patch.object(module.shutil, "which", return_value="/usr/bin/tool"), \
                patch.object(module, "run_managed_subprocess", side_effect=capture_runner_definition(captured)):
            result = func(solution_for("toy_secondary"), WORKLOAD, trace_set_path=str(self.primary),
                          _definition=self.trace_set.definitions["toy_secondary"], **kwargs)
        return result, captured

    def test_ncu_uses_secondary_definition(self):
        result, captured = self.run_tool(ncu_mod, ncu_mod.flashinfer_bench_run_ncu)
        self.assertNotIn("not found in trace database", result)
        self.assertEqual(captured[:2], ["toy_secondary", str(self.primary)])

    def test_sanitizer_uses_secondary_definition(self):
        result, captured = self.run_tool(sanitizer_mod, sanitizer_mod.flashinfer_bench_run_sanitizer,
                                         sanitizer_types=["memcheck"])
        self.assertNotIn("not found in trace database", result)
        self.assertEqual(captured[:2], ["toy_secondary", str(self.primary)])

    def test_debug_uses_secondary_definition(self):
        result, captured = self.run_tool(debug_mod, debug_mod.flashinfer_bench_debug_solution,
                                         sanitizer_types=["memcheck"], enable_coredump=False,
                                         tmpdir=self._tmp.name)
        self.assertNotIn("not found in trace database", json.dumps(result, default=str))
        self.assertEqual(captured[:2], ["toy_secondary", str(self.primary)])

    def test_without_definition_tools_keep_reloading(self):
        with patch.object(ncu_mod.shutil, "which", return_value="/usr/bin/ncu"):
            result = ncu_mod.flashinfer_bench_run_ncu(
                solution_for("toy_secondary"), WORKLOAD, trace_set_path=str(self.primary))
        self.assertIn("not found in trace database", result)


class SchedulerTest(MultiRootFixture):
    def worker(self):
        obj = scheduler_mod._GPUWorkerThread.__new__(scheduler_mod._GPUWorkerThread)
        obj._trace_set = self.trace_set
        obj._device = "cuda:0"
        obj._config = NS(timeout_seconds=60)
        obj._gpu_worker = Mock()
        obj._gpu_worker.is_healthy.return_value = True
        obj._restart_worker = Mock()
        obj._resolve_workloads = Mock(return_value=[WORKLOAD])
        obj._admit_external_task = Mock()
        return obj

    def task(self):
        return NS(definition_name="toy_secondary", solution=solution_for("toy_secondary"), timeout=None,
                  ncu_set="basic", ncu_sections=None, ncu_metrics=None, ncu_kernel_name=None,
                  ncu_page="details", ncu_path="ncu", ncu_timeout=60, ncu_max_lines=None,
                  sanitizer_types=["memcheck"], sanitizer_path="compute-sanitizer", sanitizer_timeout=60,
                  sanitizer_max_lines=None, sanitizer_print_limit=None, debug_source_context_lines=4,
                  debug_enable_coredump=False, debug_coredump_grace_seconds=0)

    def check(self, method, tool_name, result):
        tool = Mock(return_value=result)
        with patch.object(scheduler_mod, tool_name, tool):
            method(self.worker(), self.task())
        kwargs = tool.call_args.kwargs
        self.assertIs(kwargs["_definition"], self.trace_set.definitions["toy_secondary"])
        self.assertEqual(kwargs["trace_set_path"], str(self.primary))

    def test_profile_task_hands_over_definition(self):
        self.check(scheduler_mod._GPUWorkerThread._profile_task, "flashinfer_bench_run_ncu", "ok")

    def test_sanitize_task_hands_over_definition(self):
        self.check(scheduler_mod._GPUWorkerThread._sanitize_task, "flashinfer_bench_run_sanitizer", "ok")

    def test_debug_task_hands_over_definition(self):
        self.check(scheduler_mod._GPUWorkerThread._debug_task, "flashinfer_bench_debug_solution",
                   {"metadata": {}})


class ToolSchemaTest(unittest.TestCase):
    def test_internal_parameter_not_exposed(self):
        for func in (ncu_mod.flashinfer_bench_run_ncu, sanitizer_mod.flashinfer_bench_run_sanitizer):
            self.assertNotIn("_definition", function_to_schema(func)["parameters"]["properties"])
        for schema in get_all_tool_schemas():
            self.assertFalse(any(k.startswith("_") for k in schema["parameters"]["properties"]), schema["name"])


if __name__ == "__main__":
    unittest.main()
