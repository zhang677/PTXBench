"""Build a separate, blob-free Qwen3 QKV GEMM dataset for M-tail testing."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from uuid import UUID, uuid5

SOURCE = Path(__file__).resolve().parents[1] / "dataset"
NAME = "gemm_n7168_k5120"
# Single-token decode, then either side of common row-tile boundaries.
ROWS = (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257)


def build(root: Path) -> None:
    """Derive stable IDs from the bundled workload and the new axis value."""
    template = SOURCE / "workloads" / "gemm" / f"{NAME}.jsonl"
    original = json.loads(template.read_text())
    workload = original["workload"]
    namespace = UUID(workload["uuid"])
    rows = []
    for m in ROWS:
        variant = dict(workload, axes={"M": m}, uuid=str(uuid5(namespace, f"M={m}")))
        rows.append(json.dumps(dict(original, workload=variant)))
    # Never modify the mounted dataset or overwrite previous results.
    root.mkdir(parents=True, exist_ok=False)
    definition = Path("definitions") / "gemm" / f"{NAME}.json"
    (root / definition).parent.mkdir(parents=True)
    copyfile(SOURCE / definition, root / definition)
    output = root / template.relative_to(SOURCE)
    output.parent.mkdir(parents=True)
    output.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new dataset directory")
    build(parser.parse_args().output)
