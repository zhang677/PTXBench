"""Per-instruction NVBit evidence when Nsight's counter library cannot load."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

from runtime_sass import MATCHED, MATCHED_OPCODE, source_row

VERSION = "1.8.2"
SHA256 = "fa2728c8921fdcb8e761fd62b2173a2492b47da3605f9ab9510e006772e48eee"
FORMAT = "sass-sites-v1"


def install(sandbox, folder, path, gpu):
    """Use the pinned NVBit distribution's CMake rules for our two CUDA files."""
    here = Path(__file__).parent
    wrapper = (here / "nvbit_runner.py").read_text()
    host = (here / "nvbit/sites.cu").read_text().replace("__MATCHED_OPCODE__", MATCHED_OPCODE)
    device = (here / "nvbit/inject_funcs.cu").read_text()
    arch = "100a" if gpu == "B200" else "90a"
    script = rf"""exec 2>&1
set -eu
cd "$(mktemp -d)"
curl -fsSL --retry 3 https://github.com/NVlabs/NVBit/releases/download/v{VERSION}/nvbit-Linux-x86_64-{VERSION}.tar.bz2 -o nvbit.tar.bz2
echo '{SHA256}  nvbit.tar.bz2' | sha256sum --check
tar -xjf nvbit.tar.bz2
cd nvbit_release_x86_64
cat > tools/opcode_hist/opcode_hist.cu <<'HOST'
{host}
HOST
cat > tools/opcode_hist/inject_funcs.cu <<'DEVICE'
{device}
DEVICE
uv pip install --target ./cmake-tools cmake==3.31.6
cmake="$PWD/cmake-tools/cmake/data/bin/cmake"
"$cmake" -S tools/opcode_hist -B build -DNVBIT_TOOL_CUDA_ARCHITECTURES={arch}
"$cmake" --build build -j2
cp build/opcode_hist.so /opt/ptxbench-hist.so
cat > {path} <<'RUNNER'
{wrapper}
RUNNER
chmod +x {path}
"""
    process = sandbox.exec("bash", "-c", script, timeout=300)
    log = process.stdout.read() + process.stderr.read()
    process.wait()
    target = folder / "nvbit_build.log"
    target.write_text(log)
    if process.returncode:
        raise RuntimeError(f"NVBit setup failed, see {target}\n{log[-800:]}")


def nvbit_counts(report):
    """Validate every launch, retaining zero-hit rows and repeated launches."""
    if (report.startswith("ERROR:") or "[Output truncated:" in report
            or report.count("BEGIN NVBIT RANGE") != 1 or report.count("END NVBIT RANGE") != 1):
        raise ValueError("failed or incomplete NVBit report")
    body, end, _ = report.partition("BEGIN NVBIT RANGE")[2].partition("END NVBIT RANGE")
    if not end:
        raise ValueError("invalid NVBit measurement range")
    counts = Counter()
    kernels, matched_lines = [], []
    for chunk in re.split(r"^NVBIT KERNEL ", body, flags=re.M)[1:]:
        header, _, data = chunk.partition("\n")
        index, _, name = header.partition(" ")
        lines, marker, trailer = data.partition("NVBIT END ")
        rows = lines.splitlines()
        if (index != str(len(kernels)) or not name or not marker
                or trailer.partition("\n")[0] != f"{index} {len(rows)}"):
            raise ValueError("incomplete NVBit launch record")
        kernels.append(name)
        addresses = set()
        exits = 0
        for line in rows:
            opcode, warps, threads, normalized = source_row(line)
            address = int(normalized.split()[0], 16)
            if address in addresses or threads > 32 * warps:
                raise ValueError(f"invalid NVBit counters: {line[:160]}")
            addresses.add(address)
            counts[opcode] += threads
            if opcode == "EXIT":
                exits += threads
            elif MATCHED.fullmatch(opcode):
                matched_lines.append(normalized)
            else:
                raise ValueError(f"unexpected NVBit opcode: {opcode}")
        if not exits:
            raise ValueError("missing executed NVBit EXIT")
    if not kernels:
        raise ValueError("missing NVBit launches")
    return counts, kernels, matched_lines
