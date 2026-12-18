"""PTXBench runtime instruction qualification from NCU source pages."""
from __future__ import annotations

from collections import Counter
import re


HOPPER_MMA = {"HGMMA", "QGMMA", "IGMMA", "BGMMA"}
BLACKWELL_MMA = {"UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCOMMA"}
TMA_TENSOR = {"UTMALDG", "UTMASTG"}
TMA_BULK = {"UBLKCP"}
TMEM_WRITES = {"UTCCP", "STTM", "STT"}
CLUSTER = {"UCGABAR", "UCGABAR_ARV", "UCGABAR_WAIT"}


def classify(report: str, gpu: str) -> dict:
    """Sum predicate-enabled thread counts across all launches in the NVTX range."""
    if gpu not in {"H100", "H200", "B200"}:
        raise ValueError(f"unsupported GPU: {gpu}")
    kernels = re.findall(r'==PROF== Profiling "([^"]+)"', report)
    if (not kernels or "==PROF== Disconnected" not in report or "==ERROR==" in report
            or report.startswith("ERROR:") or "[Output truncated:" in report
            or report.count("Kernel Name") < len(kernels)):
        raise ValueError("failed or incomplete NCU report")

    counts = Counter()
    rows = 0
    for line in report.splitlines():
        fields = line.lstrip()
        if not fields.startswith("0x"):
            continue
        parts = fields.split()
        if len(parts) < 4 or not all(n.replace(",", "").isdigit() for n in parts[-2:]):
            raise ValueError(f"invalid NCU source counters: {line[:160]}")
        opcode = parts[2] if parts[1].startswith("@") else parts[1]
        counts[opcode.split(".")[0]] += int(parts[-1].replace(",", ""))
        rows += 1
    if not rows or not any(counts.values()):
        raise ValueError("missing executed NCU source counters")

    active = {op for op, n in counts.items() if n > 0}
    if gpu in {"H100", "H200"}:
        compute = bool(active & HOPPER_MMA)
    else:
        compute = bool(active & BLACKWELL_MMA and active & {"LDTM", "LDT"})
    tensor = bool(active & TMA_TENSOR)
    bulk = bool(active & TMA_BULK)
    tma = tensor or bulk
    tmem = gpu == "B200" and bool(active & TMEM_WRITES)
    cluster = bool(active & CLUSTER)
    movement = tma or tmem or cluster
    return dict(C=compute, D=movement, Inst=compute or movement,
                D_tma=tma, D_tma_tensor=tensor, D_tma_bulk=bulk, D_tmem=tmem, D_cluster=cluster,
                kernels=kernels, source_rows=rows, thread_inst_executed_true=dict(counts))
