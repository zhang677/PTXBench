"""PTXBench runtime instruction qualification and Nsight source page parsing."""
from __future__ import annotations

from collections import Counter
import re


HOPPER_MMA = {"HGMMA", "QGMMA", "IGMMA", "BGMMA"}
BLACKWELL_MMA = {"UTCHMMA", "UTCQMMA", "UTCIMMA", "UTCOMMA"}
TMEM_READS = {"LDTM", "LDT"}
TMA_TENSOR = {"UTMALDG", "UTMASTG"}
TMA_BULK = {"UBLKCP"}
TMEM_WRITES = {"UTCCP", "STTM", "STT"}
CLUSTER = {"UCGABAR", "UCGABAR_ARV", "UCGABAR_WAIT"}

# Keep audit rows (including zero counts) separate from the qualification rule.
# Also embedded in the NVBit tool, so use syntax shared with C++ ECMAScript regex.
MATCHED_OPCODE = (r"[A-Z0-9]*GMMA|UTMA[A-Z0-9_]*|UTC[A-Z0-9_]*|LDTM?|STTM?|"
                  r"STAS|REDAS|UBLKCP|UCGABAR(_ARV|_WAIT)?")
MATCHED = re.compile(MATCHED_OPCODE)


def source_row(line):
    """Return normalized SASS with the warp and predicate-on thread counters."""
    fields = line.split()
    if (len(fields) < 4 or not re.fullmatch(r"0x[0-9a-fA-F]+", fields[0])
            or not all(re.fullmatch(r"[0-9]+(?:,[0-9]{3})*", n) for n in fields[-2:])):
        raise ValueError(f"invalid SASS source counters: {line[:160]}")
    # NVBit's disassembler appends a semicolon. NCU omits it.
    instruction = " ".join(fields[1:-2]).removesuffix(";").strip()
    tokens = instruction.split()
    index = 1 if instruction.startswith("@") else 0
    if index >= len(tokens):
        raise ValueError(f"missing SASS opcode: {line[:160]}")
    opcode = tokens[index].split(".")[0]
    warps, threads = (int(n.replace(",", "")) for n in fields[-2:])
    return opcode, warps, threads, f"{fields[0]} {instruction} {warps} {threads}"


def classify(report: str, gpu: str) -> dict:
    """Sum predicate-enabled thread counts across all launches in the NVTX range."""
    kernels = re.findall(r'==PROF== Profiling "([^"]+)"', report)
    if (not kernels or "==PROF== Disconnected" not in report or "==ERROR==" in report
            or report.startswith("ERROR:") or "[Output truncated:" in report
            or report.count("Kernel Name") < len(kernels)):
        raise ValueError("failed or incomplete NCU report")

    counts = Counter()
    matched_lines = []
    rows = 0
    for line in report.splitlines():
        fields = line.lstrip()
        if not fields.startswith("0x"):
            continue
        opcode, _, threads, normalized = source_row(fields)
        counts[opcode] += threads
        if MATCHED.fullmatch(opcode):
            matched_lines.append(normalized)
        rows += 1
    if not rows or not any(counts.values()):
        raise ValueError("missing executed NCU source counters")

    return dict(**qualify(counts, gpu), kernels=kernels, source_rows=rows, matched_lines=matched_lines,
                thread_inst_executed_true=dict(counts))


def qualify(counts, gpu):
    """Apply the paper rule to predicate-enabled thread counts from either profiler."""
    if gpu not in {"H100", "H200", "B200"}:
        raise ValueError(f"unsupported GPU: {gpu}")
    active = {op for op, n in counts.items() if n > 0}
    if gpu in {"H100", "H200"}:
        compute = bool(active & HOPPER_MMA)
    else:
        compute = bool(active & BLACKWELL_MMA and active & TMEM_READS)
    tensor = bool(active & TMA_TENSOR)
    bulk = bool(active & TMA_BULK)
    tma = tensor or bulk
    tmem = gpu == "B200" and bool(active & TMEM_WRITES)
    cluster = bool(active & CLUSTER)
    movement = tma or tmem or cluster
    return dict(C=compute, D=movement, Inst=compute or movement,
                D_tma=tma, D_tma_tensor=tensor, D_tma_bulk=bulk, D_tmem=tmem, D_cluster=cluster)
