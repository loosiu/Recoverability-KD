"""Physical-GPU identity and cooperative locks; no CUDA allocation here."""

import fcntl
import os
from pathlib import Path
import subprocess


def rows(query):
    output = subprocess.check_output(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"], text=True
    )
    return [
        [x.strip() for x in line.split(",")]
        for line in output.splitlines()
        if line.strip()
    ]


def lock_paths(gpu):
    return sorted(
        set(Path("/tmp").glob("*_gpu%d.lock" % gpu))
        | {Path("/tmp") / f"v2i_recoverability_gpu{gpu}.lock"}
    )


def acquire_locks(stack, gpu):
    paths = lock_paths(gpu)
    for path in paths:
        if path.is_symlink():
            raise RuntimeError("Refusing symlink lock: " + str(path))
        stream = stack.enter_context(path.open("a"))
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return [str(p) for p in paths]


def idle_uuid(gpu):
    matches = [
        r for r in rows("--query-gpu=index,uuid,memory.used") if int(r[0]) == gpu
    ]
    if len(matches) != 1:
        raise RuntimeError("Physical GPU unavailable")
    _, uuid, memory = matches[0]
    if int(memory) >= 1000 or any(
        r[1] == uuid for r in rows("--query-compute-apps=pid,gpu_uuid")
    ):
        raise RuntimeError("Physical GPU is occupied; preserving other jobs")
    return uuid


def cuda_ordinal(uuid):
    # PyTorch 1.13 parses CUDA_VISIBLE_DEVICES as integers, not UUIDs.
    # CUDA_DEVICE_ORDER=PCI_BUS_ID makes this rank the CUDA ordinal.
    ordered = sorted(rows("--query-gpu=uuid,pci.bus_id"), key=lambda row: row[1])
    return [row[0] for row in ordered].index(uuid)


def verify_allocated_pid(uuid):
    actual = [
        r[1]
        for r in rows("--query-compute-apps=pid,gpu_uuid")
        if int(r[0]) == os.getpid()
    ]
    if actual != [uuid]:
        raise RuntimeError(f"PID {os.getpid()} allocated on {actual}, expected {uuid}")
    return dict(pid=os.getpid(), uuid=uuid)
