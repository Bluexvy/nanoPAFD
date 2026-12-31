"""Fail fast before spawning P/A/F if the selected GPUs lack full NVLink."""

from ctypes import create_string_buffer
from itertools import permutations
import re
import subprocess

import torch


def _smi(*args):
    cmd = ["nvidia-smi", *args]
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeError(f"Cannot verify NVLink with {' '.join(cmd)}: {detail}") from exc


def _pci_id(bus):
    # CUDA and nvidia-smi may use 4 and 8 hex digits for the same domain.
    fields = re.fullmatch(r"([\da-f]+):([\da-f]+):([\da-f]+)\.([\da-f]+)", bus.strip(), re.I)
    if not fields:
        raise RuntimeError(f"Unrecognized GPU PCI address {bus!r}")
    return tuple(int(part, 16) for part in fields.groups())


def _gpu_names(query):
    names = {}
    for line in query.splitlines():
        index, _, bus = line.partition(",")
        if index.strip().isdigit():
            pci = _pci_id(bus)
            if pci in names:
                raise RuntimeError(f"Ambiguous GPU PCI address {bus}")
            names[pci] = f"GPU{index.strip()}"
    return names


def _matrix(topo):
    # Keep the original column indices. NICs can precede the affinity fields.
    header = {}
    links = {}
    for line in topo.splitlines():
        fields = line.split()
        if not header:
            gpu_cols = {name: i for i, name in enumerate(fields, 1) if re.fullmatch(r"GPU\d+", name)}
            if len(gpu_cols) >= 3:
                header = gpu_cols
        elif fields and fields[0] in header:
            row = fields[0]
            if len(fields) <= max(header.values()) or fields[header[row]] != "X":
                raise RuntimeError(f"Invalid nvidia-smi topo -m row: {line}")
            for col, i in header.items():
                links[row, col] = fields[i]
    return links


def _check_pairs(devices, lib):
    names = _gpu_names(_smi("--query-gpu=index,pci.bus_id", "--format=csv,noheader"))
    links = _matrix(_smi("topo", "-m"))
    mapped = {}
    for device in devices:
        buf = create_string_buffer(32)
        lib.paf_pci(device, buf)
        bus = buf.value.decode("ascii")
        name = names.get(_pci_id(bus))
        if name is None:
            raise RuntimeError(f"cuda:{device} at PCI {bus} missing from nvidia-smi")
        mapped[device] = name

    prefill, ffn = devices[0], devices[-1]
    for src, dst in permutations(devices, 2):
        pair = f"cuda:{src} ({mapped[src]}) -> cuda:{dst} ({mapped[dst]})"
        link = links.get((mapped[src], mapped[dst]), "missing")
        if not re.fullmatch(r"NV[1-9]\d*", link):
            raise RuntimeError(f"{pair} requires NVLink, nvidia-smi topo -m reports {link}")
        # Only F and each A exchange ready/done signals. A-to-A needs no atomics.
        atomics = ffn in (src, dst) and prefill not in (src, dst)
        try:
            lib.paf_check_pair(src, dst, int(atomics))
        except RuntimeError as exc:
            requirement = "peer access and native atomics" if atomics else "peer access"
            raise RuntimeError(f"{pair} requires {requirement}: {exc}") from exc


def check_nvlink(devices: tuple[int, ...] = (0, 1, 2, 3)) -> str:
    """Validate P/A0/[A1]/F ordinals and return the F kernel name."""
    count = torch.cuda.device_count()
    if (len(devices) not in (3, 4) or len(set(devices)) != len(devices)
            or any(d < 0 or d >= count for d in devices)):
        raise RuntimeError(f"Need three or four distinct visible GPUs, got {devices} with {count} visible")
    for device in devices:
        major, minor = torch.cuda.get_device_capability(device)
        if major < 8:
            raise RuntimeError(f"cuda:{device} is SM{major}{minor}, nanoPAF requires SM80 or newer")

    from .native import f_kernel, library
    _check_pairs(devices, library())
    return f_kernel(torch.cuda.get_device_capability(devices[-1]))
