"""Synthetic nvidia-smi snapshots. No GPU or native library required."""

import pytest

from nanopaf.communication import native, topology as topo


GPU_LIST = """0, 00000000:0A:00.0
1, 00000000:1A:00.0
2, 00000000:4D:00.0
3, 00000001:0A:00.0
"""
MATRIX = """
        GPU0   GPU1   GPU2   GPU3   NIC0   CPU Affinity   NUMA Affinity  GPU NUMA ID
GPU0     X     SYS    NV18   NV18   PHB    0-15,32-47     0              N/A
GPU1    SYS     X     PIX    SYS    PXB    0-15,32-47     0              N/A
GPU2    NV18   PIX     X     NV18   SYS    16-31,48-63    1              N/A
GPU3    NV18   SYS    NV18    X     SYS    16-31,48-63    1              N/A
NIC0    PHB    PXB    SYS    SYS     X

Legend:
  X = Self
  NV# = Connection traversing a bonded set of # NVLinks
"""


class FakeCUDA:
    # CUDA_VISIBLE_DEVICES reordered the GPUs and excluded the PCIe-only GPU1.
    buses = ("0000:4d:00.0", "0001:0a:00.0", "0000:0a:00.0")

    def __init__(self):
        self.calls = set()

    def paf_pci(self, device, buf):
        buf.value = self.buses[device].encode()

    def paf_check_pair(self, src, dst, require_atomics):
        self.calls.add((src, dst, require_atomics))


@pytest.fixture
def snapshot(monkeypatch):
    results = {("--query-gpu=index,pci.bus_id", "--format=csv,noheader"): GPU_LIST,
               ("topo", "-m"): MATRIX}
    monkeypatch.setattr(topo, "_smi", lambda *args: results[args])
    return results


def test_permuted_visible_devices(snapshot, monkeypatch):
    lib = FakeCUDA()
    monkeypatch.setattr(topo.torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(topo.torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(native, "library", lambda: lib)
    topo.check_nvlink((1, 2, 0))
    assert lib.calls == {(1, 0, 0), (0, 1, 0), (1, 2, 0), (2, 1, 0), (0, 2, 1), (2, 0, 1)}


@pytest.mark.parametrize("devices", [None, (3, 0, 2, 1)])
def test_two_attention_gpus(snapshot, monkeypatch, devices):
    lib = FakeCUDA()
    lib.buses += ("0000:1a:00.0",)
    snapshot["topo", "-m"] = MATRIX.replace("PIX", "NV18").replace("SYS", "NV18")
    monkeypatch.setattr(topo.torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(topo.torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(native, "library", lambda: lib)
    if devices is None:
        topo.check_nvlink()
        devices = (0, 1, 2, 3)
    else:
        topo.check_nvlink(devices)

    p, a0, a1, f = devices
    assert lib.calls == {
        (p, a0, 0), (a0, p, 0), (p, a1, 0), (a1, p, 0), (p, f, 0), (f, p, 0),
        (a0, a1, 0), (a1, a0, 0),
        (a0, f, 1), (f, a0, 1), (a1, f, 1), (f, a1, 1),
    }


@pytest.mark.parametrize("devices", [(0, 1), (0, 1, 2, 3, 4), (0, 1, 1, 3), (0, 1, 2, 4)])
def test_invalid_device_selection(monkeypatch, devices):
    monkeypatch.setattr(topo.torch.cuda, "device_count", lambda: 4)
    with pytest.raises(RuntimeError, match="distinct visible GPUs"):
        topo.check_nvlink(devices)


def test_one_bad_direction(snapshot):
    snapshot["topo", "-m"] = MATRIX.replace("GPU2    NV18", "GPU2    PHB")
    with pytest.raises(RuntimeError, match=r"GPU2.*GPU0.*PHB"):
        topo._check_pairs((0, 1, 2), FakeCUDA())


def test_missing_pci(snapshot):
    lib = FakeCUDA()
    lib.buses = ("0000:fe:00.0", *lib.buses[1:])
    with pytest.raises(RuntimeError, match="missing from nvidia-smi"):
        topo._check_pairs((0, 1, 2), lib)


def test_missing_matrix_row(snapshot):
    snapshot["topo", "-m"] = MATRIX.replace("GPU3    NV18", "NIC2    NV18")
    with pytest.raises(RuntimeError, match="GPU3.*missing"):
        topo._check_pairs((0, 1, 2), FakeCUDA())


def test_missing_atomics(snapshot):
    class NoAtomics(FakeCUDA):
        def paf_check_pair(self, src, dst, require_atomics):
            if require_atomics:
                raise RuntimeError("unsupported")

    with pytest.raises(RuntimeError, match=r"cuda:1.*cuda:2.*native atomics"):
        topo._check_pairs((0, 1, 2), NoAtomics())


def test_requires_sm80(monkeypatch):
    monkeypatch.setattr(topo.torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(topo.torch.cuda, "get_device_capability", lambda _: (7, 5))
    with pytest.raises(RuntimeError, match="SM75"):
        topo.check_nvlink((0, 1, 2))
