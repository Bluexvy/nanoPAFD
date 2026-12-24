#!/usr/bin/env bash
# Run from a source checkout. Requires the test extras in the active Python.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
unset NANOPAF_LOOPBACK NANOPAF_GPU_TEST NANOPAF_NVLINK_TEST NANOPAF_CHECKPOINT NANOPAF_OPTIMIZED TRITON_INTERPRET
case "${1:-4}" in
    cpu)
        export CUDA_VISIBLE_DEVICES=""
        python -m pytest -q -rs
        python examples/smoke.py
        exit 0
        ;;
    3) devices=(0 1 2) ;;
    4) devices=(0 1 2 3) ;;
    *) echo "Usage: bash scripts/validate.sh [cpu|3|4] [checkpoint-dir]" >&2; exit 2 ;;
esac

# Preserve the caller's CUDA_VISIBLE_DEVICES order. Device IDs are local ordinals.
if [[ "${CUDA_LAUNCH_BLOCKING:-0}" != 0 ]]; then
    echo "Unset CUDA_LAUNCH_BLOCKING before starting a persistent service." >&2
    exit 2
fi
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS:-90}"
cmake --build build -j "${BUILD_JOBS:-2}"
export NANOPAF_LIBRARY="$PWD/build/libnanopaf.so"
preflight=(--devices "${devices[@]}" --prefill-moe triton)
if [[ -n "${2:-}" ]]; then preflight+=(--model "$2"); fi
python -m nanopaf.preflight "${preflight[@]}"

# Require all selected tests to execute. Some pytest configurations return 0
# even when hardware tests are skipped because of missing dependencies.
report=$(mktemp)
trap 'rm -f -- "$report"' EXIT
check_stage() {
    echo "Running $1"
    shift
    python -m pytest -q -rs --junitxml="$report" "$@"
    python - "$report" <<'PY'
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

cases = list(ET.parse(Path(sys.argv[1])).iter("testcase"))
if not cases or any(test.find("skipped") is not None for test in cases):
    sys.exit("A required hardware test did not run")
PY
}
export NANOPAF_GPU_TEST=1
check_stage "single-GPU MoE and attention" tests/test_persistent.py \
    tests/test_grouped_moe.py::test_grouped_cuda_graph tests/test_attention.py \
    tests/test_batched_prefill.py::test_flash_packed_prefill \
    tests/test_decode_graph.py::test_decode_graph_with_persistent_service
export NANOPAF_NVLINK_TEST="${#devices[@]}"
check_stage "multi-GPU KV and F transport" tests/test_nvlink.py
if [[ -n "${2:-}" ]]; then
    export NANOPAF_CHECKPOINT="$2"
    check_stage "checkpoint, baseline" tests/test_checkpoint.py
    export NANOPAF_OPTIMIZED=1
    check_stage "checkpoint, optimized" tests/test_checkpoint.py
else
    echo "No checkpoint supplied. Full-model validation omitted."
fi
