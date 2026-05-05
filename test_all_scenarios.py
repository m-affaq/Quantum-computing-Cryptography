"""
test_all_scenarios.py
=====================

Single runnable script that exercises all four scenarios required by the
COMP70060 assignment:

    1. Classical baseline (AES-256-GCM + RSA-1024)        -> scenario1_*
    2. Superdense coding on the ideal Aer simulator        -> scenario2_*
    3. Superdense coding under NISQ noise + Richardson ZNE -> scenario3_*
    4. Hybrid framework: ML-KEM-512 + ML-DSA-65 + AES-256-GCM
       + superdense-coded quantum key fragment             -> scenario4_*

Each scenario also exists as a standalone script (so the user can run
just one if they want). This file imports their entry points and runs
them in sequence, printing a final summary table.

Required dependencies
---------------------
- pycryptodome
- qiskit, qiskit-aer
- numpy
- one of: liboqs-python OR pqcrypto    (only needed for scenario 4)

Install the bare minimum with:

    pip install pycryptodome qiskit qiskit-aer numpy liboqs-python

If ``liboqs-python`` cannot be installed (it requires the liboqs C
library to be present), fall back to ``pip install pqcrypto``. If
neither is available scenario 4 will print a clear message and the
runner will continue with the other three scenarios.

Author: COMP70060 assignment
"""
from __future__ import annotations

import sys
import time
import traceback
from typing import Any, Dict, Optional

# Import each scenario module. If a module fails to import (because of a
# missing dependency) we record the error and keep going.
_imports: Dict[str, Optional[Any]] = {
    "scenario1": None,
    "scenario2": None,
    "scenario3": None,
    "scenario4": None,
}
_import_errors: Dict[str, str] = {}

for name, module_name in [
    ("scenario1", "scenario1_classical_baseline"),
    ("scenario2", "scenario2_superdense_ideal"),
    ("scenario3", "scenario3_noisy_zne"),
    ("scenario4", "scenario4_hybrid_pqc_quantum"),
]:
    try:
        _imports[name] = __import__(module_name)
    except Exception as exc:
        _import_errors[name] = f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _banner(text: str, char: str = "#") -> None:
    print()
    print(char * 72)
    print(f"{char}{text:^70}{char}")
    print(char * 72)


def _safe_run(name: str, fn) -> Optional[float]:
    """Run ``fn`` (a callable taking no arguments). Return its wall-clock
    runtime in seconds, or ``None`` if it raised.
    """
    if name in _import_errors:
        print(f"[skip] {name}: import failed ({_import_errors[name]})")
        return None
    t0 = time.perf_counter()
    try:
        fn()
        return time.perf_counter() - t0
    except SystemExit as e:
        # e.g. scenario4 may sys.exit if no PQC backend available
        print(f"[skip] {name}: exited with code {e.code}")
        return None
    except Exception:
        print(f"[fail] {name}: unhandled exception")
        traceback.print_exc()
        return None


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main() -> None:
    _banner("COMP70060 - Quantum & Cryptography assignment runner", char="#")
    print("Running all four scenarios. Each is also runnable on its own.")
    print()

    runtimes: Dict[str, Optional[float]] = {}

    # --- Scenario 1: classical baseline ------------------------------------
    _banner("Scenario 1 / 4 - Classical baseline (AES + RSA-1024)", char="-")
    if _imports["scenario1"] is not None:
        runtimes["1. Classical (AES + RSA-1024)"] = _safe_run(
            "scenario1", _imports["scenario1"].main
        )
    else:
        print(f"[skip] {_import_errors.get('scenario1', 'unknown error')}")
        runtimes["1. Classical (AES + RSA-1024)"] = None

    # --- Scenario 2: superdense coding (ideal) -----------------------------
    _banner("Scenario 2 / 4 - Superdense coding (ideal Aer simulator)", char="-")
    if _imports["scenario2"] is not None:
        runtimes["2. Superdense coding (ideal)"] = _safe_run(
            "scenario2", _imports["scenario2"].main
        )
    else:
        print(f"[skip] {_import_errors.get('scenario2', 'unknown error')}")
        runtimes["2. Superdense coding (ideal)"] = None

    # --- Scenario 3: noisy + ZNE ------------------------------------------
    _banner("Scenario 3 / 4 - Superdense coding under NISQ noise + ZNE", char="-")
    if _imports["scenario3"] is not None:
        runtimes["3. Superdense + ZNE (noisy)"] = _safe_run(
            "scenario3", _imports["scenario3"].main
        )
    else:
        print(f"[skip] {_import_errors.get('scenario3', 'unknown error')}")
        runtimes["3. Superdense + ZNE (noisy)"] = None

    # --- Scenario 4: hybrid PQC + quantum ---------------------------------
    _banner("Scenario 4 / 4 - Hybrid ML-KEM + ML-DSA + quantum fragment", char="-")
    if _imports["scenario4"] is not None:
        runtimes["4. Hybrid PQC + quantum"] = _safe_run(
            "scenario4", _imports["scenario4"].main
        )
    else:
        print(f"[skip] {_import_errors.get('scenario4', 'unknown error')}")
        print("       Install one of:")
        print("         pip install liboqs-python   (preferred)")
        print("         pip install pqcrypto")
        runtimes["4. Hybrid PQC + quantum"] = None

    # --- Summary ----------------------------------------------------------
    _banner("Summary", char="=")
    width = max(len(k) for k in runtimes)
    for name, runtime in runtimes.items():
        if runtime is None:
            status = "skipped / failed"
        else:
            status = f"{runtime:6.2f} s wall-clock"
        print(f"  {name:<{width}}   {status}")
    print()
    print("Done.")


if __name__ == "__main__":
    main()
