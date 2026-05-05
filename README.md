# Code artefacts

This folder contains the four practical components required by the brief,
implemented as both individual scripts and a single combined runner.

## Files

| File                              | Purpose                                                       |
| --------------------------------- | ------------------------------------------------------------- |
| `Hybrid_Encryption_V2.py`         | Original lecturer-supplied baseline (unchanged).              |
| `scenario1_classical_baseline.py` | Cleaned-up AES-256-GCM + RSA-1024 baseline.                   |
| `scenario2_superdense_ideal.py`   | Bell pair + I/X/Z/XZ encoding + CNOT+H decoding on ideal Aer. |
| `scenario3_noisy_zne.py`          | Same circuit under depolarising noise + Richardson ZNE.       |
| `scenario4_hybrid_pqc_quantum.py` | Real ML-KEM-512 + ML-DSA-65 + superdense fragment + AES-GCM.  |
| `test_all_scenarios.py`           | Runs all four in sequence and prints a summary.               |

## Install

```bash
python -m venv .venv
source .venv/bin/activate            # (Windows: .venv\Scripts\activate)
pip install --upgrade pip
pip install pycryptodome qiskit qiskit-aer numpy

# For scenario 4 (real PQC), pick ONE of:
pip install liboqs-python            # preferred; needs liboqs C library
# OR
pip install pqcrypto                 # pure-python ML-KEM/ML-DSA wheels
```

Notes on `liboqs-python`:

- On Linux/macOS: install the C library first (`brew install liboqs` on
  macOS, or build from source per the [liboqs README][1]) and _then_
  `pip install liboqs-python`.
- On Windows: easiest path is WSL2 + the Linux instructions above.

If neither PQC backend can be installed, scenarios 1, 2 and 3 still run.
Scenario 4 will print a clear error explaining what to install.

[1]: https://github.com/open-quantum-safe/liboqs

## Run

Run them individually:

```bash
python scenario1_classical_baseline.py
python scenario2_superdense_ideal.py
python scenario3_noisy_zne.py
python scenario4_hybrid_pqc_quantum.py
```

Or all of them in one go:

```bash
python test_all_scenarios.py
```

## Mapping to the assignment

| Brief component                                                    | Implemented in                                               |
| ------------------------------------------------------------------ | ------------------------------------------------------------ |
| 1. Quantum communication protocol design                           | `scenario2_superdense_ideal.py`                              |
| 2. Cryptographic security analysis (mutual info, fidelity, Eve)    | `scenario2_*` (metrics) and `scenario4_*` (defence in depth) |
| 3. Hybrid cryptographic framework (PQC + quantum + classical auth) | `scenario4_hybrid_pqc_quantum.py`                            |
| 4. NISQ noise resilience (ideal vs noisy + mitigation)             | `scenario3_noisy_zne.py`                                     |

## Reproducing the report's numbers

The numbers quoted in `Assignment` (handshake latency, fidelity at each
noise scale, mutual information, ML-KEM key sizes) come from running
`test_all_scenarios.py` on a single workstation. Hardware-dependent timings
will vary, but the orders of magnitude and the _relative_ differences
between scenarios are stable.
