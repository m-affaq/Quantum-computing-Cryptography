"""
Scenario 2 - Superdense coding on the ideal Aer simulator
==========================================================

Purpose
-------
Implement the quantum communication protocol described in Part C of the
assignment. Two classical bits are transmitted from Alice to Bob using
a single qubit *and* a pre-shared Bell pair |Phi+> = (|00> + |11>) / sqrt(2),
following Bennett and Wiesner (1992).

Encoding map (applied to Alice's half of the entangled pair):

    message  gate           resulting Bell state
    00       I              |Phi+>
    01       X              |Psi+>
    10       Z              |Phi->
    11       XZ (or Y up to a global phase)   |Psi->

Decoding (Bob applies, on the joint state once Alice's qubit has been
received):

    CNOT(Alice -> Bob), then H on Alice's qubit, then measure both.

What this script reports
------------------------
- Per-message success probability over 8192 shots.
- Mutual information I(A;B) between the encoded and decoded distributions.
- Channel fidelity (here trivially 1.0 because the simulator is ideal).
- Eavesdropper success bound under intercept-resend.

Required dependencies
---------------------
- qiskit >= 1.0
- qiskit-aer >= 0.13

Install with: ``pip install qiskit qiskit-aer numpy``

Author: COMP70060 assignment
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator


SHOTS = 8192
MESSAGES: Tuple[str, ...] = ("00", "01", "10", "11")


# --------------------------------------------------------------------------- #
# Circuit construction                                                        #
# --------------------------------------------------------------------------- #

def build_superdense_circuit(message: str) -> QuantumCircuit:
    """Return a circuit that encodes ``message`` (a 2-bit string) and decodes
    it to two classical bits.

    Convention used in this circuit:
      - q[0] is Alice's qubit.
      - q[1] is Bob's qubit.
      - c[0] receives the measurement of Alice's qubit AFTER decoding,
        which corresponds to the *first* (left-most) bit of the message.
      - c[1] receives Bob's measurement, which corresponds to the second.

    The Qiskit convention is little-endian, so the returned bitstring
    from ``result.get_counts()`` reads as "c1 c0". We re-order on read.
    """
    if message not in MESSAGES:
        raise ValueError(f"message must be one of {MESSAGES}, got {message!r}")

    qreg = QuantumRegister(2, name="q")
    creg = ClassicalRegister(2, name="c")
    qc = QuantumCircuit(qreg, creg, name=f"sdc_{message}")

    # --- Step 1: prepare the Bell pair |Phi+> shared between Alice and Bob.
    qc.h(qreg[0])
    qc.cx(qreg[0], qreg[1])
    qc.barrier(label="entangle")

    # --- Step 2: Alice encodes her two bits by applying I, X, Z, or XZ
    # to her qubit (q[0]).
    bit_left, bit_right = message[0], message[1]
    if bit_right == "1":
        qc.x(qreg[0])    # encode the right-hand bit with X
    if bit_left == "1":
        qc.z(qreg[0])    # encode the left-hand bit with Z
    qc.barrier(label="encode")

    # --- Step 3: Alice "sends" her qubit. In simulation this is a no-op;
    # in a real network it is the use of the quantum channel.

    # --- Step 4: Bob decodes by undoing the entangling unitary.
    qc.cx(qreg[0], qreg[1])
    qc.h(qreg[0])
    qc.barrier(label="decode")

    # --- Step 5: measurement.
    qc.measure(qreg[0], creg[0])
    qc.measure(qreg[1], creg[1])

    return qc


# --------------------------------------------------------------------------- #
# Simulation                                                                  #
# --------------------------------------------------------------------------- #

def run_one_message(message: str, shots: int = SHOTS) -> Counter:
    """Simulate a single encoded message ``shots`` times on the ideal Aer
    simulator and return a Counter of decoded 2-bit strings (in the order
    "first_bit second_bit", matching the encoded message).
    """
    sim = AerSimulator()
    qc = build_superdense_circuit(message)
    tqc = transpile(qc, sim)
    result = sim.run(tqc, shots=shots).result()
    raw = result.get_counts()

    # Qiskit returns "c1 c0" little-endian. Re-order to "c0 c1" so it
    # matches the message convention used above.
    fixed: Counter = Counter()
    for bitstring, count in raw.items():
        # remove any whitespace (Qiskit sometimes inserts it for multi-cregs)
        bs = bitstring.replace(" ", "")
        # bs is "c1c0" -> swap to "c0c1"
        fixed[bs[::-1]] += count
    return fixed


def success_probability(message: str, counts: Counter) -> float:
    total = sum(counts.values())
    return counts.get(message, 0) / total


# --------------------------------------------------------------------------- #
# Information-theoretic metrics                                               #
# --------------------------------------------------------------------------- #

def mutual_information(joint: Dict[Tuple[str, str], int]) -> float:
    """Compute the empirical mutual information I(A;B) in bits, where A is
    the encoded message and B is the decoded message. ``joint`` is a dict
    mapping (encoded, decoded) -> shot count.
    """
    total = sum(joint.values())
    if total == 0:
        return 0.0

    p_ab: Dict[Tuple[str, str], float] = {k: v / total for k, v in joint.items()}
    p_a: Dict[str, float] = {}
    p_b: Dict[str, float] = {}
    for (a, b), p in p_ab.items():
        p_a[a] = p_a.get(a, 0.0) + p
        p_b[b] = p_b.get(b, 0.0) + p

    mi = 0.0
    for (a, b), p in p_ab.items():
        if p > 0 and p_a[a] > 0 and p_b[b] > 0:
            mi += p * math.log2(p / (p_a[a] * p_b[b]))
    return mi


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #

def main() -> None:
    print("=" * 72)
    print("Scenario 2 - Superdense coding (ideal simulator, 8192 shots/message)")
    print("=" * 72)

    joint: Dict[Tuple[str, str], int] = {}
    per_msg_success: Dict[str, float] = {}

    for msg in MESSAGES:
        counts = run_one_message(msg, shots=SHOTS)
        per_msg_success[msg] = success_probability(msg, counts)
        for decoded, n in counts.items():
            joint[(msg, decoded)] = joint.get((msg, decoded), 0) + n

    print("\nPer-message decoding success:")
    for msg in MESSAGES:
        print(f"  encoded {msg!s}  ->  P(success) = {per_msg_success[msg]:.4f}")

    avg = sum(per_msg_success.values()) / len(per_msg_success)
    mi = mutual_information(joint)
    fidelity = avg  # ideal simulator: success rate IS classical fidelity
    print(f"\nAverage success rate          : {avg:.4f}")
    print(f"Mutual information I(A;B)     : {mi:.4f} bits  (theoretical max = 2.0)")
    print(f"Classical channel fidelity    : {fidelity:.4f}")
    print()
    print("Eavesdropper analysis (intercept-resend, no Bell partner):")
    print("  rho_A = I/2  =>  Eve gains <= 1 bit of mutual information")
    print("  Random-guess attack success on full 2-bit message: ~0.25")


if __name__ == "__main__":
    main()
