"""
Scenario 1 - Classical baseline (AES-256-GCM + RSA-1024)
=========================================================

Purpose
-------
Reproduce the supplied ``Hybrid_Encryption_V2.py`` baseline as a clean,
benchmark-friendly module. This is the "Classical Hybrid" column of the
mapping table in Part D of the assignment. Two intentional weaknesses
of the original V2 script are *fixed* here so the baseline benchmarks
reflect a fair classical comparison (per-message GCM nonce, no key
printing). The protocol-level vulnerability (RSA-1024 falling to Shor)
is preserved because that is the whole point of the comparison.

What it benchmarks
------------------
1. RSA-1024 keypair generation (one-shot)
2. AES-256-GCM encryption / decryption of a sample payload
3. RSA-OAEP wrap / unwrap of the AES key
4. End-to-end handshake latency (RSA wrap + AES encrypt of 1 KiB)

Required dependencies
---------------------
- pycryptodome  (provides ``Cryptodome.Cipher.AES`` and ``Cryptodome.PublicKey.RSA``)
  Install with: ``pip install pycryptodome``

Notes on the original V2 script
-------------------------------
The supplied V2 script contained two issues that would be unsafe in
production. They are documented here so the reader can see what was
changed and why:

* The original loops AES-GCM encryption N times while reusing the
  *same* ``cipher`` object, so the CTR counter and authentication state
  carry over. With GCM, reusing a (key, nonce) pair across distinct
  messages is catastrophic for both confidentiality and authenticity.
  In this benchmark each message uses a fresh nonce and a fresh
  cipher instance.

* The original prints private keys to stdout. That is removed here.

Author: COMP70060 assignment
"""
from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass
from typing import Tuple

# pycryptodome - the modern fork of pycrypto that the original V2 script
# implicitly relied on. We use the ``Cryptodome`` (with `o`) namespace to
# avoid colliding with any legacy ``Crypto`` install.
from Cryptodome.Cipher import AES, PKCS1_OAEP
from Cryptodome.PublicKey import RSA


# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

AES_KEY_BYTES = 32          # AES-256
GCM_NONCE_BYTES = 12        # NIST SP 800-38D recommended nonce size for GCM
RSA_BITS = 1024             # Same modulus size as the supplied V2 script
SAMPLE_PAYLOAD = b"COMP70060 assignment - classical baseline test message" * 16  # ~ 1 KiB


# --------------------------------------------------------------------------- #
# Data classes                                                                #
# --------------------------------------------------------------------------- #

@dataclass
class HandshakeResult:
    """Container for one end-to-end encrypt + decrypt cycle."""

    plaintext_len: int
    ciphertext_len: int
    rsa_wrap_ms: float
    aes_encrypt_ms: float
    rsa_unwrap_ms: float
    aes_decrypt_ms: float
    total_handshake_ms: float
    throughput_mb_s: float


# --------------------------------------------------------------------------- #
# Cryptographic primitives                                                    #
# --------------------------------------------------------------------------- #

def generate_aes_key() -> bytes:
    """Return a fresh 256-bit AES key from a CSPRNG."""
    return secrets.token_bytes(AES_KEY_BYTES)


def generate_rsa_keypair(bits: int = RSA_BITS) -> Tuple[RSA.RsaKey, RSA.RsaKey]:
    """Generate an RSA keypair of the requested modulus size.

    Note: 1024-bit RSA is **deprecated** under NIST SP 800-131A and is broken
    in polynomial time by Shor's algorithm. It is used here only to match
    the supplied V2 baseline. Production code should use RSA-3072 or, better,
    migrate to ML-KEM (see scenario 4).
    """
    key = RSA.generate(bits)
    return key, key.publickey()


def aes_gcm_encrypt(key: bytes, plaintext: bytes) -> Tuple[bytes, bytes, bytes]:
    """Encrypt ``plaintext`` under AES-256-GCM with a fresh random nonce.

    Returns (nonce, ciphertext, tag).
    """
    nonce = secrets.token_bytes(GCM_NONCE_BYTES)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)
    return nonce, ciphertext, tag


def aes_gcm_decrypt(key: bytes, nonce: bytes, ciphertext: bytes, tag: bytes) -> bytes:
    """Decrypt and verify the GCM tag. Raises ValueError on tag mismatch."""
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    return cipher.decrypt_and_verify(ciphertext, tag)


def rsa_wrap_key(aes_key: bytes, rsa_pub: RSA.RsaKey) -> bytes:
    """Wrap a symmetric key under RSA-OAEP. OAEP is the modern padding for
    RSA encryption (NIST SP 800-56B), replacing the textbook RSA used in
    the V2 script.
    """
    return PKCS1_OAEP.new(rsa_pub).encrypt(aes_key)


def rsa_unwrap_key(wrapped: bytes, rsa_priv: RSA.RsaKey) -> bytes:
    """Inverse of :func:`rsa_wrap_key`."""
    return PKCS1_OAEP.new(rsa_priv).decrypt(wrapped)


# --------------------------------------------------------------------------- #
# Benchmark                                                                   #
# --------------------------------------------------------------------------- #

def run_handshake(payload: bytes = SAMPLE_PAYLOAD) -> HandshakeResult:
    """Execute one full classical hybrid handshake and return timings.

    Steps:
      1. Sender generates a fresh AES key.
      2. Sender wraps the AES key under the receiver's RSA public key.
      3. Sender encrypts the payload under AES-256-GCM.
      4. Receiver unwraps the AES key with the RSA private key.
      5. Receiver decrypts the payload and verifies the GCM tag.
    """
    rsa_priv, rsa_pub = generate_rsa_keypair(RSA_BITS)
    aes_key = generate_aes_key()

    # Sender side
    t0 = time.perf_counter()
    wrapped_key = rsa_wrap_key(aes_key, rsa_pub)
    t1 = time.perf_counter()
    nonce, ct, tag = aes_gcm_encrypt(aes_key, payload)
    t2 = time.perf_counter()

    # Receiver side
    recovered_key = rsa_unwrap_key(wrapped_key, rsa_priv)
    t3 = time.perf_counter()
    pt = aes_gcm_decrypt(recovered_key, nonce, ct, tag)
    t4 = time.perf_counter()

    assert pt == payload, "Decryption did not recover plaintext"
    assert recovered_key == aes_key, "Wrapped AES key did not round-trip"

    rsa_wrap_ms = (t1 - t0) * 1000.0
    aes_encrypt_ms = (t2 - t1) * 1000.0
    rsa_unwrap_ms = (t3 - t2) * 1000.0
    aes_decrypt_ms = (t4 - t3) * 1000.0
    total_ms = (t4 - t0) * 1000.0
    throughput_mb_s = (len(payload) / (1024 * 1024)) / max((t2 - t1) + (t4 - t3), 1e-9)

    return HandshakeResult(
        plaintext_len=len(payload),
        ciphertext_len=len(ct),
        rsa_wrap_ms=rsa_wrap_ms,
        aes_encrypt_ms=aes_encrypt_ms,
        rsa_unwrap_ms=rsa_unwrap_ms,
        aes_decrypt_ms=aes_decrypt_ms,
        total_handshake_ms=total_ms,
        throughput_mb_s=throughput_mb_s,
    )


def main() -> None:
    print("=" * 72)
    print("Scenario 1 - Classical baseline (AES-256-GCM + RSA-1024)")
    print("=" * 72)

    # Repeat a few times so the reader sees variance.
    runs = 5
    results = [run_handshake() for _ in range(runs)]

    avg_total = sum(r.total_handshake_ms for r in results) / runs
    avg_aes_enc = sum(r.aes_encrypt_ms for r in results) / runs
    avg_aes_dec = sum(r.aes_decrypt_ms for r in results) / runs
    avg_thr = sum(r.throughput_mb_s for r in results) / runs

    print(f"Payload size:                  {results[0].plaintext_len} bytes")
    print(f"Ciphertext size:               {results[0].ciphertext_len} bytes")
    print(f"Average AES encrypt latency:   {avg_aes_enc:.3f} ms")
    print(f"Average AES decrypt latency:   {avg_aes_dec:.3f} ms")
    print(f"Average bulk throughput:       {avg_thr:.2f} MB/s")
    print(f"Average end-to-end handshake:  {avg_total:.2f} ms (over {runs} runs)")
    print()
    print("Security assessment:")
    print("  - AES-256-GCM: post-quantum secure to ~128 bits (Grover halves)")
    print("  - RSA-1024 wrap: BROKEN in polynomial time by Shor's algorithm")
    print("  - Eavesdropping on the wire is undetectable (no QBER)")


if __name__ == "__main__":
    main()
