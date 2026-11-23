#!/usr/bin/env python3
"""
Cryptographic benchmarking project.

Usage:
    python my_project.py results/run-1

Requires:
    Python 3.10+
    cryptography >= 50

Writes:
    <output-directory>/raw.csv
    <output-directory>/summary.csv

The raw CSV contains every timed run, including run 0 (warm-up).
Statistics exclude run 0, as required by the project brief.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Any

import cryptography
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import (
    ec,
    ed25519,
    padding,
    rsa,
    x25519,
)
from cryptography.hazmat.primitives.ciphers.aead import (
    AESGCM,
    ChaCha20Poly1305,
    AESGCMSIV,
)
from cryptography.hazmat.primitives.asymmetric import mlkem, mldsa


RAW_FIELDS = [
    "part", "algorithm", "operation", "message_bytes", "run", "nanoseconds"
]
SUMMARY_FIELDS = [
    "part", "algorithm", "operation", "message_bytes",
    "samples_excluding_warmup", "median_ns", "iqr_ns",
    "median_ms", "iqr_ms"
]
NORMAL_REPETITIONS = 101
RSA_KEYGEN_REPETITIONS = 21
MESSAGE_SIZES = [64, 1024, 16384, 1048576]


def require_supported_version() -> None:
    """Fail early if the installed package is older than the assignment requires."""
    try:
        major = int(cryptography.__version__.split(".", 1)[0])
    except (ValueError, AttributeError):
        raise RuntimeError(
            f"Could not determine cryptography version: {cryptography.__version__}"
        )
    if major < 50:
        raise RuntimeError(
            "This project requires pyca/cryptography version 50 or later. "
            f"Installed version: {cryptography.__version__}. "
            'Upgrade with: python -m pip install --upgrade "cryptography>=50"'
        )


def time_operation(
    *,
    part: str,
    algorithm: str,
    operation: str,
    message_bytes: int,
    call: Callable[[Any], Any],
    setup: Callable[[], Any] | None,
    repetitions: int,
    raw_writer: csv.DictWriter,
    summary_writer: csv.DictWriter,
) -> None:
    """
    Time one operation repeatedly.

    setup() runs before the clock starts. This is used for AEAD nonces, which
    the project brief requires to be generated outside the timed interval.
    """
    samples: list[int] = []

    for run_number in range(repetitions):
        setup_value = setup() if setup is not None else None

        start = time.perf_counter_ns()
        call(setup_value)
        elapsed = time.perf_counter_ns() - start

        samples.append(elapsed)
        raw_writer.writerow({
            "part": part,
            "algorithm": algorithm,
            "operation": operation,
            "message_bytes": message_bytes,
            "run": run_number,
            "nanoseconds": elapsed,
        })

    # Exclude run 0 (warm-up) from all reported statistics.
    measured = samples[1:]
    median_ns = statistics.median(measured)
    quartiles = statistics.quantiles(measured, n=4)
    iqr_ns = quartiles[2] - quartiles[0]

    summary_writer.writerow({
        "part": part,
        "algorithm": algorithm,
        "operation": operation,
        "message_bytes": message_bytes,
        "samples_excluding_warmup": len(measured),
        "median_ns": f"{median_ns:.2f}",
        "iqr_ns": f"{iqr_ns:.2f}",
        "median_ms": f"{median_ns / 1_000_000:.6g}",
        "iqr_ms": f"{iqr_ns / 1_000_000:.6g}",
    })

    print(
        f"{part:9s} | {algorithm:18s} | {operation:12s} | "
        f"{message_bytes:7d} B | median {median_ns / 1_000_000:.6g} ms"
    )


def rsa_private_key(bits: int):
    return rsa.generate_private_key(public_exponent=65537, key_size=bits)


def make_oaep_padding():
    return padding.OAEP(
        mgf=padding.MGF1(algorithm=hashes.SHA256()),
        algorithm=hashes.SHA256(),
        label=None,
    )


def run_kem(raw_writer, summary_writer) -> None:
    print("\n=== KEY ESTABLISHMENT ===")

    # RSA-OAEP: key generation is measured 21 times; other operations 101 times.
    for bits, name in [(3072, "RSA-OAEP-3072"), (7680, "RSA-OAEP-7680")]:
        time_operation(
            part="kem", algorithm=name, operation="keygen", message_bytes=0,
            call=lambda _unused, b=bits: rsa_private_key(b),
            setup=None, repetitions=RSA_KEYGEN_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )

        receiver_private = rsa_private_key(bits)
        receiver_public = receiver_private.public_key()
        oaep = make_oaep_padding()
        fixed_ciphertext = receiver_public.encrypt(os.urandom(32), oaep)

        def rsa_encapsulate(_unused, pub=receiver_public, pad=oaep):
            fresh_secret = os.urandom(32)
            pub.encrypt(fresh_secret, pad)

        def rsa_decapsulate(_unused, priv=receiver_private, ct=fixed_ciphertext, pad=oaep):
            priv.decrypt(ct, pad)

        for op, fn in [("encapsulate", rsa_encapsulate), ("decapsulate", rsa_decapsulate)]:
            time_operation(
                part="kem", algorithm=name, operation=op, message_bytes=0,
                call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )

    # ECDH curves.
    curves = [
        ("ECDH-P-256", ec.SECP256R1()),
        ("ECDH-P-384", ec.SECP384R1()),
        ("ECDH-P-521", ec.SECP521R1()),
    ]
    for name, curve in curves:
        time_operation(
            part="kem", algorithm=name, operation="keygen", message_bytes=0,
            call=lambda _unused, c=curve: ec.generate_private_key(c),
            setup=None, repetitions=NORMAL_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )

        receiver_private = ec.generate_private_key(curve)
        receiver_public = receiver_private.public_key()
        ephemeral_private = ec.generate_private_key(curve)
        fixed_ephemeral_bytes = ephemeral_private.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )

        def ecdh_encapsulate(_unused, c=curve, pub=receiver_public):
            ephemeral = ec.generate_private_key(c)
            ephemeral.exchange(ec.ECDH(), pub)
            ephemeral.public_key().public_bytes(
                serialization.Encoding.X962,
                serialization.PublicFormat.UncompressedPoint,
            )

        def ecdh_decapsulate(_unused, c=curve, priv=receiver_private, eph=fixed_ephemeral_bytes):
            ephemeral_public = ec.EllipticCurvePublicKey.from_encoded_point(c, eph)
            priv.exchange(ec.ECDH(), ephemeral_public)

        for op, fn in [("encapsulate", ecdh_encapsulate), ("decapsulate", ecdh_decapsulate)]:
            time_operation(
                part="kem", algorithm=name, operation=op, message_bytes=0,
                call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )

    # X25519.
    name = "X25519"
    time_operation(
        part="kem", algorithm=name, operation="keygen", message_bytes=0,
        call=lambda _unused: x25519.X25519PrivateKey.generate(),
        setup=None, repetitions=NORMAL_REPETITIONS,
        raw_writer=raw_writer, summary_writer=summary_writer,
    )
    x_receiver_private = x25519.X25519PrivateKey.generate()
    x_receiver_public = x_receiver_private.public_key()
    x_ephemeral = x25519.X25519PrivateKey.generate()
    x_ephemeral_bytes = x_ephemeral.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )

    def x25519_encapsulate(_unused):
        ephemeral = x25519.X25519PrivateKey.generate()
        ephemeral.exchange(x_receiver_public)
        ephemeral.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )

    def x25519_decapsulate(_unused):
        ephemeral_public = x25519.X25519PublicKey.from_public_bytes(x_ephemeral_bytes)
        x_receiver_private.exchange(ephemeral_public)

    for op, fn in [("encapsulate", x25519_encapsulate), ("decapsulate", x25519_decapsulate)]:
        time_operation(
            part="kem", algorithm=name, operation=op, message_bytes=0,
            call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )

    # ML-KEM. The encapsulate method is called on the public key.
    for name, kem_class in [
        ("ML-KEM-768", mlkem.MLKEM768PrivateKey),
        ("ML-KEM-1024", mlkem.MLKEM1024PrivateKey),
    ]:
        time_operation(
            part="kem", algorithm=name, operation="keygen", message_bytes=0,
            call=lambda _unused, cls=kem_class: cls.generate(),
            setup=None, repetitions=NORMAL_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )

        receiver_private = kem_class.generate()
        receiver_public = receiver_private.public_key()
        
        _fixed_shared_secret, fixed_ciphertext = receiver_public.encapsulate()

        def mlkem_encapsulate(_unused, pub=receiver_public):
            pub.encapsulate()

        def mlkem_decapsulate(_unused, priv=receiver_private, ct=fixed_ciphertext):
            priv.decapsulate(ct)

        for op, fn in [("encapsulate", mlkem_encapsulate), ("decapsulate", mlkem_decapsulate)]:
            time_operation(
                part="kem", algorithm=name, operation=op, message_bytes=0,
                call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )


def run_signatures(raw_writer, summary_writer) -> None:
    print("\n=== DIGITAL SIGNATURES ===")
    message = os.urandom(1024)

    # RSA-PSS.
    for bits, name in [(3072, "RSA-PSS-3072"), (7680, "RSA-PSS-7680")]:
        time_operation(
            part="signature", algorithm=name, operation="keygen", message_bytes=0,
            call=lambda _unused, b=bits: rsa_private_key(b),
            setup=None, repetitions=RSA_KEYGEN_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )
        private_key = rsa_private_key(bits)
        public_key = private_key.public_key()
        chosen_hash = hashes.SHA256()
        pss = padding.PSS(
            mgf=padding.MGF1(chosen_hash),
            salt_length=chosen_hash.digest_size,
        )
        signature = private_key.sign(message, pss, chosen_hash)

        def rsa_sign(_unused, priv=private_key, pad=pss, alg=chosen_hash):
            priv.sign(message, pad, alg)

        def rsa_verify(_unused, pub=public_key, sig=signature, pad=pss, alg=chosen_hash):
            pub.verify(sig, message, pad, alg)

        for op, fn in [("sign", rsa_sign), ("verify", rsa_verify)]:
            time_operation(
                part="signature", algorithm=name, operation=op, message_bytes=0,
                call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )

    # ECDSA with the digest specified in the assignment.
    ecdsa_specs = [
        ("ECDSA-P-256", ec.SECP256R1(), hashes.SHA256()),
        ("ECDSA-P-384", ec.SECP384R1(), hashes.SHA384()),
        ("ECDSA-P-521", ec.SECP521R1(), hashes.SHA512()),
    ]
    for name, curve, digest in ecdsa_specs:
        time_operation(
            part="signature", algorithm=name, operation="keygen", message_bytes=0,
            call=lambda _unused, c=curve: ec.generate_private_key(c),
            setup=None, repetitions=NORMAL_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )
        private_key = ec.generate_private_key(curve)
        public_key = private_key.public_key()
        signature = private_key.sign(message, ec.ECDSA(digest))

        def ecdsa_sign(_unused, priv=private_key, alg=digest):
            priv.sign(message, ec.ECDSA(alg))

        def ecdsa_verify(_unused, pub=public_key, sig=signature, alg=digest):
            pub.verify(sig, message, ec.ECDSA(alg))

        for op, fn in [("sign", ecdsa_sign), ("verify", ecdsa_verify)]:
            time_operation(
                part="signature", algorithm=name, operation=op, message_bytes=0,
                call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )

    # Ed25519.
    name = "Ed25519"
    time_operation(
        part="signature", algorithm=name, operation="keygen", message_bytes=0,
        call=lambda _unused: ed25519.Ed25519PrivateKey.generate(),
        setup=None, repetitions=NORMAL_REPETITIONS,
        raw_writer=raw_writer, summary_writer=summary_writer,
    )
    ed_private = ed25519.Ed25519PrivateKey.generate()
    ed_public = ed_private.public_key()
    ed_signature = ed_private.sign(message)

    def ed_sign(_unused):
        ed_private.sign(message)

    def ed_verify(_unused):
        ed_public.verify(ed_signature, message)

    for op, fn in [("sign", ed_sign), ("verify", ed_verify)]:
        time_operation(
            part="signature", algorithm=name, operation=op, message_bytes=0,
            call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )

    # ML-DSA. As required, pass the message directly to the key.
    for name, dsa_class in [
        ("ML-DSA-44", mldsa.MLDSA44PrivateKey),
        ("ML-DSA-65", mldsa.MLDSA65PrivateKey),
        ("ML-DSA-87", mldsa.MLDSA87PrivateKey),
    ]:
        time_operation(
            part="signature", algorithm=name, operation="keygen", message_bytes=0,
            call=lambda _unused, cls=dsa_class: cls.generate(),
            setup=None, repetitions=NORMAL_REPETITIONS,
            raw_writer=raw_writer, summary_writer=summary_writer,
        )
        private_key = dsa_class.generate()
        public_key = private_key.public_key()
        signature = private_key.sign(message)

        def mldsa_sign(_unused, priv=private_key):
            priv.sign(message)

        def mldsa_verify(_unused, pub=public_key, sig=signature):
            pub.verify(sig, message)

        for op, fn in [("sign", mldsa_sign), ("verify", mldsa_verify)]:
            time_operation(
                part="signature", algorithm=name, operation=op, message_bytes=0,
                call=fn, setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )


def run_aead(raw_writer, summary_writer) -> None:
    print("\n=== AUTHENTICATED ENCRYPTION ===")

    algorithms = [
        ("AES-128-GCM", lambda key: AESGCM(key), 16),
        ("AES-256-GCM", lambda key: AESGCM(key), 32),
        ("ChaCha20-Poly1305", lambda key: ChaCha20Poly1305(key), 32),
        ("AES-256-GCM-SIV", lambda key: AESGCMSIV(key), 32),
    ]

    for name, constructor, key_length in algorithms:
        for message_size in MESSAGE_SIZES:
            key = os.urandom(key_length)
            message = os.urandom(message_size)
            cipher = constructor(key)

            # Produce one ciphertext before timing; every decrypt run uses it.
            fixed_nonce = os.urandom(12)
            fixed_ciphertext = cipher.encrypt(fixed_nonce, message, None)

            # Each encryption run gets a fresh nonce prepared before the clock starts.
            def encrypt(_nonce, aead=cipher, plaintext=message):
                aead.encrypt(_nonce, plaintext, None)

            def decrypt(_unused, aead=cipher, nonce=fixed_nonce, ciphertext=fixed_ciphertext):
                aead.decrypt(nonce, ciphertext, None)

            time_operation(
                part="aead", algorithm=name, operation="encrypt",
                message_bytes=message_size, call=encrypt,
                setup=lambda: os.urandom(12), repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )
            time_operation(
                part="aead", algorithm=name, operation="decrypt",
                message_bytes=message_size, call=decrypt,
                setup=None, repetitions=NORMAL_REPETITIONS,
                raw_writer=raw_writer, summary_writer=summary_writer,
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark all algorithms in the cryptography project."
    )
    parser.add_argument(
        "output_directory",
        help="Directory where raw.csv and summary.csv will be written "
             "(for example results/run-1).",
    )
    args = parser.parse_args()

    require_supported_version()
    output_dir = Path(args.output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_path = output_dir / "raw.csv"
    summary_path = output_dir / "summary.csv"

    print("Cryptography benchmark")
    print(f"Python: {sys.version.split()[0]}")
    print(f"cryptography: {cryptography.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Processor: {platform.processor() or 'Not reported by OS'}")
    print(f"Output: {output_dir.resolve()}")
    print("\nThis may take several minutes, especially RSA-7680 key generation.")
    print("Do not run other heavy programs during the benchmark.")

    with raw_path.open("w", newline="", encoding="utf-8") as raw_file, \
         summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        raw_writer = csv.DictWriter(raw_file, fieldnames=RAW_FIELDS)
        summary_writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS)
        raw_writer.writeheader()
        summary_writer.writeheader()

        run_kem(raw_writer, summary_writer)
        raw_file.flush()
        summary_file.flush()

        run_signatures(raw_writer, summary_writer)
        raw_file.flush()
        summary_file.flush()

        run_aead(raw_writer, summary_writer)
        raw_file.flush()
        summary_file.flush()

    print("\nBenchmark complete.")
    print(f"Raw measurements: {raw_path.resolve()}")
    print(f"Summary statistics: {summary_path.resolve()}")
    print("Check that both files exist and retain the original raw.csv unchanged.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "The benchmark stopped. Check that Python and cryptography>=50 "
            "are installed and that all required algorithms are supported.",
            file=sys.stderr,
        )
        raise
