# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# ECDSA P-384 signature verification for GPU attestation reports.

"""
Signature verification for GPU attestation reports.

Verifies the outer ECDSA P-384 signature on the attestation report
using the leaf certificate's public key.
"""

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, utils
from cryptography.x509 import load_pem_x509_certificate

from .. import nvidia_logging

logger = nvidia_logging.get_logger(__name__)


class SignatureVerificationError(Exception):
    """Raised when signature verification fails."""

    pass


def verify_report_signature(
    data: bytes,
    signature_raw: bytes,
    leaf_cert_pem: str,
) -> None:
    """
    Verify the outer ECDSA P-384 signature on the attestation report.

    The signature is in raw R||S format (48 + 48 = 96 bytes for P-384).

    Args:
        data: The signed data (attestation report minus the signature)
        signature_raw: Raw R||S concatenated signature (96 bytes)
        leaf_cert_pem: PEM-encoded leaf certificate containing the public key

    Raises:
        SignatureVerificationError: If verification fails
    """
    # Parse the leaf certificate
    try:
        cert = load_pem_x509_certificate(leaf_cert_pem.encode("utf-8"))
    except Exception as e:
        raise SignatureVerificationError(f"Failed to parse leaf certificate: {e}")

    # Get the EC public key
    public_key = cert.public_key()
    if not isinstance(public_key, ec.EllipticCurvePublicKey):
        raise SignatureVerificationError(
            f"Leaf certificate does not contain an EC key "
            f"(got {type(public_key).__name__})"
        )

    # Verify curve is P-384
    if not isinstance(public_key.curve, ec.SECP384R1):
        raise SignatureVerificationError(
            f"Expected P-384 curve, got {public_key.curve.name}"
        )

    # Convert raw R||S to DER-encoded signature
    # P-384: R and S are each 48 bytes
    r_size = len(signature_raw) // 2
    r = int.from_bytes(signature_raw[:r_size], byteorder="big")
    s = int.from_bytes(signature_raw[r_size:], byteorder="big")
    der_signature = utils.encode_dss_signature(r, s)

    # Verify signature
    try:
        public_key.verify(der_signature, data, ec.ECDSA(hashes.SHA384()))
    except InvalidSignature:
        raise SignatureVerificationError(
            "Attestation report signature verification failed"
        )

    logger.debug("Outer signature verification: PASS")


def extract_leaf_cert_pem(cert_chain_pem: str) -> str:
    """
    Extract the leaf (first) certificate from a PEM cert chain.

    Args:
        cert_chain_pem: PEM string containing multiple certificates

    Returns:
        PEM string of the leaf certificate only

    Raises:
        SignatureVerificationError: If no certificate found
    """
    certs = split_pem_chain(cert_chain_pem)
    if not certs:
        raise SignatureVerificationError("No certificates found in chain")
    return certs[0]


def split_pem_chain(cert_chain_pem: str) -> list:
    """
    Split a PEM certificate chain into individual certificate PEM strings.

    Args:
        cert_chain_pem: PEM string containing one or more certificates

    Returns:
        List of individual PEM certificate strings
    """
    certs = []
    current = []
    in_cert = False

    for line in cert_chain_pem.splitlines():
        if "-----BEGIN CERTIFICATE-----" in line:
            in_cert = True
            current = [line]
        elif "-----END CERTIFICATE-----" in line:
            current.append(line)
            certs.append("\n".join(current))
            in_cert = False
            current = []
        elif in_cert:
            current.append(line)

    return certs
