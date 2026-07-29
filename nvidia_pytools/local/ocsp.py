# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# OCSP client for certificate revocation checking.

"""
OCSP client for GPU attestation certificate chains.

Performs checks against NVIDIA's OCSP responder
to verify certificate revocation status.
"""

from dataclasses import dataclass
from typing import List, Optional

import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.hashes import SHA1
from cryptography.x509 import load_pem_x509_certificate, ocsp

from .. import nvidia_logging
from .constants import OCSP_BASE_URL

logger = nvidia_logging.get_logger(__name__)

OCSP_TIMEOUT_SECONDS = 10


class OcspError(Exception):
    """Raised when OCSP verification fails."""

    pass


@dataclass
class OcspResult:
    """Result of an OCSP check for a single certificate."""

    status: str  # "good", "revoked", "unknown"
    nonce_matches: bool
    response_valid: bool
    revocation_reason: Optional[str] = None


@dataclass
class OcspChainResult:
    """Aggregated OCSP results for an entire certificate chain."""

    all_good: bool
    results: List[OcspResult]
    worst_status: str  # "good", "revoked", or "unknown"


def check_cert_chain_ocsp(
    certs: List[x509.Certificate],
    ocsp_url: str = OCSP_BASE_URL,
    skip_leaf: bool = True,
    timeout: int = OCSP_TIMEOUT_SECONDS,
) -> OcspChainResult:
    """
    Perform OCSP checks on each certificate in the chain.

    Checks each cert (except the root) against its issuer.

    Args:
        certs: List of parsed certificates (leaf first, root last or excluded)
        ocsp_url: OCSP responder URL
        skip_leaf: Whether to skip the leaf certificate
        timeout: HTTP request timeout

    Returns:
        OcspChainResult with per-cert results and overall status
    """
    results = []
    start_idx = 1 if skip_leaf else 0

    for i in range(start_idx, len(certs) - 1):
        subject = certs[i]
        issuer = certs[i + 1]

        try:
            result = check_single_cert_ocsp(subject, issuer, ocsp_url, timeout)
            results.append(result)
        except OcspError as e:
            logger.warning(f"OCSP check failed for cert {i}: {e}")
            results.append(
                OcspResult(
                    status="unknown",
                    nonce_matches=False,
                    response_valid=False,
                )
            )

    all_good = all(r.status == "good" for r in results)
    worst = "good"
    for r in results:
        if r.status == "revoked":
            worst = "revoked"
            break
        elif r.status == "unknown" and worst == "good":
            worst = "unknown"

    return OcspChainResult(all_good=all_good, results=results, worst_status=worst)


def check_single_cert_ocsp(
    subject: x509.Certificate,
    issuer: x509.Certificate,
    ocsp_url: str = OCSP_BASE_URL,
    timeout: int = OCSP_TIMEOUT_SECONDS,
) -> OcspResult:
    """
    Perform an OCSP check for a single certificate.

    Args:
        subject: The certificate to check
        issuer: The issuer certificate
        ocsp_url: OCSP responder URL
        timeout: HTTP request timeout

    Returns:
        OcspResult with status and validation info

    Raises:
        OcspError: If the OCSP request/response fails
    """
    # Build OCSP request
    try:
        builder = ocsp.OCSPRequestBuilder()
        builder = builder.add_certificate(subject, issuer, SHA1())
        # Add nonce extension
        import os

        nonce = os.urandom(16)
        builder = builder.add_extension(x509.OCSPNonce(nonce), critical=False)
        ocsp_request = builder.build()
    except Exception as e:
        raise OcspError(f"Failed to build OCSP request: {e}")

    # Serialize to DER
    request_der = ocsp_request.public_bytes(serialization.Encoding.DER)

    # Send HTTP POST
    try:
        response = requests.post(
            ocsp_url,
            data=request_der,
            headers={
                "Content-Type": "application/ocsp-request",
                "Accept": "application/ocsp-response",
            },
            timeout=timeout,
        )
    except requests.exceptions.RequestException as e:
        raise OcspError(f"OCSP HTTP request failed: {e}")

    if response.status_code != 200:
        raise OcspError(f"OCSP responder returned HTTP {response.status_code}")

    # Parse OCSP response
    try:
        ocsp_response = ocsp.load_der_ocsp_response(response.content)
    except Exception as e:
        raise OcspError(f"Failed to parse OCSP response: {e}")

    # Check response status
    if ocsp_response.response_status != ocsp.OCSPResponseStatus.SUCCESSFUL:
        raise OcspError(f"OCSP response status: {ocsp_response.response_status.name}")

    # Extract certificate status
    cert_status = ocsp_response.certificate_status
    if cert_status == ocsp.OCSPCertStatus.GOOD:
        status = "good"
    elif cert_status == ocsp.OCSPCertStatus.REVOKED:
        status = "revoked"
    else:
        status = "unknown"

    # Check nonce
    nonce_matches = False
    try:
        resp_nonce_ext = ocsp_response.extensions.get_extension_for_class(
            x509.OCSPNonce
        )
        nonce_matches = resp_nonce_ext.value.nonce == nonce
    except x509.ExtensionNotFound:
        # Some responders don't include nonce — not necessarily an error
        pass

    # Revocation reason
    revocation_reason = None
    if status == "revoked" and ocsp_response.revocation_reason is not None:
        revocation_reason = ocsp_response.revocation_reason.name

    result = OcspResult(
        status=status,
        nonce_matches=nonce_matches,
        response_valid=True,
        revocation_reason=revocation_reason,
    )

    logger.debug(f"OCSP check: status={status}, nonce_match={nonce_matches}")
    return result
