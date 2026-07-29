# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Remote GPU attestation via NVIDIA Remote Attestation Service (NRAS).

"""
Remote GPU attestation via NRAS.

This module handles the remote verification path: submitting evidence to NRAS,
verifying the returned JWT tokens, and extracting claims.
"""

from typing import Optional, Tuple

from . import nvidia_logging
from .claims import GpuClaims, extract_detached_claims
from .fetch import attest_gpu
from .token_verification import TokenVerificationError, verify_nras_response

logger = nvidia_logging.get_logger(__name__)


def remote_verify(
    nonce: str,
    arch: str,
    evidence: str,
    certificate: str,
    device_index: int = 0,
) -> Tuple[bool, Optional[GpuClaims], Optional[str]]:
    """
    Verify GPU evidence via NRAS remote attestation.

    Args:
        nonce: 64-char hex nonce from the evidence envelope
        arch: GPU architecture ("HOPPER" or "BLACKWELL")
        evidence: Base64-encoded inner evidence (raw attestation report)
        certificate: Base64-encoded certificate chain (PEM)
        device_index: GPU device index (0-based)

    Returns:
        Tuple of (is_verified, claims, error_message)
    """
    # Call NRAS
    logger.info(
        f"GPU {device_index}: calling NRAS for remote attestation (arch={arch})"
    )

    try:
        nras_response = attest_gpu(
            nonce=nonce,
            arch=arch,
            evidence_list=[{"evidence": evidence, "certificate": certificate}],
        )
    except ValueError as e:
        return False, None, f"GPU {device_index}: {e}"
    except Exception as e:
        return False, None, f"GPU {device_index}: NRAS error: {e}"

    # Verify NRAS token signatures, digests, and nonce
    try:
        verify_nras_response(nras_response, nonce)
    except TokenVerificationError as e:
        nvidia_logging.log_verification_step(
            "NRAS token verification", "FAIL", str(e), log=logger
        )
        return False, None, f"GPU {device_index}: token verification failed: {e}"

    # Parse claims
    try:
        claims = extract_detached_claims(nras_response, device_index)
    except ValueError as e:
        return (
            False,
            None,
            f"GPU {device_index}: failed to parse NRAS claims: {e}",
        )

    # Log claims
    logger.debug(f"=== GPU {device_index} NRAS Overall Claims ===")
    for k, v in claims.raw_overall_claims.items():
        logger.debug(f"  GPU {device_index} | {k}: {v}")
    logger.debug(f"=== GPU {device_index} NRAS Detached Claims ===")
    for k, v in claims.raw_claims.items():
        logger.debug(f"  GPU {device_index} | {k}: {v}")
    logger.debug(f"=== End GPU {device_index} NRAS Claims ===")

    # Check overall result
    if claims.overall_att_result is not True:
        nvidia_logging.log_verification_step("Overall attestation", "FAIL", log=logger)
        return (
            False,
            claims,
            f"GPU {device_index}: NRAS attestation result is false",
        )

    nvidia_logging.log_verification_step("NRAS remote attestation", "PASS", log=logger)
    return True, claims, None
