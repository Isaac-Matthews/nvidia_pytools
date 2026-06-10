# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# GPU attestation verification - High-level verification for NVIDIA GPU evidence.

"""
High-level GPU attestation verification.

This module provides the primary entry points for verifying NVIDIA GPU
attestation evidence, either via NRAS remote attestation or (future)
local verification.
"""

import argparse
import base64
import json
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import nvidia_logging
from .claims import (
    GpuClaims,
    extract_detached_claims,
    extract_overall_claims,
    parse_nras_response,
)
from .fetch import attest_gpu
from .policy import AttestationPolicy, PolicyValidationError, validate_gpu_with_policy
from .token_verification import TokenVerificationError, verify_nras_response

logger = nvidia_logging.get_logger(__name__)

# Supported GPU architectures
SUPPORTED_GPU_ARCHITECTURES = ["HOPPER", "BLACKWELL"]


def verify_gpu_evidence(
    gpu_evidence_b64: str,
    device_index: int = 0,
    policy: Optional[AttestationPolicy] = None,
    expected_nonce: Optional[str] = None,
) -> Tuple[bool, Optional[GpuClaims], Optional[str]]:
    """
    Verify a single GPU's attestation evidence via NRAS and optionally validate
    against a policy.

    This is the primary entry point for GPU attestation verification.

    Args:
        gpu_evidence_b64: Base64-encoded GPU attestation evidence envelope
            (JSON containing arch, certificate, evidence, nonce)
        device_index: GPU device index
        policy: Optional AttestationPolicy to validate claims against
        expected_nonce: Optional nonce that was issued to the GPU agent.
            If provided, the nonce in the evidence envelope must match.
            If not provided, the nonce from the evidence is returned in
            claims.raw_overall_claims["eat_nonce"] for external verification.

    Returns:
        Tuple of (is_verified, claims, error_message):
            - is_verified: True if attestation and policy checks pass
            - claims: GpuClaims if verification succeeded, None otherwise
            - error_message: Error string on failure, None on success
    """
    nvidia_logging.log_function_entry("verify_gpu_evidence", device_index=device_index)
    nvidia_logging.log_section_header("GPU ATTESTATION VERIFICATION")

    # Step 1: Decode the outer base64 envelope
    try:
        gpu_envelope_raw = base64.b64decode(gpu_evidence_b64)
    except Exception as e:
        return False, None, f"GPU {device_index}: failed to decode evidence: {e}"

    if len(gpu_envelope_raw) == 0:
        return False, None, f"GPU {device_index}: empty evidence"

    # Step 2: Parse the JSON envelope
    try:
        gpu_envelope = json.loads(gpu_envelope_raw)
    except json.JSONDecodeError as e:
        return False, None, f"GPU {device_index}: invalid evidence JSON: {e}"

    # Step 3: Extract and validate required fields
    arch = gpu_envelope.get("arch")
    certificate = gpu_envelope.get("certificate")
    evidence = gpu_envelope.get("evidence")
    nonce = gpu_envelope.get("nonce")

    missing_fields = [
        k
        for k in ["arch", "certificate", "evidence", "nonce"]
        if not gpu_envelope.get(k)
    ]
    if missing_fields:
        return False, None, f"GPU {device_index}: missing fields: {missing_fields}"

    # Step 4: Validate architecture
    if arch not in SUPPORTED_GPU_ARCHITECTURES:
        return (
            False,
            None,
            f"GPU {device_index}: unsupported architecture '{arch}'",
        )

    # Step 5: Verify nonce matches issued nonce (if expected_nonce is provided)
    if expected_nonce is not None:
        if nonce.lower() != expected_nonce.lower():
            return (
                False,
                None,
                f"GPU {device_index}: evidence nonce does not match expected nonce",
            )
        nvidia_logging.log_verification_step("Nonce freshness", "PASS", log=logger)

    # Step 6: Call NRAS for remote attestation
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

    # Step 6: Verify NRAS token signatures, digests, and nonce
    try:
        verify_nras_response(nras_response, nonce)
    except TokenVerificationError as e:
        nvidia_logging.log_verification_step(
            "NRAS token verification", "FAIL", str(e), log=logger
        )
        return False, None, f"GPU {device_index}: token verification failed: {e}"

    # Step 7: Parse claims
    try:
        claims = extract_detached_claims(nras_response, device_index)
    except ValueError as e:
        return (
            False,
            None,
            f"GPU {device_index}: failed to parse NRAS claims: {e}",
        )

    # Log all claims to debug
    logger.debug(f"=== GPU {device_index} NRAS Overall Claims ===")
    for k, v in claims.raw_overall_claims.items():
        logger.debug(f"  GPU {device_index} | {k}: {v}")
    logger.debug(f"=== GPU {device_index} NRAS Detached Claims ===")
    for k, v in claims.raw_claims.items():
        logger.debug(f"  GPU {device_index} | {k}: {v}")
    logger.debug(f"=== End GPU {device_index} NRAS Claims ===")

    # Step 8: Check overall result
    if claims.overall_att_result is not True:
        nvidia_logging.log_verification_step("Overall attestation", "FAIL", log=logger)
        return (
            False,
            claims,
            f"GPU {device_index}: NRAS attestation result is false",
        )

    nvidia_logging.log_verification_step("NRAS remote attestation", "PASS", log=logger)

    # Step 9: Optional policy validation
    if policy is not None:
        try:
            policy.validate_claims(claims)
        except PolicyValidationError as e:
            nvidia_logging.log_verification_step(
                "Policy validation", "FAIL", str(e), log=logger
            )
            return (
                False,
                claims,
                f"GPU {device_index}: policy validation failed: {e}",
            )
        nvidia_logging.log_verification_step("Policy validation", "PASS", log=logger)

    logger.info(f"GPU {device_index} ({arch}): verification successful")
    nvidia_logging.log_function_exit("verify_gpu_evidence", "verified")
    return True, claims, None


def verify_gpu_attestation(
    gpu_evidence_list: List[Dict[str, Any]],
    policy: Optional[AttestationPolicy] = None,
    expected_nonce: Optional[str] = None,
) -> Tuple[bool, List[Optional[GpuClaims]], Optional[str]]:
    """
    Verify multiple GPUs' attestation evidence.

    Args:
        gpu_evidence_list: List of dicts with "evidence" (base64), "device-index" (int),
            and "type" (str) keys.
        policy: Optional AttestationPolicy for claims validation
        expected_nonce: Optional nonce that was issued to the GPU agent.
            If provided, each evidence envelope's nonce must match.

    Returns:
        Tuple of (all_verified, claims_list, first_error):
            - all_verified: True if all GPUs pass
            - claims_list: List of GpuClaims (one per GPU, None if failed)
            - first_error: First error message, or None if all pass
    """
    nvidia_logging.log_function_entry(
        "verify_gpu_attestation", count=len(gpu_evidence_list)
    )

    sorted_list = sorted(gpu_evidence_list, key=lambda e: e.get("device-index", 0))
    claims_list = []

    for entry in sorted_list:
        device_index = entry.get("device-index", 0)
        evidence_b64 = entry.get("evidence", "")

        ok, claims, error = verify_gpu_evidence(
            gpu_evidence_b64=evidence_b64,
            device_index=device_index,
            policy=policy,
            expected_nonce=expected_nonce,
        )

        claims_list.append(claims)

        if not ok:
            return False, claims_list, error

    return True, claims_list, None


def main():
    """CLI entry point for gpu-verify."""
    parser = argparse.ArgumentParser(
        description="Verify NVIDIA GPU attestation evidence via NRAS"
    )
    parser.add_argument(
        "evidence_file",
        help="Path to file containing base64-encoded GPU evidence envelope",
    )
    parser.add_argument(
        "--policy",
        "-p",
        help="Path to policy JSON file for claims validation",
    )
    parser.add_argument(
        "--nonce",
        "-n",
        help="Expected nonce (hex string) to verify against the evidence",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--quiet", "-q", action="store_true", help="Quiet output")

    args = parser.parse_args()
    nvidia_logging.setup_cli_logging(verbose=args.verbose, quiet=args.quiet)

    # Load evidence (file contains base64-encoded envelope as produced by the GPU agent)
    with open(args.evidence_file, "r") as f:
        evidence_b64 = f.read().strip()

    # Load optional policy
    policy = None
    if args.policy:
        policy = AttestationPolicy(policy_file=args.policy)

    # Verify
    ok, claims, error = verify_gpu_evidence(
        gpu_evidence_b64=evidence_b64,
        device_index=0,
        policy=policy,
        expected_nonce=args.nonce,
    )

    if ok:
        logger.info("GPU attestation verification: PASSED")
        if claims:
            logger.info(f"  Hardware model: {claims.hwmodel}")
            logger.info(f"  Driver version: {claims.driver_version}")
            logger.info(f"  vBIOS version: {claims.vbios_version}")
            logger.info(f"  Secure boot: {claims.secboot}")
            logger.info(f"  Debug status: {claims.dbgstat}")
            logger.info(f"  Measurements: {claims.measres}")
            eat_nonce = claims.raw_overall_claims.get("eat_nonce")
            if eat_nonce:
                logger.info(f"  Nonce: {eat_nonce}")
        sys.exit(0)
    else:
        logger.error(f"GPU attestation verification: FAILED - {error}")
        sys.exit(1)
