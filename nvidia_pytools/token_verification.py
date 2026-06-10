# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Token verification - Verify NRAS EAT token signatures, digests, and nonce.

"""
NRAS EAT token verification.

This module verifies the cryptographic integrity of NRAS attestation responses:
1. JWT signature verification (ES384) using NRAS JWKS public keys
2. Submodule digest verification (SHA-256 of per-GPU JWTs)
3. EAT nonce verification (matches the submitted nonce)

"""

import hashlib
from typing import Any, Dict, Optional

import jwt
from jwt import PyJWKClient

from . import nvidia_logging
from .fetch import NRAS_JWKS_URL, fetch_nras_jwks

logger = nvidia_logging.get_logger(__name__)

# Expected issuer for NRAS tokens
NRAS_ISSUER = "https://nras.attestation.nvidia.com"


class TokenVerificationError(Exception):
    """Exception raised when token verification fails."""

    pass


def verify_token_signature(token: str, jwks_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verify a JWT's ES384 signature against NRAS JWKS keys.

    Args:
        token: Raw JWT string (header.payload.signature)
        jwks_data: JWKS dictionary from fetch_nras_jwks()

    Returns:
        Decoded payload dictionary

    Raises:
        TokenVerificationError: If signature verification fails
    """
    try:
        # Extract the header to get kid for key lookup
        unverified_header = jwt.get_unverified_header(token)
        kid = unverified_header.get("kid")
        if not kid:
            raise TokenVerificationError("JWT header missing 'kid' field")

        # Find the matching key in JWKS
        signing_key = None
        for key_data in jwks_data.get("keys", []):
            if key_data.get("kid") == kid:
                signing_key = jwt.algorithms.ECAlgorithm.from_jwk(key_data)
                break

        if signing_key is None:
            raise TokenVerificationError(f"No key with kid='{kid}' found in NRAS JWKS")

        # Verify signature and decode
        payload = jwt.decode(
            token,
            signing_key,
            algorithms=["ES384"],
            options={
                "verify_iss": False,  # We check issuer ourselves below
                "verify_aud": False,
                "verify_exp": False,  # EAT tokens may not have exp
            },
        )

        # Validate issuer
        iss = payload.get("iss")
        if iss and not iss.startswith(NRAS_ISSUER):
            raise TokenVerificationError(
                f"Unexpected token issuer: '{iss}' (expected {NRAS_ISSUER})"
            )

        logger.debug(f"JWT signature verified (kid={kid})")
        return payload

    except jwt.InvalidSignatureError:
        raise TokenVerificationError("JWT signature verification failed")
    except jwt.DecodeError as e:
        raise TokenVerificationError(f"JWT decode error: {e}")
    except TokenVerificationError:
        raise
    except Exception as e:
        raise TokenVerificationError(f"JWT verification error: {e}")


def verify_submod_digests(
    overall_payload: Dict[str, Any], gpu_tokens: Dict[str, str]
) -> None:
    """
    Verify that per-GPU JWT digests match the submods in the overall token.

    The overall EAT token contains:
        "submods": {"GPU-0": ["DIGEST", ["SHA-256", "<hex>"]], ...}

    Each digest is SHA-256 of the entire raw submodule JWT string.

    Args:
        overall_payload: Decoded overall JWT payload
        gpu_tokens: Dict of GPU key -> raw JWT string (e.g. {"GPU-0": "ey..."})

    Raises:
        TokenVerificationError: If any digest mismatches
    """
    submods = overall_payload.get("submods")
    if not submods:
        raise TokenVerificationError("Overall token missing 'submods' field")

    # Submod count must match device token count
    if len(submods) != len(gpu_tokens):
        raise TokenVerificationError(
            f"Submod count mismatch: overall token has {len(submods)} submods, "
            f"but response contains {len(gpu_tokens)} device tokens"
        )

    for gpu_key, raw_token in gpu_tokens.items():
        submod_entry = submods.get(gpu_key)
        if submod_entry is None:
            raise TokenVerificationError(
                f"No submod entry for '{gpu_key}' in overall token"
            )

        # Parse: ["DIGEST", ["SHA-256", "<hex_digest>"]] or ["DIGEST", ["SHA256", "<hex_digest>"]]
        if (
            not isinstance(submod_entry, list)
            or len(submod_entry) != 2
            or submod_entry[0] != "DIGEST"
            or not isinstance(submod_entry[1], list)
            or len(submod_entry[1]) != 2
            or submod_entry[1][0] not in ("SHA256", "SHA-256")
        ):
            raise TokenVerificationError(
                f"Invalid submod format for '{gpu_key}': {submod_entry}"
            )

        expected_digest = submod_entry[1][1].lower()
        actual_digest = hashlib.sha256(raw_token.encode("ascii")).hexdigest()

        if actual_digest != expected_digest:
            raise TokenVerificationError(
                f"Submod digest mismatch for '{gpu_key}': "
                f"expected {expected_digest}, got {actual_digest}"
            )

        logger.debug(f"Submod digest verified for {gpu_key}")


def verify_eat_nonce(overall_payload: Dict[str, Any], expected_nonce: str) -> None:
    """
    Verify that the EAT nonce in the overall token matches the submitted nonce.

    Args:
        overall_payload: Decoded overall JWT payload
        expected_nonce: The nonce originally submitted to NRAS (hex string)

    Raises:
        TokenVerificationError: If nonce doesn't match
    """
    eat_nonce = overall_payload.get("eat_nonce")
    if eat_nonce is None:
        raise TokenVerificationError("Overall token missing 'eat_nonce' field")

    if eat_nonce.lower() != expected_nonce.lower():
        raise TokenVerificationError(
            f"EAT nonce mismatch: expected {expected_nonce}, got {eat_nonce}"
        )

    logger.debug("EAT nonce verified")


def verify_nras_response(
    nras_response: list,
    nonce: str,
    jwks: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Perform full cryptographic verification of an NRAS attestation response.

    This mirrors the checks in the official NVIDIA attestation SDK:
    1. Verify overall JWT signature (ES384) against NRAS JWKS
    2. Verify each per-GPU JWT signature
    3. Verify submod digests (SHA-256 of per-GPU JWTs)
    4. Verify EAT nonce matches submitted nonce

    Args:
        nras_response: Raw NRAS response [["JWT", "<overall>"], {"GPU-0": "<token>", ...}]
        nonce: The nonce originally submitted to NRAS
        jwks: Pre-fetched JWKS (if None, will be fetched from NRAS)

    Returns:
        Decoded overall payload dictionary

    Raises:
        TokenVerificationError: If any verification step fails
    """
    nvidia_logging.log_section_header("NRAS TOKEN VERIFICATION")

    # Parse response structure
    if not isinstance(nras_response, list) or len(nras_response) < 2:
        raise TokenVerificationError("Invalid NRAS response format")

    first = nras_response[0]
    if not isinstance(first, list) or len(first) < 2:
        raise TokenVerificationError("Invalid NRAS response: missing overall token")

    overall_token = first[1]
    gpu_tokens = nras_response[1] if isinstance(nras_response[1], dict) else {}

    # Fetch JWKS if not provided
    if jwks is None:
        logger.info("Fetching NRAS JWKS for token verification")
        jwks = fetch_nras_jwks()

    # Step 1: Verify overall JWT signature
    overall_payload = verify_token_signature(overall_token, jwks)
    nvidia_logging.log_verification_step(
        "Overall JWT signature (ES384)", "PASS", log=logger
    )

    # Step 2: Verify each per-GPU JWT signature and check for NRAS errors
    for gpu_key, gpu_token in gpu_tokens.items():
        device_payload = verify_token_signature(gpu_token, jwks)
        nvidia_logging.log_verification_step(
            f"{gpu_key} JWT signature (ES384)", "PASS", log=logger
        )
        # Check for NRAS error details in device claims
        error_details = device_payload.get("x-nvidia-error-details")
        if error_details:
            raise TokenVerificationError(
                f"NRAS reported error for '{gpu_key}': {error_details}"
            )

    # Step 3: Verify submod digests
    verify_submod_digests(overall_payload, gpu_tokens)
    nvidia_logging.log_verification_step("Submod digests (SHA-256)", "PASS", log=logger)

    # Step 4: Verify nonce
    verify_eat_nonce(overall_payload, nonce)
    nvidia_logging.log_verification_step("EAT nonce", "PASS", log=logger)

    logger.info("NRAS token verification: all checks passed")
    return overall_payload
