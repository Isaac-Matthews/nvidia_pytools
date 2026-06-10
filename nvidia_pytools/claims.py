# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Claims parsing - Decode and extract NRAS attestation claims from EAT tokens.

"""
Claims parsing for NVIDIA GPU attestation.

This module handles decoding JWT (EAT) tokens returned by NRAS and extracting
structured claims for policy evaluation.
"""

import base64
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import nvidia_logging

logger = nvidia_logging.get_logger(__name__)


@dataclass
class GpuClaims:
    """
    Parsed GPU attestation claims from an NRAS response.

    Claims are stored using official NVIDIA field names.
    Access via dict-style: claims["x-nvidia-gpu-driver-version"]
    or attribute-style for common fields: claims.hwmodel
    """

    # Raw claims from the detached (per-GPU) JWT
    raw_claims: Dict[str, Any] = field(default_factory=dict)
    # Raw claims from the overall JWT
    raw_overall_claims: Dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Look up a claim by official name, checking detached then overall."""
        if key in self.raw_claims:
            return self.raw_claims[key]
        if key in self.raw_overall_claims:
            return self.raw_overall_claims[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Look up a claim by official name with a default."""
        if key in self.raw_claims:
            return self.raw_claims[key]
        if key in self.raw_overall_claims:
            return self.raw_overall_claims[key]
        return default

    # Convenience properties for commonly accessed claims
    @property
    def overall_att_result(self) -> Optional[bool]:
        return self.raw_overall_claims.get("x-nvidia-overall-att-result")

    @property
    def hwmodel(self) -> Optional[str]:
        return self.raw_claims.get("hwmodel")

    @property
    def driver_version(self) -> Optional[str]:
        return self.raw_claims.get("x-nvidia-gpu-driver-version")

    @property
    def vbios_version(self) -> Optional[str]:
        return self.raw_claims.get("x-nvidia-gpu-vbios-version")

    @property
    def secboot(self) -> Optional[bool]:
        return self.raw_claims.get("secboot")

    @property
    def dbgstat(self) -> Optional[str]:
        return self.raw_claims.get("dbgstat")

    @property
    def measres(self) -> Optional[str]:
        return self.raw_claims.get("measres")

    @property
    def attestation_report_nonce_match(self) -> Optional[bool]:
        return self.raw_claims.get("x-nvidia-gpu-attestation-report-nonce-match")

    @property
    def attestation_report_signature_verified(self) -> Optional[bool]:
        return self.raw_claims.get("x-nvidia-gpu-attestation-report-signature-verified")


def decode_jwt_payload(token: str) -> Dict[str, Any]:
    """
    Decode a JWT payload without signature verification.

    Args:
        token: JWT token string (header.payload.signature)

    Returns:
        Decoded payload as a dictionary

    Raises:
        ValueError: If the token cannot be decoded
    """
    parts = token.split(".")
    if len(parts) < 2:
        raise ValueError("Invalid JWT format: expected at least 2 parts")

    payload_b64 = parts[1]
    # Add base64url padding
    padding_needed = 4 - len(payload_b64) % 4
    if padding_needed != 4:
        payload_b64 += "=" * padding_needed

    payload_bytes = base64.urlsafe_b64decode(payload_b64)
    return json.loads(payload_bytes)


def parse_nras_response(nras_response: list) -> Dict[str, Any]:
    """
    Parse an NRAS V4 response into structured components.

    NRAS V4 response format: [["JWT", "<overall-token>"], {"GPU-0": "<token>", ...}]

    Args:
        nras_response: Raw JSON response from NRAS

    Returns:
        Dictionary with 'overall_token', 'overall_claims', and 'gpu_tokens'

    Raises:
        ValueError: If the response format is invalid
    """
    if not isinstance(nras_response, list) or len(nras_response) < 2:
        raise ValueError(
            f"Invalid NRAS response format: expected list with >= 2 elements, "
            f"got {type(nras_response).__name__}"
        )

    # Index 0: ["JWT", "<overall-token>"]
    first = nras_response[0]
    if not isinstance(first, list) or len(first) < 2:
        raise ValueError(
            "Invalid NRAS response: first element should be ['JWT', '<token>']"
        )

    overall_token = first[1]
    overall_claims = decode_jwt_payload(overall_token)

    # Index 1: {"GPU-0": "<per-gpu-token>", ...}
    gpu_tokens = nras_response[1] if isinstance(nras_response[1], dict) else {}

    return {
        "overall_token": overall_token,
        "overall_claims": overall_claims,
        "gpu_tokens": gpu_tokens,
    }


def extract_overall_claims(nras_response: list) -> Dict[str, Any]:
    """
    Extract overall attestation claims from NRAS response.

    Args:
        nras_response: Raw JSON response from NRAS

    Returns:
        Overall claims dictionary
    """
    parsed = parse_nras_response(nras_response)
    return parsed["overall_claims"]


def extract_detached_claims(nras_response: list, device_index: int) -> GpuClaims:
    """
    Extract and parse per-GPU detached claims from an NRAS response.

    Args:
        nras_response: Raw JSON response from NRAS
        device_index: GPU device index (0-based)

    Returns:
        GpuClaims dataclass with parsed claim values

    Raises:
        ValueError: If the GPU token is not found
    """
    parsed = parse_nras_response(nras_response)
    overall_claims = parsed["overall_claims"]

    gpu_key = f"GPU-{device_index}"
    gpu_token = parsed["gpu_tokens"].get(gpu_key)
    if gpu_token is None:
        raise ValueError(f"No detached claims found for {gpu_key}")

    raw = decode_jwt_payload(gpu_token)

    return GpuClaims(
        raw_claims=raw,
        raw_overall_claims=overall_claims,
    )
