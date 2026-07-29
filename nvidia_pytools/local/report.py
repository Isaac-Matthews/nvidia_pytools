# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Attestation report parser — splits the binary blob into components.

"""
Attestation report parser.

Splits the raw GPU attestation report binary into its constituent parts:
SPDM request, SPDM response, outer signature, and parsed opaque data.
"""

import base64
from dataclasses import dataclass
from typing import Optional

from .constants import SIGNATURE_LENGTH, SPDM_REQUEST_SIZE
from .opaque_data import GpuOpaqueData, parse_opaque_data
from .spdm import (
    SpdmParseError,
    SpdmRequest,
    SpdmResponse,
    parse_spdm_request,
    parse_spdm_response,
)


class ReportParseError(Exception):
    """Raised when attestation report parsing fails."""

    pass


@dataclass
class ParsedAttestationReport:
    """Fully parsed GPU attestation report."""

    # Raw components
    raw_data: bytes  # Full blob
    data_without_signature: bytes  # Blob minus outer signature (signed data)
    outer_signature: bytes  # 96 bytes ECDSA P-384 R||S

    # Parsed SPDM messages
    spdm_request: SpdmRequest
    spdm_response: SpdmResponse

    # Parsed opaque data
    opaque_data: GpuOpaqueData

    # Certificate chain (PEM string)
    cert_chain_pem: str


def parse_attestation_report(
    evidence_b64: str,
    certificate_b64: str,
    signature_length: int = SIGNATURE_LENGTH,
) -> ParsedAttestationReport:
    """
    Parse a raw GPU attestation report from base64-encoded evidence.

    Binary layout:
        [SPDM Request (37 bytes)][SPDM Response (variable)][Outer Signature (96 bytes)]

    Args:
        evidence_b64: Base64-encoded raw attestation report binary
        certificate_b64: Base64-encoded PEM certificate chain
        signature_length: Outer signature length (default 96)

    Returns:
        ParsedAttestationReport with all components

    Raises:
        ReportParseError: If the report cannot be parsed
    """
    # Decode evidence
    try:
        raw_data = base64.b64decode(evidence_b64)
    except Exception as e:
        raise ReportParseError(f"Failed to decode evidence base64: {e}")

    min_size = SPDM_REQUEST_SIZE + 8 + signature_length  # req + min response + sig
    if len(raw_data) < min_size:
        raise ReportParseError(
            f"Attestation report too short: {len(raw_data)} bytes "
            f"(minimum {min_size})"
        )

    # Decode certificate chain
    try:
        cert_chain_pem = base64.b64decode(certificate_b64).decode("utf-8")
    except Exception as e:
        raise ReportParseError(f"Failed to decode certificate base64: {e}")

    # Split: data | outer signature (last N bytes)
    data_without_signature = raw_data[:-signature_length]
    outer_signature = raw_data[-signature_length:]

    # Split data into SPDM request (first 37 bytes) and response (rest)
    spdm_request_bytes = data_without_signature[:SPDM_REQUEST_SIZE]
    spdm_response_bytes = data_without_signature[SPDM_REQUEST_SIZE:]

    # Parse SPDM request
    try:
        spdm_request = parse_spdm_request(spdm_request_bytes)
    except SpdmParseError as e:
        raise ReportParseError(f"SPDM request parse error: {e}")

    # Parse SPDM response (inner signature = 0; the "outer" signature IS the SPDM signature)
    try:
        spdm_response = parse_spdm_response(spdm_response_bytes, signature_length=0)
    except SpdmParseError as e:
        raise ReportParseError(f"SPDM response parse error: {e}")

    # Parse GPU opaque data from SPDM response
    try:
        opaque_data = parse_opaque_data(spdm_response.opaque_data)
    except Exception as e:
        raise ReportParseError(f"Opaque data parse error: {e}")

    return ParsedAttestationReport(
        raw_data=raw_data,
        data_without_signature=data_without_signature,
        outer_signature=outer_signature,
        spdm_request=spdm_request,
        spdm_response=spdm_response,
        opaque_data=opaque_data,
        cert_chain_pem=cert_chain_pem,
    )
