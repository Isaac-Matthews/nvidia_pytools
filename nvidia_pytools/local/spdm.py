# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# SPDM binary message parsers for GPU attestation reports.

"""
SPDM (Security Protocol and Data Model) binary message parsers.

Parses SPDM GET_MEASUREMENTS request and MEASUREMENTS response messages
from the raw GPU attestation report binary.
"""

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .constants import (
    SIGNATURE_LENGTH,
    SPDM_MEASUREMENT_SPEC_DMTF,
    SPDM_NONCE_SIZE,
    SPDM_REQ_CODE_GET_MEASUREMENTS,
    SPDM_REQUEST_SIZE,
    SPDM_RES_CODE_MEASUREMENTS,
    SPDM_VERSION_1_1,
)


class SpdmParseError(Exception):
    """Raised when SPDM binary parsing fails."""

    pass


@dataclass
class SpdmRequest:
    """Parsed SPDM GET_MEASUREMENTS request (37 bytes)."""

    version: int
    request_response_code: int
    param1: int
    param2: int
    nonce: bytes  # 32 bytes
    slot_id_param: int


@dataclass
class DmtfMeasurementBlock:
    """A single DMTF measurement block within the measurement record."""

    index: int  # 1-based
    measurement_spec: int
    value_type: int
    value: bytes  # The actual measurement hash


@dataclass
class SpdmResponse:
    """Parsed SPDM MEASUREMENTS response."""

    version: int
    request_response_code: int
    param1: int
    param2: int
    number_of_blocks: int
    measurement_record: bytes
    nonce: bytes  # 32 bytes (responder nonce)
    opaque_data: bytes
    signature: bytes  # Inner signature (96 bytes)
    measurements: List[DmtfMeasurementBlock] = field(default_factory=list)


def parse_spdm_request(data: bytes) -> SpdmRequest:
    """
    Parse a 37-byte SPDM GET_MEASUREMENTS request.

    Args:
        data: Raw bytes (exactly 37 bytes)

    Returns:
        SpdmRequest with parsed fields

    Raises:
        SpdmParseError: If data is malformed
    """
    if len(data) != SPDM_REQUEST_SIZE:
        raise SpdmParseError(
            f"SPDM request must be {SPDM_REQUEST_SIZE} bytes, got {len(data)}"
        )

    version = data[0]
    req_code = data[1]
    param1 = data[2]
    param2 = data[3]
    nonce = data[4:36]
    slot_id = data[36]

    if version != SPDM_VERSION_1_1:
        raise SpdmParseError(
            f"Expected SPDM version 0x{SPDM_VERSION_1_1:02x}, " f"got 0x{version:02x}"
        )

    if req_code != SPDM_REQ_CODE_GET_MEASUREMENTS:
        raise SpdmParseError(
            f"Expected request code 0x{SPDM_REQ_CODE_GET_MEASUREMENTS:02x}, "
            f"got 0x{req_code:02x}"
        )

    return SpdmRequest(
        version=version,
        request_response_code=req_code,
        param1=param1,
        param2=param2,
        nonce=nonce,
        slot_id_param=slot_id,
    )


def parse_spdm_response(
    data: bytes, signature_length: int = SIGNATURE_LENGTH
) -> SpdmResponse:
    """
    Parse a variable-length SPDM MEASUREMENTS response.

    Args:
        data: Raw bytes of the SPDM response (including inner signature)
        signature_length: Expected signature length (default 96 for P-384)

    Returns:
        SpdmResponse with parsed fields and measurement blocks

    Raises:
        SpdmParseError: If data is malformed
    """
    if len(data) < 8:
        raise SpdmParseError(f"SPDM response too short: {len(data)} bytes")

    offset = 0

    # Header (4 bytes)
    version = data[offset]
    offset += 1
    res_code = data[offset]
    offset += 1
    param1 = data[offset]
    offset += 1
    param2 = data[offset]
    offset += 1

    if version != SPDM_VERSION_1_1:
        raise SpdmParseError(
            f"Expected SPDM version 0x{SPDM_VERSION_1_1:02x}, " f"got 0x{version:02x}"
        )

    if res_code != SPDM_RES_CODE_MEASUREMENTS:
        raise SpdmParseError(
            f"Expected response code 0x{SPDM_RES_CODE_MEASUREMENTS:02x}, "
            f"got 0x{res_code:02x}"
        )

    # NumberOfBlocks (1 byte)
    number_of_blocks = data[offset]
    offset += 1
    if number_of_blocks == 0:
        raise SpdmParseError("NumberOfBlocks must be > 0")

    # MeasurementRecordLength (3 bytes, little-endian)
    mrl_bytes = data[offset : offset + 3]
    if len(mrl_bytes) < 3:
        raise SpdmParseError("Truncated MeasurementRecordLength")
    measurement_record_length = (
        mrl_bytes[0] | (mrl_bytes[1] << 8) | (mrl_bytes[2] << 16)
    )
    offset += 3

    # MeasurementRecord
    if offset + measurement_record_length > len(data):
        raise SpdmParseError(
            f"MeasurementRecord extends beyond data: need {measurement_record_length} "
            f"bytes at offset {offset}, have {len(data) - offset}"
        )
    measurement_record = data[offset : offset + measurement_record_length]
    offset += measurement_record_length

    # Responder Nonce (32 bytes)
    if offset + SPDM_NONCE_SIZE > len(data):
        raise SpdmParseError("Truncated responder nonce")
    nonce = data[offset : offset + SPDM_NONCE_SIZE]
    offset += SPDM_NONCE_SIZE

    # OpaqueLength (2 bytes, little-endian)
    if offset + 2 > len(data):
        raise SpdmParseError("Truncated OpaqueLength")
    opaque_length = struct.unpack_from("<H", data, offset)[0]
    offset += 2

    # OpaqueData
    if offset + opaque_length > len(data):
        raise SpdmParseError(
            f"OpaqueData extends beyond data: need {opaque_length} "
            f"bytes at offset {offset}, have {len(data) - offset}"
        )
    opaque_data = data[offset : offset + opaque_length]
    offset += opaque_length

    if not opaque_data:
        raise SpdmParseError("OpaqueData must not be empty")

    # Inner Signature (optional — may be 0 when outer signature covers the whole message)
    if signature_length > 0:
        if offset + signature_length > len(data):
            raise SpdmParseError(
                f"Truncated inner signature: need {signature_length} bytes "
                f"at offset {offset}, have {len(data) - offset}"
            )
        signature = data[offset : offset + signature_length]
        offset += signature_length
    else:
        signature = b""

    # Validate we consumed everything
    if offset != len(data):
        raise SpdmParseError(
            f"Trailing bytes in SPDM response: consumed {offset}, total {len(data)}"
        )

    # Parse measurement blocks
    measurements = parse_measurement_record(measurement_record, number_of_blocks)

    return SpdmResponse(
        version=version,
        request_response_code=res_code,
        param1=param1,
        param2=param2,
        number_of_blocks=number_of_blocks,
        measurement_record=measurement_record,
        nonce=nonce,
        opaque_data=opaque_data,
        signature=signature,
        measurements=measurements,
    )


def parse_measurement_record(
    data: bytes, expected_blocks: int
) -> List[DmtfMeasurementBlock]:
    """
    Parse measurement blocks from the SPDM measurement record.

    Args:
        data: Raw measurement record bytes
        expected_blocks: Expected number of blocks (from SPDM response header)

    Returns:
        List of DmtfMeasurementBlock

    Raises:
        SpdmParseError: If parsing fails
    """
    blocks = []
    offset = 0

    while offset < len(data):
        if offset + 4 > len(data):
            raise SpdmParseError(
                f"Truncated measurement block header at offset {offset}"
            )

        # Block header
        index = data[offset]
        offset += 1
        measurement_spec = data[offset]
        offset += 1
        measurement_size = struct.unpack_from("<H", data, offset)[0]
        offset += 2

        if index < 1:
            raise SpdmParseError(f"Invalid measurement index {index} (must be >= 1)")

        if measurement_spec != SPDM_MEASUREMENT_SPEC_DMTF:
            raise SpdmParseError(
                f"Unsupported measurement spec 0x{measurement_spec:02x} "
                f"(expected 0x{SPDM_MEASUREMENT_SPEC_DMTF:02x})"
            )

        # Measurement data (contains DMTF block)
        if offset + measurement_size > len(data):
            raise SpdmParseError(f"Measurement block {index} extends beyond record")
        measurement_data = data[offset : offset + measurement_size]
        offset += measurement_size

        # Parse DMTF block: ValueType (1) + ValueSize (2 LE) + Value
        if len(measurement_data) < 3:
            raise SpdmParseError(f"Measurement block {index} DMTF data too short")
        value_type = measurement_data[0]
        value_size = struct.unpack_from("<H", measurement_data, 1)[0]
        value = measurement_data[3 : 3 + value_size]

        if len(value) != value_size:
            raise SpdmParseError(
                f"Measurement block {index} value truncated: "
                f"expected {value_size}, got {len(value)}"
            )

        blocks.append(
            DmtfMeasurementBlock(
                index=index,
                measurement_spec=measurement_spec,
                value_type=value_type,
                value=value,
            )
        )

    if offset != len(data):
        raise SpdmParseError(
            f"Trailing bytes in measurement record: consumed {offset}, total {len(data)}"
        )

    if len(blocks) != expected_blocks:
        raise SpdmParseError(
            f"Expected {expected_blocks} measurement blocks, parsed {len(blocks)}"
        )

    return blocks
