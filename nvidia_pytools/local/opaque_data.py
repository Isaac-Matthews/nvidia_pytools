# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# GPU opaque data TLV parser.

"""
GPU-specific opaque data parser.

Parses the TLV (Type-Length-Value) encoded opaque data from the SPDM response,
extracting driver version, VBIOS version, FWID, chip info, and other GPU metadata.
"""

import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .constants import GpuOpaqueDataType


class OpaqueDataParseError(Exception):
    """Raised when opaque data parsing fails."""

    pass


@dataclass
class GpuOpaqueData:
    """Parsed GPU opaque data fields."""

    driver_version: Optional[str] = None
    vbios_version: Optional[str] = None
    chip_sku: Optional[str] = None
    project: Optional[str] = None
    project_sku: Optional[str] = None
    chip_info: Optional[str] = None
    fwid: Optional[bytes] = None
    nvdec0_status: Optional[int] = None
    opaque_data_version: Optional[int] = None
    feature_flag: Optional[int] = None
    manufacturer_id: Optional[bytes] = None
    gpu_info: Optional[bytes] = None
    switch_pdis: List[bytes] = field(default_factory=list)
    msrscnt: List[int] = field(default_factory=list)

    # All raw fields for extensibility
    raw_fields: Dict[int, bytes] = field(default_factory=dict)


def parse_opaque_data(data: bytes) -> GpuOpaqueData:
    """
    Parse GPU opaque data from TLV-encoded bytes.

    TLV format (repeating):
        Type:  2 bytes (uint16_t, little-endian)
        Size:  2 bytes (uint16_t, little-endian)
        Data:  Size bytes

    Args:
        data: Raw opaque data bytes from SPDM response

    Returns:
        GpuOpaqueData with parsed fields

    Raises:
        OpaqueDataParseError: If parsing fails
    """
    result = GpuOpaqueData()
    offset = 0

    while offset < len(data):
        # Need at least 4 bytes for type + size
        if offset + 4 > len(data):
            raise OpaqueDataParseError(f"Truncated TLV header at offset {offset}")

        data_type = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        data_size = struct.unpack_from("<H", data, offset)[0]
        offset += 2

        if offset + data_size > len(data):
            raise OpaqueDataParseError(
                f"TLV field type={data_type} extends beyond data: "
                f"need {data_size} bytes at offset {offset}, have {len(data) - offset}"
            )

        field_data = data[offset : offset + data_size]
        offset += data_size

        # Store raw field
        result.raw_fields[data_type] = field_data

        # Parse known types
        _parse_field(result, data_type, field_data)

    return result


def _parse_field(result: GpuOpaqueData, data_type: int, data: bytes) -> None:
    """Parse a single opaque data field by type."""
    try:
        field_type = GpuOpaqueDataType(data_type)
    except ValueError:
        # Unknown type — already stored in raw_fields
        return

    if field_type == GpuOpaqueDataType.DRIVER_VERSION:
        # String (null-terminated or raw bytes)
        result.driver_version = data.rstrip(b"\x00").decode("ascii", errors="replace")

    elif field_type == GpuOpaqueDataType.VBIOS_VERSION:
        result.vbios_version = _decode_vbios_version(data)

    elif field_type == GpuOpaqueDataType.CHIP_SKU:
        result.chip_sku = data.rstrip(b"\x00").decode("ascii", errors="replace")

    elif field_type == GpuOpaqueDataType.PROJECT:
        result.project = data.rstrip(b"\x00").decode("ascii", errors="replace")

    elif field_type == GpuOpaqueDataType.PROJECT_SKU:
        result.project_sku = data.rstrip(b"\x00").decode("ascii", errors="replace")

    elif field_type == GpuOpaqueDataType.CHIP_INFO:
        result.chip_info = data.rstrip(b"\x00").decode("ascii", errors="replace")

    elif field_type == GpuOpaqueDataType.FWID:
        result.fwid = data

    elif field_type == GpuOpaqueDataType.NVDEC0_STATUS:
        if len(data) >= 1:
            result.nvdec0_status = data[0]

    elif field_type == GpuOpaqueDataType.OPAQUE_DATA_VERSION:
        # uint64 little-endian (up to 8 bytes)
        result.opaque_data_version = int.from_bytes(
            data[:8].ljust(8, b"\x00"), byteorder="little"
        )

    elif field_type == GpuOpaqueDataType.FEATURE_FLAG:
        # uint64 little-endian
        result.feature_flag = int.from_bytes(
            data[:8].ljust(8, b"\x00"), byteorder="little"
        )

    elif field_type == GpuOpaqueDataType.MANUFACTURER_ID:
        result.manufacturer_id = data

    elif field_type == GpuOpaqueDataType.GPU_INFO:
        result.gpu_info = data

    elif field_type == GpuOpaqueDataType.MSRSCNT:
        # Array of uint32 little-endian
        if len(data) % 4 != 0:
            raise OpaqueDataParseError(
                f"MSRSCNT data size {len(data)} not multiple of 4"
            )
        result.msrscnt = [
            struct.unpack_from("<I", data, i)[0] for i in range(0, len(data), 4)
        ]

    elif field_type == GpuOpaqueDataType.SWITCH_PDI:
        # Array of 8-byte PDI elements
        if len(data) % 8 != 0:
            raise OpaqueDataParseError(
                f"SWITCH_PDI data size {len(data)} not multiple of 8"
            )
        result.switch_pdis = [data[i : i + 8] for i in range(0, len(data), 8)]


def _decode_vbios_version(data: bytes) -> str:
    """
    Decode VBIOS version from raw bytes.

    The VBIOS version is encoded with bytes reversed, converted to hex,
    then rearranged: second_half + 2 chars before midpoint, formatted as
    dot-separated pairs (XX.XX.XX.XX.XX).

    """
    if not data:
        return ""

    reversed_hex = data[::-1].hex().upper()

    half_len = len(reversed_hex) // 2
    second_half = reversed_hex[half_len:]
    before_middle = reversed_hex[half_len - 2 : half_len]
    version_hex = second_half + before_middle

    pairs = [version_hex[i : i + 2] for i in range(0, len(version_hex), 2)]
    return ".".join(pairs)
