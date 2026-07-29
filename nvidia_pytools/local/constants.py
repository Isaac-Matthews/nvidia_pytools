# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Constants for local GPU attestation verification.

"""
Constants, root certificates, and enumerations for local verification.
"""

from enum import IntEnum

# ---------------------------------------------------------------------------
# Architecture Constants
# ---------------------------------------------------------------------------

SIGNATURE_LENGTH = 96  # ECDSA P-384: 48-byte R + 48-byte S
SPDM_REQUEST_SIZE = 37  # Fixed size of SPDM GET_MEASUREMENTS request
SPDM_NONCE_SIZE = 32  # Nonce field size in both request and response

# SPDM protocol constants
SPDM_VERSION_1_1 = 0x11
SPDM_REQ_CODE_GET_MEASUREMENTS = 0xE0
SPDM_RES_CODE_MEASUREMENTS = 0x60
SPDM_MEASUREMENT_SPEC_DMTF = 0x01

# NVDEC0 status values
NVDEC0_ENABLED = 0xAA
NVDEC0_DISABLED = 0x55
# RIM (golden) measurement index for NVDEC0.
NVDEC0_MEASUREMENT_INDEX = 35


# ---------------------------------------------------------------------------
# GPU Opaque Data Types (TLV type field values)
# ---------------------------------------------------------------------------


class GpuOpaqueDataType(IntEnum):
    """GPU-specific opaque data field types in the SPDM response."""

    CERT_ISSUER_NAME = 1
    CERT_AUTHORITY_KEY_IDENTIFIER = 2
    DRIVER_VERSION = 3
    GPU_INFO = 4
    SKU = 5
    VBIOS_VERSION = 6
    MANUFACTURER_ID = 7
    TAMPER_DETECTION = 8
    SMC = 9
    VPR = 10
    NVDEC0_STATUS = 11
    MSRSCNT = 12
    CPRINFO = 13
    BOARD_ID = 14
    CHIP_SKU = 15
    CHIP_SKU_MOD = 16
    PROJECT = 17
    PROJECT_SKU = 18
    PROJECT_SKU_MOD = 19
    FWID = 20
    PROTECTED_PCIE_STATUS = 21
    SWITCH_PDI = 22
    FLOORSWEPT_PORTS = 23
    POSITION_ID = 24
    LOCK_SWITCH_STATUS = 25
    GPU_LINK_CONN = 32
    SYS_ENABLE_STATUS = 33
    OPAQUE_DATA_VERSION = 34
    CHIP_INFO = 35
    FEATURE_FLAG = 36


# GPU mode values from FEATURE_FLAG
class GpuMode(IntEnum):
    """GPU confidential computing mode from FEATURE_FLAG opaque data."""

    MPT = 0
    SPT = 1
    PPCIE = 2


# ---------------------------------------------------------------------------
# Service URLs
# ---------------------------------------------------------------------------

RIM_SERVICE_BASE_URL = "https://rim.attestation.nvidia.com"
RIM_SERVICE_ENDPOINT = "/v1/rim/"

OCSP_BASE_URL = "https://ocsp.ndis.nvidia.com"


# ---------------------------------------------------------------------------
# Certificate OIDs for FWID extraction
# ---------------------------------------------------------------------------

# Hopper: FWID is in extension with this OID (last 48 bytes)
FWID_OID_HOPPER = "2.23.133.5.4.1"

# Blackwell: FWID is in extension with this OID (ASN.1 sequence)
FWID_OID_BLACKWELL = "2.23.133.5.4.1.1"


# ---------------------------------------------------------------------------
# Root CA Certificates (Trust Anchors)
# ---------------------------------------------------------------------------

# NVIDIA Device Identity CA — used for GPU attestation report cert chain
DEVICE_ROOT_CERT_PEM = """\
-----BEGIN CERTIFICATE-----
MIICCzCCAZCgAwIBAgIQLTZwscoQBBHB/sDoKgZbVDAKBggqhkjOPQQDAzA1MSIw
IAYDVQQDDBlOVklESUEgRGV2aWNlIElkZW50aXR5IENBMQ8wDQYDVQQKDAZOVklE
SUEwIBcNMjExMTA1MDAwMDAwWhgPOTk5OTEyMzEyMzU5NTlaMDUxIjAgBgNVBAMM
GU5WSURJQSBEZXZpY2UgSWRlbnRpdHkgQ0ExDzANBgNVBAoMBk5WSURJQTB2MBAG
ByqGSM49AgEGBSuBBAAiA2IABA5MFKM7+KViZljbQSlgfky/RRnEQScW9NDZF8SX
gAW96r6u/Ve8ZggtcYpPi2BS4VFu6KfEIrhN6FcHG7WP05W+oM+hxj7nyA1r1jkB
2Ry70YfThX3Ba1zOryOP+MJ9vaNjMGEwDwYDVR0TAQH/BAUwAwEB/zAOBgNVHQ8B
Af8EBAMCAQYwHQYDVR0OBBYEFFeF/4PyY8xlfWi3Olv0jUrL+0lfMB8GA1UdIwQY
MBaAFFeF/4PyY8xlfWi3Olv0jUrL+0lfMAoGCCqGSM49BAMDA2kAMGYCMQCPeFM3
TASsKQVaT+8S0sO9u97PVGCpE9d/I42IT7k3UUOLSR/qvJynVOD1vQKVXf0CMQC+
EY55WYoDBvs2wPAH1Gw4LbcwUN8QCff8bFmV4ZxjCRr4WXTLFHBKjbfneGSBWwA=
-----END CERTIFICATE-----"""

# NVIDIA CoRIM signing Root CA — used for RIM cert chain
RIM_ROOT_CERT_PEM = """\
-----BEGIN CERTIFICATE-----
MIICKTCCAbCgAwIBAgIQRdrjoA5QN73fh1N17LXicDAKBggqhkjOPQQDAzBFMQsw
CQYDVQQGEwJVUzEPMA0GA1UECgwGTlZJRElBMSUwIwYDVQQDDBxOVklESUEgQ29S
SU0gc2lnbmluZyBSb290IENBMCAXDTIzMDMxNjE1MzczNFoYDzIwNTMwMzA4MTUz
NzM0WjBFMQswCQYDVQQGEwJVUzEPMA0GA1UECgwGTlZJRElBMSUwIwYDVQQDDBxO
VklESUEgQ29SSU0gc2lnbmluZyBSb290IENBMHYwEAYHKoZIzj0CAQYFK4EEACID
YgAEuECyi9vNM+Iw2lfUzyBldHAwaC1HF7TCgp12QcEyUTm3Tagxwr48d55+K2VI
lWYIDk7NlAIQdcV/Ff7euGLI+Qauj93HsSI4WX298PpW54RTgz9tC+Q684caR/BX
WEeZo2MwYTAdBgNVHQ4EFgQUpaXrOPK4ZDAk08DBskn594zeZjAwHwYDVR0jBBgw
FoAUpaXrOPK4ZDAk08DBskn594zeZjAwDwYDVR0TAQH/BAUwAwEB/zAOBgNVHQ8B
Af8EBAMCAQYwCgYIKoZIzj0EAwMDZwAwZAIwHGDyscDP6ihHqRvZlI3eqZ4YkvjE
1duaN84tAHRVgxVMvNrp5Tnom3idHYGW/dskAjATvjIx6VzHm/4e2GiZAyZEIUBD
OKPzp5ei/A0iUZpdvngenDwV8Qa/wGdiTmJ7Bp4=
-----END CERTIFICATE-----"""
