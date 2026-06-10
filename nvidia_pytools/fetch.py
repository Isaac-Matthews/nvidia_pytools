# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Fetch utilities - NVIDIA Remote Attestation Service (NRAS) API client.

"""
NRAS API client for NVIDIA GPU attestation.

This module provides functions for communicating with the NVIDIA Remote
Attestation Service (NRAS) V4 API, including submitting GPU attestation
evidence and fetching JWKS for token verification.
"""

from typing import Any, Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import nvidia_logging

logger = nvidia_logging.get_logger(__name__)

# NVIDIA Remote Attestation Service endpoints
NRAS_GPU_ATTEST_URL = "https://nras.attestation.nvidia.com/v4/attest/gpu"
NRAS_JWKS_URL = "https://nras.attestation.nvidia.com/.well-known/jwks.json"
NRAS_INFO_URL = "https://nras.attestation.nvidia.com/v4/info"

# Defaults
NRAS_TIMEOUT_SECONDS = 30


def create_retry_session(
    retries: int = 3,
    backoff_factor: float = 0.3,
    status_forcelist=(500, 502, 503, 504),
    timeout: int = NRAS_TIMEOUT_SECONDS,
) -> requests.Session:
    """
    Create a requests session with retry logic.

    Args:
        retries: Number of retries
        backoff_factor: Backoff multiplier between retries
        status_forcelist: HTTP status codes to retry on
        timeout: Request timeout in seconds

    Returns:
        Configured requests.Session
    """
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.timeout = timeout
    return session


def attest_gpu(
    nonce: str,
    arch: str,
    evidence_list: List[Dict[str, str]],
    claims_version: str = "3.0",
    timeout: int = NRAS_TIMEOUT_SECONDS,
) -> list:
    """
    Submit GPU attestation evidence to NVIDIA NRAS for remote verification.

    Args:
        nonce: 64-character hexadecimal nonce string
        arch: GPU architecture ("HOPPER" or "BLACKWELL")
        evidence_list: List of dicts with "evidence" and "certificate" keys
        claims_version: Claims version to request ("2.0" or "3.0")
        timeout: Request timeout in seconds

    Returns:
        NRAS response as a list: [["JWT", "<overall>"], {"GPU-0": "<detached>", ...}]

    Raises:
        ValueError: If NRAS returns a non-200 status
        requests.exceptions.Timeout: On timeout
        requests.exceptions.ConnectionError: On connection failure
    """
    nvidia_logging.log_function_entry("attest_gpu", arch=arch)

    # Validate nonce: must be a 64-character hex string
    if (
        not nonce
        or len(nonce) != 64
        or not all(c in "0123456789abcdefABCDEF" for c in nonce)
    ):
        raise ValueError("nonce must be a 64-character hexadecimal string")

    payload = {
        "nonce": nonce,
        "arch": arch,
        "evidence_list": evidence_list,
        "claims_version": claims_version,
    }

    nvidia_logging.log_network_request(NRAS_GPU_ATTEST_URL, method="POST")

    session = create_retry_session(timeout=timeout)
    response = session.post(
        NRAS_GPU_ATTEST_URL,
        json=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        timeout=timeout,
    )

    nvidia_logging.log_network_request(
        NRAS_GPU_ATTEST_URL, method="POST", status_code=response.status_code
    )

    if response.status_code != 200:
        error_body = response.text[:500]
        raise ValueError(
            f"NRAS attestation failed (HTTP {response.status_code}): {error_body}"
        )

    nvidia_logging.log_function_exit("attest_gpu", "success")
    return response.json()


def fetch_nras_jwks(timeout: int = NRAS_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """
    Fetch the NRAS JSON Web Key Set for EAT token signature verification.

    Args:
        timeout: Request timeout in seconds

    Returns:
        JWKS dictionary

    Raises:
        ValueError: If the request fails
    """
    nvidia_logging.log_network_request(NRAS_JWKS_URL, method="GET")

    session = create_retry_session(timeout=timeout)
    response = session.get(
        NRAS_JWKS_URL,
        headers={"Accept": "application/json"},
        timeout=timeout,
    )

    if response.status_code != 200:
        raise ValueError(f"Failed to fetch NRAS JWKS (HTTP {response.status_code})")

    return response.json()
