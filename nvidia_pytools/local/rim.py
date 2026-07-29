# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# RIM (Reference Integrity Manifest) fetch, parse, and signature verification.

"""
RIM service client and TCG SWID XML parser.

Fetches RIMs from NVIDIA's RIM service, parses TCG SWID XML to extract
golden measurements, and verifies XML digital signatures.
"""

import base64
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests
from lxml import etree

from .. import nvidia_logging
from .constants import RIM_ROOT_CERT_PEM, RIM_SERVICE_BASE_URL, RIM_SERVICE_ENDPOINT
from .signature import split_pem_chain

logger = nvidia_logging.get_logger(__name__)

RIM_TIMEOUT_SECONDS = 15

# XML namespaces used in TCG SWID RIMs
NS = {
    "swid": "http://standards.iso.org/iso/19770/-2/2015/schema.xsd",
    "ds": "http://www.w3.org/2000/09/xmldsig#",
    "sha384": "http://www.w3.org/2001/04/xmlenc#sha384",
    "tcg": "https://trustedcomputinggroup.org/resource/tcg-reference-integrity-manifest-rim-information-model/",
}


class RimError(Exception):
    """Raised when RIM fetch or validation fails."""

    pass


@dataclass
class GoldenMeasurement:
    """A single golden measurement from a RIM."""

    index: int  # 0-based (SPDM index - 1)
    name: str
    active: bool
    alternatives: List[bytes]  # List of valid hash values (any match = pass)


@dataclass
class ParsedRim:
    """Parsed Reference Integrity Manifest."""

    rim_id: str
    version: str
    measurements: List[GoldenMeasurement]
    cert_chain_pems: List[str]  # Certs extracted from XML
    raw_xml: bytes
    manufacturer_id: Optional[str] = None
    schema_validated: bool = False


def construct_driver_rim_id(
    arch: str, driver_version: str, chip_info: Optional[str] = None
) -> str:
    """
    Construct the driver RIM ID for fetching from the RIM service.

    Args:
        arch: GPU architecture ("HOPPER" or "BLACKWELL")
        driver_version: Driver version string (e.g. "570.195.03")
        chip_info: Chip type string from opaque data (for Blackwell)

    Returns:
        RIM ID string
    """
    if arch == "HOPPER":
        return f"NV_GPU_DRIVER_GH100_{driver_version}"
    elif arch == "BLACKWELL":
        chip_type = chip_info if chip_info else "GB100"
        return f"NV_GPU_CC_DRIVER_{chip_type}_{driver_version}"
    else:
        return f"NV_GPU_DRIVER_{arch}_{driver_version}"


def construct_vbios_rim_id(
    project: str, project_sku: str, chip_sku: str, vbios_version: str
) -> str:
    """
    Construct the VBIOS RIM ID for fetching from the RIM service.

    Args:
        project: Project ID from opaque data
        project_sku: Project SKU from opaque data
        chip_sku: Chip SKU from opaque data
        vbios_version: VBIOS version (dots will be removed)

    Returns:
        RIM ID string
    """
    vbios_no_dots = vbios_version.replace(".", "").upper()
    return f"NV_GPU_VBIOS_{project}_{project_sku}_{chip_sku}_{vbios_no_dots}"


def fetch_rim(
    rim_id: str,
    base_url: str = RIM_SERVICE_BASE_URL,
    timeout: int = RIM_TIMEOUT_SECONDS,
) -> Tuple[bytes, str]:
    """
    Fetch a RIM from NVIDIA's RIM service.

    Args:
        rim_id: RIM identifier string
        base_url: RIM service base URL
        timeout: HTTP request timeout

    Returns:
        Tuple of (xml_bytes, sha256_from_server)

    Raises:
        RimError: If fetch fails
    """
    url = f"{base_url}{RIM_SERVICE_ENDPOINT}{rim_id}"
    logger.info(f"Fetching RIM: {url}")

    try:
        response = requests.get(
            url,
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
    except requests.exceptions.RequestException as e:
        raise RimError(f"RIM fetch failed for {rim_id}: {e}")

    if response.status_code != 200:
        raise RimError(
            f"RIM service returned HTTP {response.status_code} for {rim_id}: "
            f"{response.text[:200]}"
        )

    try:
        data = response.json()
    except Exception as e:
        raise RimError(f"RIM response is not valid JSON: {e}")

    rim_b64 = data.get("rim")
    if not rim_b64:
        raise RimError(f"RIM response missing 'rim' field for {rim_id}")

    try:
        xml_bytes = base64.b64decode(rim_b64)
    except Exception as e:
        raise RimError(f"Failed to decode RIM base64 for {rim_id}: {e}")

    sha256_hash = data.get("sha256", "")
    return xml_bytes, sha256_hash


def _validate_swid_schema(root: etree._Element, rim_id: str) -> None:
    """
    Structurally validate a TCG SWID RIM document.

    Confirms the document conforms to the expected ISO 19770-2 SWID structure:
    a ``SoftwareIdentity`` root element in the SWID namespace carrying the
    required ``name`` attribute, a ``Meta`` element with ``colloquialVersion``,
    and a ``Payload`` describing the measurements.

    Raises:
        RimError: If the document does not conform to the SWID schema.
    """
    expected_root = f"{{{NS['swid']}}}SoftwareIdentity"
    if root.tag != expected_root:
        raise RimError(
            f"RIM {rim_id}: invalid schema — root element is '{root.tag}', "
            f"expected '{expected_root}'"
        )

    if not root.get("name"):
        raise RimError(
            f"RIM {rim_id}: invalid schema — SoftwareIdentity is missing the "
            f"required 'name' attribute"
        )

    if not root.xpath(".//swid:Meta[@colloquialVersion]", namespaces=NS):
        raise RimError(
            f"RIM {rim_id}: invalid schema — no Meta element with colloquialVersion"
        )

    if not root.xpath(".//swid:Payload", namespaces=NS):
        raise RimError(f"RIM {rim_id}: invalid schema — no Payload element")


def parse_rim_xml(xml_bytes: bytes, rim_id: str) -> ParsedRim:
    """
    Parse a TCG SWID XML RIM document.

    Extracts version, golden measurements, and embedded certificates.

    Args:
        xml_bytes: Raw XML bytes
        rim_id: RIM identifier (for error messages)

    Returns:
        ParsedRim with extracted data

    Raises:
        RimError: If parsing fails
    """
    try:
        root = etree.fromstring(xml_bytes)
    except etree.XMLSyntaxError as e:
        raise RimError(f"Invalid XML in RIM {rim_id}: {e}")

    _validate_swid_schema(root, rim_id)

    # Extract version
    version = _extract_version(root, rim_id)

    # Extract measurements
    measurements = _extract_measurements(root, rim_id)

    # Extract certificates from XML signature
    cert_pems = _extract_certs_from_xml(root)

    # Extract firmware manufacturer ID (oemid)
    manufacturer_id = _extract_manufacturer_id(root)

    return ParsedRim(
        rim_id=rim_id,
        version=version,
        measurements=measurements,
        cert_chain_pems=cert_pems,
        raw_xml=xml_bytes,
        manufacturer_id=manufacturer_id,
        schema_validated=True,
    )


def verify_rim_signature(rim: ParsedRim) -> None:
    """
    Verify the XML digital signature on a RIM document.

    Uses the signing certificate embedded in the XML to verify the signature
    cryptographically. Certificate chain validation against RIM_ROOT_CERT
    should be done separately via certs.validate_cert_chain().

    Args:
        rim: ParsedRim to verify

    Raises:
        RimError: If signature verification fails
    """
    try:
        import signxml
    except ImportError as e:
        raise RimError(
            f"RIM {rim.rim_id} signature verification requires the 'signxml' "
            f"package, which is not installed. Install with: pip install signxml"
        ) from e

    if not rim.cert_chain_pems:
        raise RimError(
            f"RIM {rim.rim_id} has no embedded signing certificate; cannot "
            f"verify the XML signature"
        )

    try:
        root = etree.fromstring(rim.raw_xml)
        signing_cert_pem = rim.cert_chain_pems[0].encode()
        verifier = signxml.XMLVerifier()
        verifier.verify(root, x509_cert=signing_cert_pem)
    except signxml.InvalidSignature as e:
        raise RimError(f"RIM {rim.rim_id} XML signature invalid: {e}")
    except Exception as e:
        raise RimError(f"RIM {rim.rim_id} signature verification error: {e}")

    logger.debug(f"RIM {rim.rim_id} XML signature verified")


def _extract_version(root: etree._Element, rim_id: str) -> str:
    """Extract version from //Meta[@colloquialVersion]."""
    meta_elements = root.xpath(".//swid:Meta[@colloquialVersion]", namespaces=NS)
    if not meta_elements:
        raise RimError(f"RIM {rim_id}: no Meta element with colloquialVersion")
    return meta_elements[0].get("colloquialVersion", "")


def _extract_measurements(root: etree._Element, rim_id: str) -> List[GoldenMeasurement]:
    """Extract golden measurements from //Resource[@type='Measurement']."""
    measurements = []

    resource_elements = root.xpath(
        ".//swid:Resource[@type='Measurement']", namespaces=NS
    )

    for elem in resource_elements:
        active_str = elem.get("active", "True")
        active = active_str.lower() == "true"

        index_str = elem.get("index")
        if index_str is None:
            continue
        index = int(index_str)

        name = elem.get("name", "")
        alternatives_count = int(elem.get("alternatives", "1"))

        alternatives = []
        for i in range(alternatives_count):
            hash_attr = f"{{{NS['sha384']}}}Hash{i}"
            hash_hex = elem.get(hash_attr)
            if hash_hex:
                try:
                    alternatives.append(bytes.fromhex(hash_hex))
                except ValueError:
                    logger.warning(
                        f"RIM {rim_id}: invalid hex in Hash{i} at index {index}"
                    )

        measurements.append(
            GoldenMeasurement(
                index=index,
                name=name,
                active=active,
                alternatives=alternatives,
            )
        )

    return measurements


def _extract_certs_from_xml(root: etree._Element) -> List[str]:
    """Extract X509Certificate PEM strings from the XML signature."""
    cert_pems = []
    cert_elements = root.xpath(".//ds:X509Certificate", namespaces=NS)

    for elem in cert_elements:
        cert_b64 = elem.text
        if cert_b64:
            pem = (
                "-----BEGIN CERTIFICATE-----\n"
                + cert_b64.strip()
                + "\n-----END CERTIFICATE-----"
            )
            cert_pems.append(pem)

    return cert_pems


def _extract_manufacturer_id(root: etree._Element) -> Optional[str]:
    """Extract FirmwareManufacturerId (oemid) from //Meta (TCG namespace)."""
    meta_elements = root.xpath(".//swid:Meta", namespaces=NS)
    for meta in meta_elements:
        mfr = meta.get(f"{{{NS['tcg']}}}FirmwareManufacturerId")
        if mfr:
            return mfr
    return None
