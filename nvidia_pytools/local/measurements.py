# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Measurement comparison engine.

"""
Measurement comparison for local GPU attestation.

Compares runtime measurements from the GPU attestation report against
golden measurements from the driver and VBIOS RIMs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .. import nvidia_logging
from .constants import NVDEC0_DISABLED, NVDEC0_MEASUREMENT_INDEX
from .rim import GoldenMeasurement
from .spdm import DmtfMeasurementBlock

logger = nvidia_logging.get_logger(__name__)


class MeasurementMismatchError(Exception):
    """Raised when measurement comparison fails."""

    pass


@dataclass
class MeasurementResult:
    """Result of measurement comparison."""

    all_match: bool
    total_golden: int
    matched: int
    mismatched_indices: List[int] = field(default_factory=list)
    skipped_indices: List[int] = field(default_factory=list)


def compare_measurements(
    runtime_blocks: List[DmtfMeasurementBlock],
    driver_golden: List[GoldenMeasurement],
    vbios_golden: List[GoldenMeasurement],
    nvdec0_status: Optional[int] = None,
) -> MeasurementResult:
    """
    Compare runtime measurements against golden values from RIMs.

    Args:
        runtime_blocks: Measurement blocks parsed from SPDM response
        driver_golden: Golden measurements from driver RIM
        vbios_golden: Golden measurements from VBIOS RIM
        nvdec0_status: NVDEC0 status byte (0xAA=enabled, 0x55=disabled, None=unknown)

    Returns:
        MeasurementResult with comparison details

    Raises:
        MeasurementMismatchError: If there are index conflicts between RIMs
    """
    # Build runtime measurement map: SPDM index (1-based) → value bytes
    runtime_map: Dict[int, bytes] = {}
    for block in runtime_blocks:
        runtime_map[block.index] = block.value

    # Combine golden measurements and check for conflicts
    all_golden = _merge_golden_measurements(driver_golden, vbios_golden)

    # Check for NVDEC0 skip
    skip_rim_indices: Set[int] = set()
    if nvdec0_status == NVDEC0_DISABLED:
        skip_rim_indices.add(NVDEC0_MEASUREMENT_INDEX)
        logger.debug(
            f"NVDEC0 disabled — skipping RIM measurement index {NVDEC0_MEASUREMENT_INDEX}"
        )

    # Compare
    matched = 0
    mismatched = []
    skipped = []
    total_active = 0

    for golden in all_golden:
        if not golden.active:
            continue

        # RIM index N corresponds to SPDM block index N+1
        rim_index = golden.index
        spdm_index = rim_index + 1

        if rim_index in skip_rim_indices:
            skipped.append(spdm_index)
            continue

        total_active += 1

        # Look up runtime measurement at the SPDM index
        runtime_value = runtime_map.get(spdm_index)
        if runtime_value is None:
            logger.warning(
                f"No runtime measurement at SPDM index {spdm_index} "
                f"(RIM index {rim_index}, name: {golden.name})"
            )
            mismatched.append(spdm_index)
            continue

        # Compare against alternatives (any match = pass)
        if _matches_any_alternative(runtime_value, golden.alternatives):
            matched += 1
        else:
            logger.warning(
                f"Measurement mismatch at index {spdm_index} ({golden.name}): "
                f"runtime={runtime_value.hex()[:32]}..."
            )
            mismatched.append(spdm_index)

    all_match = len(mismatched) == 0
    if all_match:
        logger.debug(
            f"All {matched}/{total_active} measurements match "
            f"(skipped {len(skipped)})"
        )

    return MeasurementResult(
        all_match=all_match,
        total_golden=total_active,
        matched=matched,
        mismatched_indices=mismatched,
        skipped_indices=skipped,
    )


def _merge_golden_measurements(
    driver_golden: List[GoldenMeasurement],
    vbios_golden: List[GoldenMeasurement],
) -> List[GoldenMeasurement]:
    """
    Merge golden measurements from driver and VBIOS RIMs.

    Checks for index conflicts (same index in both = error).

    Returns:
        Combined list of golden measurements

    Raises:
        MeasurementMismatchError: If index conflicts exist
    """
    driver_indices = {m.index for m in driver_golden if m.active}
    vbios_indices = {m.index for m in vbios_golden if m.active}

    conflicts = driver_indices & vbios_indices
    if conflicts:
        raise MeasurementMismatchError(
            f"Index conflicts between driver and VBIOS RIMs: {sorted(conflicts)}"
        )

    return driver_golden + vbios_golden


def _matches_any_alternative(runtime_value: bytes, alternatives: List[bytes]) -> bool:
    """Check if runtime measurement matches any of the golden alternatives."""
    for alt in alternatives:
        if runtime_value == alt:
            return True
    return False
