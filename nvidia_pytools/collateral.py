# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Collateral containers for local GPU attestation verification.

"""
Collateral containers for local GPU attestation verification.

These lightweight dataclasses let a caller (e.g. an attestation service with a
shared cache) parse just enough of the evidence to determine which collateral
is required, pre-fetch it from a cache, hand it to the verifier, and persist any
collateral the verifier had to fetch itself.

"""

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class GpuCollateralRefs:
    """
    Identifiers needed to look up collateral before running verification.

    Produced by parsing the evidence envelope + attestation report far enough
    to know which RIMs are required. A caller uses these to fetch collateral
    from its own cache (keyed by the RIM IDs) prior to calling the verifier.
    """

    arch: str
    driver_rim_id: str
    vbios_rim_id: str


@dataclass
class GpuCollateral:
    """
    Pre-fetched (and/or verifier-fetched) collateral for local verification.

    ``rims`` maps a RIM ID to the raw RIM XML bytes. A caller populates this
    with whatever it found in its cache and passes it to the verifier. For any
    entry that is absent, the verifier fetches the RIM from the RIM service and
    stores it back into this same object, so the caller can persist newly
    fetched entries afterward.
    """

    rims: Dict[str, bytes] = field(default_factory=dict)
