# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Policy validation framework for NVIDIA GPU attestation claims.

"""
Policy validation for NVIDIA GPU attestation.

This module provides a policy framework for validating GPU attestation claims
returned by NRAS against configurable security requirements.
"""

import json
from typing import Any, Dict, Optional

from . import nvidia_logging
from .claims import GpuClaims

logger = nvidia_logging.get_logger(__name__)


class PolicyValidationError(Exception):
    """Exception raised when policy validation fails."""

    pass


class AttestationPolicy:
    """
    AttestationPolicy - Validates GPU attestation claims against security policies.

    This class loads and validates GPU attestation claims against predefined
    security policies specified in JSON format.
    """

    def __init__(
        self,
        policy_data: Optional[Dict[str, Any]] = None,
        policy_file: Optional[str] = None,
    ):
        """
        Initialize AttestationPolicy from JSON data or file.

        Args:
            policy_data: Dictionary containing policy rules
            policy_file: Path to JSON file containing policy rules

        Raises:
            ValueError: If neither policy_data nor policy_file is provided
            FileNotFoundError: If policy_file doesn't exist
            json.JSONDecodeError: If policy file contains invalid JSON
        """
        if policy_data is not None:
            self.policy = policy_data
        elif policy_file is not None:
            self.policy = self._load_policy_file(policy_file)
        else:
            raise ValueError("Either policy_data or policy_file must be provided")

        self._validate_policy_structure()

    def _load_policy_file(self, policy_file: str) -> Dict[str, Any]:
        """Load policy from JSON file."""
        try:
            with open(policy_file, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Policy file not found: {policy_file}")

    def _validate_policy_structure(self) -> None:
        """Validate that the policy has the expected structure."""
        if "authorization-rules" not in self.policy:
            raise ValueError("Policy missing required section: authorization-rules")

    def validate_claims(self, claims: GpuClaims) -> bool:
        """
        Validate GPU attestation claims against the policy.

        The policy format follows the NVIDIA policy structure:
        {
            "version": "4.0",
            "authorization-rules": {
                "type": "JWT",
                "overall-claims": { ... },
                "detached-claims": { ... }
            }
        }

        For each claim in the policy, the actual claim value must match exactly.
        For nested dict claims (e.g. cert-chain), each sub-field must match.

        Args:
            claims: GpuClaims dataclass from NRAS response

        Returns:
            True if claims pass all policy checks

        Raises:
            PolicyValidationError: If any policy check fails
        """
        policy_version = self.policy.get("version", "unknown")
        logger.info(f"Validating GPU claims against policy (version {policy_version})")

        auth_rules = self.policy.get("authorization-rules", {})

        # Validate overall claims
        overall_rules = auth_rules.get("overall-claims", {})
        if overall_rules:
            self._validate_overall_claims(claims, overall_rules)

        # Validate detached (per-GPU) claims
        detached_rules = auth_rules.get("detached-claims", {})
        if detached_rules:
            self._validate_detached_claims(claims, detached_rules)

        return True

    def _validate_overall_claims(
        self, claims: GpuClaims, rules: Dict[str, Any]
    ) -> None:
        """Validate overall claims from the NRAS response."""
        self._validate_claim_set(claims.raw_overall_claims, rules, "Overall")

    def _validate_detached_claims(
        self, claims: GpuClaims, rules: Dict[str, Any]
    ) -> None:
        """Validate per-GPU detached claims against policy rules."""
        self._validate_claim_set(claims.raw_claims, rules, "Detached")

    def _validate_claim_set(
        self, actual_claims: Dict[str, Any], rules: Dict[str, Any], label: str
    ) -> None:
        """Validate a set of claims against policy rules."""
        for claim_name, expected in rules.items():
            actual = actual_claims.get(claim_name)

            if isinstance(expected, dict):
                if not isinstance(actual, dict):
                    raise PolicyValidationError(
                        f"{label} claim '{claim_name}': "
                        f"expected dict, got {type(actual).__name__}"
                    )
                for sub_key, sub_expected in expected.items():
                    sub_actual = actual.get(sub_key)
                    if sub_actual != sub_expected:
                        raise PolicyValidationError(
                            f"{label} claim '{claim_name}.{sub_key}': "
                            f"expected {sub_expected!r}, got {sub_actual!r}"
                        )
            else:
                if actual != expected:
                    raise PolicyValidationError(
                        f"{label} claim '{claim_name}': "
                        f"expected {expected!r}, got {actual!r}"
                    )

            nvidia_logging.log_verification_step(
                f"{label} - {claim_name}", "PASS", f"{actual!r}", log=logger
            )

    def get_policy_summary(self) -> str:
        """Get a human-readable summary of the policy."""
        version = self.policy.get("version", "unknown")
        auth_rules = self.policy.get("authorization-rules", {})
        rule_type = auth_rules.get("type", "unknown")
        num_overall = len(auth_rules.get("overall-claims", {}))
        num_detached = len(auth_rules.get("detached-claims", {}))
        return (
            f"Policy v{version} (type={rule_type}, "
            f"{num_overall} overall rules, {num_detached} detached rules)"
        )


def validate_gpu_with_policy(
    claims: GpuClaims,
    policy_data: Optional[Dict[str, Any]] = None,
    policy_file: Optional[str] = None,
) -> bool:
    """
    Convenience function to validate GPU claims against a policy.

    Args:
        claims: GpuClaims from NRAS response
        policy_data: Policy dict (or use policy_file)
        policy_file: Path to policy JSON file

    Returns:
        True if validation passes

    Raises:
        PolicyValidationError: If validation fails
    """
    policy = AttestationPolicy(policy_data=policy_data, policy_file=policy_file)
    return policy.validate_claims(claims)
