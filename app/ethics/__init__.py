"""
Ethics and privacy module for GDPR compliance and responsible AI
"""

from .data_protection import (
    ConsentManager,
    DataProtectionManager,
    DataRetentionManager,
    PIIDetector,
)
from .gdpr_compliance import GDPRComplianceManager, create_gdpr_compliance_interface
from .transparency import (
    BiasEvaluator,
    FairnessDocumentation,
    ModelCardGenerator,
    create_transparency_interface,
)

__all__ = [
    "GDPRComplianceManager",
    "create_gdpr_compliance_interface",
    "PIIDetector",
    "DataRetentionManager",
    "ConsentManager",
    "DataProtectionManager",
    "ModelCardGenerator",
    "BiasEvaluator",
    "FairnessDocumentation",
    "create_transparency_interface",
]
