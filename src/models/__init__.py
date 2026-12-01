"""
models/__init__.py
------------------
Exposes active MMFM-Omni foundation model architecture and evidential components.
"""

from .mmfm_omni import (
    MMFMOmni,
    BidirectionalMambaBlock,
    CXRDiagnosticHead,
    CTDiagnosticHead,
    MRIDiagnosticHead
)
from .omni_encoders import (
    CXR2DEncoder,
    CT3DEncoder,
    MRI3DEncoder,
    TabularEHREncoder,
    OmniTokenPacker
)
from .mamba_decoder import (
    CausalMambaBlock,
    HybridPromptableMambaDecoder,
    ClinicalConceptVocabulary
)
from .omni_align import ModalityAlignmentProjectors
from .evidential import (
    DirichletEvidentialHead,
    EvidentialBayesLoss,
    abstain_by_vacuity,
    abstain_by_confidence,
    abstain_by_entropy
)
from .evidential_multilabel import MultiLabelBinaryEvidentialHead
from .evidential_rbf_head import DeepEvidentialRBFHead

__all__ = [
    "MMFMOmni",
    "BidirectionalMambaBlock",
    "CXRDiagnosticHead",
    "CTDiagnosticHead",
    "MRIDiagnosticHead",
    "CXR2DEncoder",
    "CT3DEncoder",
    "MRI3DEncoder",
    "TabularEHREncoder",
    "OmniTokenPacker",
    "CausalMambaBlock",
    "HybridPromptableMambaDecoder",
    "ClinicalConceptVocabulary",
    "ModalityAlignmentProjectors",
    "DirichletEvidentialHead",
    "EvidentialBayesLoss",
    "abstain_by_vacuity",
    "abstain_by_confidence",
    "abstain_by_entropy",
    "MultiLabelBinaryEvidentialHead",
    "DeepEvidentialRBFHead",
]
