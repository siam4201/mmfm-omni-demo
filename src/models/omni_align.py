"""
omni_align.py
-------------
Task 6.2 (Omni-SSM-Align): Multimodal Clinical Language Alignment Engine.

Components:
  1. FrozenPubMedBERTTextEncoder:
     - Frozen medical text encoder (microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract)
     - Trainable projection head P_text: [768 -> embed_dim] with LayerNorm and L2 normalization.
     - Fast zero-shot prompt caching matrix: W_text in R^{C x d_align}.
  2. ModalityAlignmentProjectors:
     - Dedicated modality-specific projectors: P_cxr, P_ct, P_mri, P_ehr, P_shared
     - Maps heterogeneous modality representations to the shared d_align unit hypersphere.
  3. MultimodalInfoNCELoss:
     - Bidirectional asymmetric contrastive loss with learnable temperature parameter tau.
  4. OmniZeroShotClassifier:
     - Clinically grounded prompt library and zero-shot cosine similarity classification.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union


class FrozenPubMedBERTTextEncoder(nn.Module):
    """
    Frozen PubMedBERT Clinical Text Encoder with Trainable Projection Head.
    Parameters of the underlying BERT are strictly frozen (requires_grad=False).
    Only the projection head P_text is optimized during contrastive alignment.
    """
    def __init__(
        self,
        model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        embed_dim: int = 256,
        max_length: int = 128
    ):
        super().__init__()
        self.model_name = model_name
        self.embed_dim = embed_dim
        self.max_length = max_length

        from transformers import AutoTokenizer, AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)

        # Strictly freeze all PubMedBERT parameters
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert.eval()

        # Trainable Text Projection Head P_text
        self.p_text = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep underlying BERT strictly in eval mode regardless of module training state
        self.bert.eval()
        return self

    def forward(self, texts: List[str], device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Encodes a batch of clinical text strings into normalized alignment vectors.
        Returns: [B, embed_dim] on unit hypersphere.
        """
        if device is None:
            device = next(self.p_text.parameters()).device

        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = self.bert(**tokens)
            cls_rep = outputs.last_hidden_state[:, 0, :].detach() # [B, 768] clean leaf

        # Pass through trainable projection head P_text
        z_text = self.p_text(cls_rep)
        z_text = F.normalize(z_text, p=2, dim=-1)
        return z_text

    def get_cached_prompt_embeddings(self, prompts: List[str], device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Pre-computes and caches prompt representations for instant zero-shot matching.
        Returns: [C, embed_dim] normalized tensor.
        """
        self.eval()
        with torch.no_grad():
            w_text = self.forward(prompts, device=device)
        return w_text


class ModalityAlignmentProjectors(nn.Module):
    """
    Modality-Specific Alignment Projectors.
    Maps distinct modality statistics (2D radiograph, 3D CT volume, 3D MRI, Tabular EHR, Mamba shared latent)
    into the shared d_align semantic space on the unit hypersphere.
    """
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim

        # Dedicated projectors for each modality stream
        self.p_cxr = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )
        self.p_ct = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )
        self.p_mri = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )
        self.p_ehr = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )
        self.p_shared = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, modality: str, latent: torch.Tensor) -> torch.Tensor:
        """
        Projects latent [B, embed_dim] to normalized alignment space [B, embed_dim].
        """
        mod = modality.lower()
        if mod == "cxr":
            z = self.p_cxr(latent)
        elif mod == "ct":
            z = self.p_ct(latent)
        elif mod == "mri":
            z = self.p_mri(latent)
        elif mod in ["ehr", "vitals", "labs"]:
            z = self.p_ehr(latent)
        else:
            z = self.p_shared(latent)

        return F.normalize(z, p=2, dim=-1)


class MultimodalInfoNCELoss(nn.Module):
    """
    Asymmetric Multimodal InfoNCE Contrastive Loss.
    Optimizes bidirectional agreement between modality representations z_modal and clinical language z_text:
      L_InfoNCE = 0.5 * (L_{m -> t} + L_{t -> m})
    Includes learnable temperature parameter tau, clamped for numerical stability.
    """
    def __init__(self, init_tau: float = 0.07, min_tau: float = 0.01, max_tau: float = 1.0):
        super().__init__()
        self.min_log_tau = math.log(min_tau)
        self.max_log_tau = math.log(max_tau)
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau), dtype=torch.float32))

    @property
    def tau(self) -> torch.Tensor:
        clamped_log_tau = torch.clamp(self.log_tau, self.min_log_tau, self.max_log_tau)
        return torch.exp(clamped_log_tau)

    def forward(
        self,
        z_modal: torch.Tensor,
        z_text: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        z_modal: [B, d] normalized vectors
        z_text:  [B, d] normalized vectors
        valid_mask: [B] boolean mask of samples with valid paired text
        """
        if valid_mask is not None:
            if not valid_mask.any():
                return torch.tensor(0.0, device=z_modal.device, requires_grad=True)
            z_modal = z_modal[valid_mask]
            z_text = z_text[valid_mask]

        B = z_modal.shape[0]
        if B <= 1:
            return torch.tensor(0.0, device=z_modal.device, requires_grad=True)

        temperature = self.tau
        # Cosine similarity matrix: [B, B]
        sim_matrix = torch.matmul(z_modal, z_text.T) / temperature

        # Targets: diagonal index [0, 1, ..., B-1]
        targets = torch.arange(B, device=z_modal.device)

        # Asymmetric cross-entropy
        loss_m2t = F.cross_entropy(sim_matrix, targets)
        loss_t2m = F.cross_entropy(sim_matrix.T, targets)

        return 0.5 * (loss_m2t + loss_t2m)


class VICRegRegularizer(nn.Module):
    """
    Variance-Covariance Regularizer (VICReg principle) to prevent dimensional collapse.
    - Variance Loss: penalizes representation variance along each dimension falling below gamma=1.0.
    - Covariance Loss: penalizes off-diagonal cross-feature correlations, forcing effective rank expansion.
    """
    def __init__(self, gamma: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def variance_loss(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, D]
        std = torch.sqrt(torch.var(z, dim=0) + self.eps)
        return torch.mean(F.relu(self.gamma - std))

    def covariance_loss(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, D]
        B, D = z.shape
        if B <= 1:
            return torch.tensor(0.0, device=z.device)
        z_centered = z - torch.mean(z, dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / (B - 1) # [D, D]
        eye = torch.eye(D, device=z.device)
        cov_off_diag = cov * (1.0 - eye)
        return (cov_off_diag ** 2).sum() / D

    def forward(self, z_modal: torch.Tensor, z_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        var_loss = self.variance_loss(z_modal) + self.variance_loss(z_text)
        cov_loss = self.covariance_loss(z_modal) + self.covariance_loss(z_text)
        return var_loss, cov_loss


class CenteredTextProjector(nn.Module):
    """
    Online Text Centering & Anisotropy Removal Projector.
    Computes/tracks online running centroid mu_text and de-biases text embeddings:
      z_centered = (z - mu) / ||z - mu||_2
    Eliminates PubMedBERT's narrow-cone representation anisotropy.
    """
    def __init__(self, embed_dim: int = 256, momentum: float = 0.9):
        super().__init__()
        self.embed_dim = embed_dim
        self.momentum = momentum
        self.register_buffer("running_mean", torch.zeros(embed_dim))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, z_text: torch.Tensor) -> torch.Tensor:
        # z_text: [B, D] (normalized text embedding from P_text)
        if self.training:
            with torch.no_grad():
                batch_mean = torch.mean(z_text.detach(), dim=0)
                if not self.initialized:
                    self.running_mean.copy_(batch_mean)
                    self.initialized.fill_(True)
                else:
                    self.running_mean.mul_(self.momentum).add_(batch_mean, alpha=1.0 - self.momentum)

        # Center and re-normalize onto unit hypersphere
        centered = z_text - self.running_mean.unsqueeze(0).detach()
        return F.normalize(centered, p=2, dim=-1)


class RadiologyTextAdapter(nn.Module):
    """
    Residual Bottleneck Radiology Domain Adapter for PubMedBERT.
    Injects a trainable lightweight bottleneck between frozen BERT and the projection head:
      h_adapted = h_bert + W_up(GELU(W_down(h_bert)))
    Adapts general scientific abstract representations to clinical radiology vocabulary.
    """
    def __init__(self, in_features: int = 768, bottleneck_dim: int = 128, embed_dim: int = 256):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(in_features, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, in_features)
        )
        self.p_text = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

    def forward(self, cls_rep: torch.Tensor) -> torch.Tensor:
        h_adapted = cls_rep + self.adapter(cls_rep)
        z_text = self.p_text(h_adapted)
        return F.normalize(z_text, p=2, dim=-1)


class OmniZeroShotClassifier:
    """
    Zero-Shot Concept Evaluation Engine.
    Matches normalized modality representations against pre-cached or live clinical prompt embeddings.
    """
    PROMPTS = {
        "CT_NODULE": [
            "A 3D computed tomography scan of the chest showing a benign pulmonary nodule with regular borders and calcification.",
            "A 3D computed tomography scan of the chest showing a malignant pulmonary nodule with suspicious irregular spiculated margins."
        ],
        "CXR_7CLASS": [
            "A chest radiograph showing clear lungs and normal cardiac contour without acute cardiopulmonary abnormalities.",
            "A chest radiograph showing pneumonia with focal airspace consolidation and pulmonary infiltrate.",
            "A chest radiograph showing cardiomegaly with marked enlargement of the cardiac silhouette.",
            "A chest radiograph showing pleural effusion with blunting of the costophrenic angle and fluid accumulation.",
            "A chest radiograph showing pulmonary infiltration with streaky interstitial opacities.",
            "A chest radiograph showing atelectasis with lung volume loss and linear basilar collapse.",
            "A chest radiograph showing pneumothorax with visible pleural line and absence of lung markings."
        ],
        "CT_ORGAN_11": [
            "A 3D computed tomography volumetric scan of the liver.",
            "A 3D computed tomography volumetric scan of the right kidney.",
            "A 3D computed tomography volumetric scan of the left kidney.",
            "A 3D computed tomography volumetric scan of the right femur.",
            "A 3D computed tomography volumetric scan of the left femur.",
            "A 3D computed tomography volumetric scan of the urinary bladder.",
            "A 3D computed tomography volumetric scan of the heart and pericardium.",
            "A 3D computed tomography volumetric scan of the right lung.",
            "A 3D computed tomography volumetric scan of the left lung.",
            "A 3D computed tomography volumetric scan of the spleen.",
            "A 3D computed tomography volumetric scan of the pancreas."
        ],
        "EHR_TRIAGE": [
            "Patient vital signs and laboratory panel within stable normal physiological limits.",
            "Patient vital signs and laboratory panel showing marked physiological instability with tachycardia, hypoxemia, and acute metabolic elevation."
        ]
    }

    CLASS_NAMES = {
        "CT_NODULE": ["Benign Nodule", "Malignant Nodule"],
        "CXR_7CLASS": ["Normal", "Pneumonia", "Cardiomegaly", "Pleural Effusion", "Infiltration", "Atelectasis", "Pneumothorax"],
        "CT_ORGAN_11": ["Liver", "Kidney-Right", "Kidney-Left", "Femur-Right", "Femur-Left", "Bladder", "Heart", "Lung-Right", "Lung-Left", "Spleen", "Pancreas"],
        "EHR_TRIAGE": ["Physiologically Stable", "Acute Instability"]
    }

    def __init__(self, text_encoder: FrozenPubMedBERTTextEncoder, device: Optional[torch.device] = None):
        self.text_encoder = text_encoder
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cached_prompts: Dict[str, torch.Tensor] = {}
        self._precompute_all_prompts()

    def _precompute_all_prompts(self):
        """Precomputes and caches prompt matrices W_text to eliminate text inference latency."""
        for task, prompt_list in self.PROMPTS.items():
            w_text = self.text_encoder.get_cached_prompt_embeddings(prompt_list, device=self.device)
            self.cached_prompts[task] = w_text

    def classify_with_cached(
        self,
        task: str,
        z_modal: torch.Tensor,
        temperature: float = 0.07
    ) -> Dict[str, Union[torch.Tensor, List[str]]]:
        """
        Executes zero-shot classification via dot product with cached prompt matrix.
        z_modal: [B, embed_dim] normalized tensor
        Returns: logits, probs, and class names
        """
        w_text = self.cached_prompts[task] # [C, embed_dim]
        logits = torch.matmul(z_modal, w_text.T) / temperature # [B, C]
        probs = F.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probs": probs,
            "class_names": self.CLASS_NAMES[task]
        }

    def classify_custom(
        self,
        custom_prompts: List[str],
        z_modal: torch.Tensor,
        temperature: float = 0.07
    ) -> Dict[str, torch.Tensor]:
        """Classifies against arbitrary user-provided clinical text prompts."""
        w_text = self.text_encoder.forward(custom_prompts, device=z_modal.device)
        logits = torch.matmul(z_modal, w_text.T) / temperature
        probs = F.softmax(logits, dim=-1)
        return {"logits": logits, "probs": probs}
