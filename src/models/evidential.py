"""
evidential.py
-------------
Dirichlet Evidential Deep Learning (EDL) and Subjective Logic for MMFM-Omni.

Features:
  1. DirichletEvidentialHead: Parameterizes predictive distributions over the probability simplex
     via non-negative evidence e = Softplus(W z + b), yielding:
       - Dirichlet parameters alpha = e + 1
       - Dirichlet precision / total strength S = sum(alpha)
       - Expected class probabilities p_hat = alpha / S
       - Epistemic uncertainty (vacuity) u = K / S, with sum(b_k) + u = 1
       - Belief masses b_k = e_k / S
       - Predictive entropy H(p_hat) and Confidence max(p_hat)
  2. EvidentialBayesLoss: Vectorised Expected Bayes Risk (Expected MSE) + Annealed KL Divergence
     penalizing misleading evidence on incorrect classes against the flat Dirichlet prior Dir(1).
  3. Calibrated Clinical Abstention utilities (Vacuity, Confidence, Entropy).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any


class DirichletEvidentialHead(nn.Module):
    """
    Dirichlet Evidential Classification Head.
    Maps shared latent representation z in R^{embed_dim} to non-negative evidence e in R_+^K.
    """
    def __init__(self, embed_dim: int = 256, num_classes: int = 7):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            latent: [B, embed_dim] Shared medical latent representation
        Returns:
            Dict containing:
                - evidence: [B, K] non-negative evidence e >= 0
                - alpha: [B, K] Dirichlet parameters alpha = e + 1
                - strength: [B, 1] Dirichlet precision S = sum(alpha)
                - probabilities: [B, K] expected class probabilities p_hat = alpha / S
                - vacuity: [B, 1] epistemic uncertainty u = K / S in (0, 1]
                - belief: [B, K] Subjective Logic belief masses b = e / S
                - confidence: [B, 1] max_k p_hat_k
                - entropy: [B, 1] predictive Shannon entropy H(p_hat)
        """
        raw_logits = self.classifier(latent) # [B, K]
        
        # Non-negative evidence via natural Softplus (no aggressive artificial clamping)
        evidence = F.softplus(raw_logits) # [B, K] >= 0
        alpha = evidence + 1.0            # [B, K] >= 1
        
        strength = torch.sum(alpha, dim=-1, keepdim=True) # [B, 1], S >= K
        probabilities = alpha / strength                  # [B, K]
        
        # Subjective Logic quantities
        vacuity = float(self.num_classes) / strength      # [B, 1], u in (0, 1]
        belief = evidence / strength                      # [B, K], sum(b) + u = 1.0
        
        confidence, _ = torch.max(probabilities, dim=-1, keepdim=True) # [B, 1]
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=-1, keepdim=True) # [B, 1]
        
        return {
            "evidence": evidence,
            "alpha": alpha,
            "strength": strength,
            "probabilities": probabilities,
            "vacuity": vacuity,
            "belief": belief,
            "confidence": confidence,
            "entropy": entropy,
            "raw_logits": raw_logits
        }


class EvidentialBayesLoss(nn.Module):
    """
    Class-Balanced Evidential Deep Learning Loss (Sensoy et al., NeurIPS 2018 + Cui et al., CVPR 2019):
      L = W(y) * [ L_Bayes + lambda_t * L_KL ]
    
    L_Bayes: Expected Mean Squared Error under the Dirichlet distribution:
      sum_k [ (y_k - p_hat_k)^2 + p_hat_k * (1 - p_hat_k) / (S + 1) ]
      
    L_KL: KL Divergence between target-adjusted Dirichlet Dir(tilde_alpha) and flat prior Dir(1):
      tilde_alpha = y + (1 - y) * alpha (removes evidence from ground truth class)
      Penalizes false / misleading evidence accumulated on incorrect classes.

    Class Balancing:
      Weights the per-sample Bayes risk and KL penalty by inverse class frequencies
      w_c = (N_total / (K * N_c))^beta to prevent majority-class collapse in long-tailed clinical data.
    """
    def __init__(
        self,
        num_classes: int = 7,
        anneal_epochs: int = 5,
        class_weights: Optional[torch.Tensor] = None,
        lambda_kl_max: float = 0.2,
        gamma: float = 1.5
    ):
        super().__init__()
        self.num_classes = num_classes
        self.anneal_epochs = anneal_epochs
        self.lambda_kl_max = lambda_kl_max
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def _kl_dirichlet_uniform(self, tilde_alpha: torch.Tensor) -> torch.Tensor:
        """
        Vectorised KL[ Dir(tilde_alpha) || Dir(1) ] using torch.lgamma and torch.digamma.
        KL = ln( Gamma(tilde_S) / prod_k Gamma(tilde_alpha_k) ) - ln( Gamma(K) )
             + sum_k (tilde_alpha_k - 1) * [ psi(tilde_alpha_k) - psi(tilde_S) ]
        """
        tilde_S = torch.sum(tilde_alpha, dim=-1, keepdim=True) # [B, 1]
        K = float(self.num_classes)
        
        first_term = (
            torch.lgamma(tilde_S)
            - torch.sum(torch.lgamma(tilde_alpha), dim=-1, keepdim=True)
            - torch.lgamma(torch.tensor(K, device=tilde_alpha.device, dtype=tilde_alpha.dtype))
        )
        
        second_term = torch.sum(
            (tilde_alpha - 1.0) * (torch.digamma(tilde_alpha) - torch.digamma(tilde_S)),
            dim=-1,
            keepdim=True
        )
        
        kl = first_term + second_term
        return kl.squeeze(-1) # [B]

    def forward(
        self,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        epoch: float = 0.0
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            alpha: [B, K] Dirichlet parameters alpha = e + 1
            targets: [B] Ground-truth class indices in {0, ..., K-1}
            epoch: Current epoch or fractional progress (for annealing)
        """
        device = alpha.device
        B, K = alpha.shape
        
        # One-hot target labels
        y = F.one_hot(targets, num_classes=K).float().to(device) # [B, K]
        
        S = torch.sum(alpha, dim=-1, keepdim=True) # [B, 1]
        p_hat = alpha / S                         # [B, K]
        
        # 1. Bayes Risk (Expected MSE)
        err_sq = torch.sum((y - p_hat) ** 2, dim=-1) # [B]
        var_term = torch.sum(p_hat * (1.0 - p_hat) / (S + 1.0), dim=-1) # [B]
        loss_bayes = err_sq + var_term # [B]
        
        # Focal modulation on Bayes risk: downweight well-classified easy samples
        if self.gamma > 0:
            p_target = torch.sum(y * p_hat, dim=-1) # [B]
            focal_weight = torch.pow(torch.clamp(1.0 - p_target, min=1e-4), self.gamma) # [B]
            loss_bayes = focal_weight * loss_bayes

        # 2. Target-adjusted Dirichlet parameters for KL regularization
        tilde_alpha = y + (1.0 - y) * alpha # [B, K]
        loss_kl = self._kl_dirichlet_uniform(tilde_alpha) # [B]
        
        # 3. Annealing coefficient scaled by lambda_kl_max
        lambda_t = self.lambda_kl_max * min(1.0, epoch / max(1.0, float(self.anneal_epochs)))
        
        # 4. Class weighting to prevent majority collapse
        if self.class_weights is not None:
            sample_w = self.class_weights[targets].to(device) # [B]
            weighted_bayes = sample_w * loss_bayes
            weighted_kl = sample_w * loss_kl
            total_loss = weighted_bayes + lambda_t * weighted_kl
        else:
            total_loss = loss_bayes + lambda_t * loss_kl
        
        return {
            "loss": total_loss.mean(),
            "loss_bayes": loss_bayes.mean(),
            "loss_kl": loss_kl.mean(),
            "lambda_t": torch.tensor(lambda_t, device=device)
        }


def abstain_by_vacuity(vacuity: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Abstention mask based on epistemic vacuity:
    Returns boolean tensor where True indicates ABSTAIN (defer to clinician).
    """
    return vacuity > threshold


def abstain_by_confidence(confidence: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Abstention mask based on predictive confidence:
    Returns boolean tensor where True indicates ABSTAIN (confidence below threshold).
    """
    return confidence < threshold


def abstain_by_entropy(entropy: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Abstention mask based on predictive Shannon entropy:
    Returns boolean tensor where True indicates ABSTAIN (entropy above threshold).
    """
    return entropy > threshold
