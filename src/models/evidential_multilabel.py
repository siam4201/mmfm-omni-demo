"""
evidential_multilabel.py
-------------------------
Multi-Label Binary Evidential Deep Learning (EDL) and Subjective Logic for MMFM-Omni.

Features:
  1. MultiLabelBinaryEvidentialHead: Parameterizes 7 independent binary Dirichlet/Beta distributions
     over presence and absence for each clinical condition k in {0, ..., 6}:
       - Evidence for absence: e_{k, 0} = Softplus(W_{k, 0} z + b_{k, 0})
       - Evidence for presence: e_{k, 1} = Softplus(W_{k, 1} z + b_{k, 1})
       - Dirichlet parameters: alpha_{k} = [e_{k, 0} + 1, e_{k, 1} + 1]
       - Dirichlet precision / total strength: S_k = alpha_{k, 0} + alpha_{k, 1}
       - Expected probability of presence: p_hat_k = alpha_{k, 1} / S_k
       - Disease-specific epistemic uncertainty (vacuity): u_k = 2 / S_k in (0, 1]
       - Belief in absence: b_{k, 0} = e_{k, 0} / S_k
       - Belief in presence: b_{k, 1} = e_{k, 1} / S_k
       - Conservation law: b_{k, 0} + b_{k, 1} + u_k == 1.0 (Subjective Logic identity)
       
  2. MultiLabelEvidentialLoss: Vectorized Binary Expected Bayes Risk (Expected MSE) +
     Target-adjusted Annealed KL Divergence penalizing misleading evidence on incorrect states
     against the flat prior Beta(1, 1). Includes positive class balancing per condition.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any, List


class MultiLabelBinaryEvidentialHead(nn.Module):
    """
    Multi-Label Binary Dirichlet Evidential Head.
    Maps shared latent representation z in R^{embed_dim} to 7 independent binary evidential distributions:
      alpha in R^{B, num_classes, 2}
    """
    def __init__(self, embed_dim: int = 256, num_classes: int = 7):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
        # Shared projection trunk for evidential representation
        self.shared_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # 7 independent binary linear classifiers: each outputs 2 raw logits [logit_absent, logit_present]
        # Total output: [B, num_classes * 2]
        self.classifiers = nn.Linear(embed_dim, num_classes * 2)

    def forward(self, latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            latent: [B, embed_dim] Shared medical latent representation
        Returns:
            Dict containing:
                - evidence: [B, num_classes, 2] non-negative evidence e >= 0
                - alpha: [B, num_classes, 2] Dirichlet parameters alpha = e + 1
                - strength: [B, num_classes] Dirichlet precision S_k = sum(alpha_k)
                - probabilities: [B, num_classes] expected probability of presence p_hat_k
                - vacuity: [B, num_classes] disease-specific epistemic uncertainty u_k in (0, 1]
                - belief_present: [B, num_classes] Subjective Logic belief mass for presence
                - belief_absent: [B, num_classes] Subjective Logic belief mass for absence
                - mean_vacuity: [B] average epistemic vacuity across all conditions
        """
        feat = self.shared_proj(latent) # [B, embed_dim]
        raw_logits = self.classifiers(feat) # [B, num_classes * 2]
        raw_logits = raw_logits.view(-1, self.num_classes, 2) # [B, num_classes, 2]
        
        # Non-negative evidence via natural Softplus with upper bound to prevent Dirichlet overflow
        evidence = torch.clamp(F.softplus(raw_logits), min=0.0, max=100.0) # [B, num_classes, 2] >= 0
        alpha = evidence + 1.0            # [B, num_classes, 2] >= 1.0
        
        strength = torch.sum(alpha, dim=-1) # [B, num_classes], S_k in [2.0, 202.0]
        
        # Probability of presence is alpha_{k, 1} / S_k
        prob_present = torch.clamp(alpha[..., 1] / strength, min=1e-6, max=1.0 - 1e-6) # [B, num_classes]
        prob_absent = torch.clamp(alpha[..., 0] / strength, min=1e-6, max=1.0 - 1e-6)  # [B, num_classes]
        
        # Subjective Logic quantities
        vacuity = torch.clamp(2.0 / strength, min=1e-4, max=1.0) # [B, num_classes], u_k in (0, 1]
        belief_present = evidence[..., 1] / strength # [B, num_classes]
        belief_absent = evidence[..., 0] / strength  # [B, num_classes]
        
        mean_vacuity = torch.mean(vacuity, dim=-1) # [B]
        
        return {
            "evidence": evidence,
            "alpha": alpha,
            "strength": strength,
            "probabilities": prob_present,
            "prob_absent": prob_absent,
            "vacuity": vacuity,
            "belief_present": belief_present,
            "belief_absent": belief_absent,
            "mean_vacuity": mean_vacuity,
            "raw_logits": raw_logits
        }


class MultiLabelEvidentialLoss(nn.Module):
    """
    Multi-Label Binary Evidential Bayes Risk + KL Regularization Loss with Focal Modulation.
    
    For each clinical condition k:
      pt_k       = y_k * p_hat_k + (1 - y_k) * (1 - p_hat_k)   [effective probability of the true class]
      focal_k    = (1 - pt_k) ^ focal_gamma                      [down-weights easy examples]
      L_Bayes,k  = focal_k * [ (y_k - p_hat_k)^2 + p_hat_k * (1 - p_hat_k) / (S_k + 1) ]
      L_KL,k     = KL[ Beta(tilde_alpha_k) || Beta(1, 1) ]
      
    Total Loss:
      L = sum_k w_k * [ L_Bayes,k + lambda_t * L_KL,k ]

    focal_gamma=0.0 recovers the original un-modulated loss.
    focal_gamma=1.5 is the recommended clinical default (conservative vs. RetinaNet's 2.0).
    """
    def __init__(
        self,
        num_classes: int = 7,
        anneal_epochs: int = 5,
        pos_weights: Optional[torch.Tensor] = None,
        lambda_kl_max: float = 0.2,
        focal_gamma: float = 1.5
    ):
        super().__init__()
        self.num_classes = num_classes
        self.anneal_epochs = anneal_epochs
        self.lambda_kl_max = lambda_kl_max
        self.focal_gamma = focal_gamma
        if pos_weights is not None:
            self.register_buffer("pos_weights", pos_weights.float())
        else:
            self.pos_weights = None

    def _kl_beta_uniform(self, tilde_alpha: torch.Tensor) -> torch.Tensor:
        """
        Vectorised KL[ Beta(tilde_alpha_0, tilde_alpha_1) || Beta(1, 1) ]
        Guaranteed numerical stability in float32 with bounded inputs.
        """
        tilde_alpha = torch.clamp(tilde_alpha.float(), min=1.0, max=250.0)
        tilde_S = torch.sum(tilde_alpha, dim=-1, keepdim=True) # [B, num_classes, 1]
        
        first_term = (
            torch.lgamma(tilde_S)
            - torch.sum(torch.lgamma(tilde_alpha), dim=-1, keepdim=True)
            - torch.lgamma(torch.tensor(2.0, device=tilde_alpha.device, dtype=torch.float32))
        )
        
        second_term = torch.sum(
            (tilde_alpha - 1.0) * (torch.digamma(tilde_alpha) - torch.digamma(tilde_S)),
            dim=-1,
            keepdim=True
        )
        
        kl = first_term + second_term
        kl = torch.clamp(kl, min=0.0, max=100.0)
        return kl.squeeze(-1) # [B, num_classes]

    def forward(
        self,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        epoch: float = 0.0
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            alpha: [B, num_classes, 2] Dirichlet parameters
            targets: [B, num_classes] Binary ground-truth in {0, 1}
            epoch: Current epoch or fractional progress
        """
        device = alpha.device
        alpha = torch.clamp(alpha.float(), min=1.0, max=250.0)
        y = targets.float() # [B, num_classes]
        
        S = torch.sum(alpha, dim=-1) # [B, num_classes]
        p_hat = torch.clamp(alpha[..., 1] / S, min=1e-6, max=1.0 - 1e-6) # [B, num_classes]
        
        # 1. Binary Bayes Risk (Expected MSE)
        err_sq = (y - p_hat) ** 2 # [B, num_classes]
        var_term = p_hat * (1.0 - p_hat) / (S + 1.0) # [B, num_classes]
        loss_bayes = err_sq + var_term # [B, num_classes]

        # 1a. Focal modulation: down-weight easy examples, focus on hard positives
        # pt_k = effective probability of the true class label at each position
        # For positives (y=1): pt = p_hat; for negatives (y=0): pt = 1 - p_hat
        if self.focal_gamma > 0.0:
            pt = torch.clamp(y * p_hat + (1.0 - y) * (1.0 - p_hat), min=0.0, max=1.0) # [B, num_classes]
            # Strict clamping prevents (-eps).pow(gamma) complex/NaN breakdown
            focal_weight = torch.clamp(1.0 - pt, min=0.0, max=1.0).pow(self.focal_gamma) # [B, num_classes]
            loss_bayes = focal_weight * loss_bayes

        # 2. Target-adjusted Dirichlet parameters for KL regularization
        # y_binary in [B, num_classes, 2]: [1 - y, y]
        y_two_hot = torch.stack([1.0 - y, y], dim=-1) # [B, num_classes, 2]
        tilde_alpha = y_two_hot + (1.0 - y_two_hot) * alpha # [B, num_classes, 2]
        loss_kl = self._kl_beta_uniform(tilde_alpha) # [B, num_classes]
        
        # 3. Annealing coefficient
        lambda_t = self.lambda_kl_max * min(1.0, epoch / max(1.0, float(self.anneal_epochs)))
        
        # 4. Positive class weighting (to balance rare positive conditions)
        if self.pos_weights is not None:
            # Positive samples receive weight pos_weights, negatives receive 1.0
            sample_w = y * (self.pos_weights - 1.0) + 1.0 # [B, num_classes]
            weighted_bayes = sample_w * loss_bayes
            weighted_kl = sample_w * loss_kl
            total_loss_per_class = weighted_bayes + lambda_t * weighted_kl
        else:
            total_loss_per_class = loss_bayes + lambda_t * loss_kl
            
        total_loss = total_loss_per_class.mean()
        
        return {
            "loss": total_loss,
            "loss_bayes": loss_bayes.mean(),
            "loss_kl": loss_kl.mean(),
            "lambda_t": torch.tensor(lambda_t, device=device)
        }
