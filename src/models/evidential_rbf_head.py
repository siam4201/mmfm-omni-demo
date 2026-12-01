"""
evidential_rbf_head.py
----------------------
Deep Evidential RBF / Prototype Head for Multi-Label Evidential Learning.

Models non-linear prototype neighborhood distances to absence (state 0) and
presence (state 1) centroids for each clinical pathology/condition while preserving
full Subjective Logic evidential uncertainty framing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class DeepEvidentialRBFHead(nn.Module):
    """
    Deep Evidential RBF / Prototype Head for Multi-Label Evidential Learning.

    Dual-cluster prototypes per pathology:
      - M_0 absence centroids
      - M_1 presence centroids
      (Default: 4 per state = 8 per class, 56 total across 7 classes).

    Parameters:
        embed_dim: Dimension of latent input embedding (default: 256)
        num_classes: Number of clinical target classes (default: 7)
        num_prototypes_per_state: Number of prototypes per state (default: 4)
        use_proj: Whether to apply shared projection trunk before distance calculation (default: True)
    """
    def __init__(
        self,
        embed_dim: int = 256,
        num_classes: int = 7,
        num_prototypes_per_state: int = 4,
        use_proj: bool = False
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.num_prototypes_per_state = num_prototypes_per_state  # M0 = M1 = 4 -> 8 total per class
        self.use_proj = use_proj

        if use_proj:
            self.shared_proj = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
        else:
            self.shared_proj = nn.Identity()

        # Prototypes parameter shape: [num_classes, 2, num_prototypes_per_state, embed_dim]
        # State index 0: absence centroids, State index 1: presence centroids
        self.prototypes = nn.Parameter(
            torch.randn(num_classes, 2, num_prototypes_per_state, embed_dim) * 0.1
        )

        # Learnable raw bandwidth parameter per class: shape [num_classes]
        # Initialized to -3.9 so that Softplus(-3.9) ~ 0.020, matching the median distance ~50 in R^{256}
        self.raw_gamma = nn.Parameter(torch.ones(num_classes) * -3.9)

        # Learnable non-negative prototype weights: shape [num_classes, 2, num_prototypes_per_state]
        # w = Softplus(raw_w)
        self.raw_w = nn.Parameter(torch.ones(num_classes, 2, num_prototypes_per_state))

    def set_prototypes(self, prototypes: torch.Tensor):
        """
        Directly initialize prototype weights (e.g. after K-means clustering).
        Expected shape: [num_classes, 2, num_prototypes_per_state, embed_dim]
        """
        assert prototypes.shape == self.prototypes.shape, (
            f"Expected prototype shape {self.prototypes.shape}, got {prototypes.shape}"
        )
        with torch.no_grad():
            self.prototypes.copy_(prototypes)

    def forward(self, latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            latent: [B, embed_dim] Shared medical latent representation
        Returns:
            Dict containing:
                - evidence: [B, num_classes, 2] accumulated non-negative evidence e >= 0
                - alpha: [B, num_classes, 2] Dirichlet parameters alpha = e + 1
                - strength: [B, num_classes] Dirichlet precision S_k = sum(alpha_k)
                - probabilities: [B, num_classes] expected probability of presence p_hat_k
                - prob_absent: [B, num_classes] expected probability of absence
                - vacuity: [B, num_classes] epistemic vacuity u_k = 2 / S_k
                - belief_present: [B, num_classes] Subjective Logic belief mass b_1 = e_{k,1} / S_k
                - belief_absent: [B, num_classes] Subjective Logic belief mass b_0 = e_{k,0} / S_k
                - mean_vacuity: [B] average epistemic vacuity across all conditions
                - prototypes: [num_classes, 2, num_prototypes_per_state, embed_dim]
                - gamma: [num_classes] learnable RBF bandwidths
                - weights: [num_classes, 2, num_prototypes_per_state] learnable RBF weights
                - distances: [B, num_classes, 2, num_prototypes_per_state] RBF squared distances
        """
        feat = self.shared_proj(latent)  # [B, embed_dim]

        # Compute strictly positive bandwidth gamma_k = Softplus(raw_gamma_k) + 0.005
        gamma = F.softplus(self.raw_gamma) + 0.005  # [num_classes]

        # Compute non-negative prototype weights w >= 0
        w = F.softplus(self.raw_w)  # [num_classes, 2, num_prototypes_per_state]

        # Calculate Euclidean squared distances between features and prototypes
        # feat: [B, D] -> [B, 1, 1, 1, D]
        # prototypes: [K, 2, M_s, D] -> [1, K, 2, M_s, D]
        feat_exp = feat.unsqueeze(1).unsqueeze(2).unsqueeze(3)  # [B, 1, 1, 1, D]
        proto_exp = self.prototypes.unsqueeze(0)                # [1, K, 2, M_s, D]

        sq_distances = torch.sum((feat_exp - proto_exp) ** 2, dim=-1)  # [B, K, 2, M_s]

        # RBF response kernel: exp(-gamma_k * d^2)
        # gamma: [K] -> [1, K, 1, 1]
        gamma_exp = gamma.view(1, self.num_classes, 1, 1)
        rbf_kernel = torch.exp(-gamma_exp * sq_distances)  # [B, K, 2, M_s]

        # Accumulate evidence per state: e_{k, s} = sum_j (w_{k, s, j} * RBF_{k, s, j})
        # w: [K, 2, M_s] -> [1, K, 2, M_s]
        w_exp = w.unsqueeze(0)
        e_raw = torch.sum(w_exp * rbf_kernel, dim=-1)  # [B, K, 2]

        # Non-negative evidence with upper bound clamp to prevent Dirichlet overflow
        evidence = torch.clamp(e_raw, min=0.0, max=100.0)  # [B, K, 2]
        alpha = evidence + 1.0                              # [B, K, 2]

        strength = torch.sum(alpha, dim=-1)                 # [B, K], S_k in [2.0, 202.0]

        prob_present = torch.clamp(alpha[..., 1] / strength, min=1e-6, max=1.0 - 1e-6)
        prob_absent = torch.clamp(alpha[..., 0] / strength, min=1e-6, max=1.0 - 1e-6)

        vacuity = torch.clamp(2.0 / strength, min=1e-4, max=1.0)  # [B, K], u_k = 2 / S_k
        belief_present = evidence[..., 1] / strength              # [B, K], b_1 = e_{k,1} / S_k
        belief_absent = evidence[..., 0] / strength               # [B, K], b_0 = e_{k,0} / S_k

        mean_vacuity = torch.mean(vacuity, dim=-1)                 # [B]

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
            "prototypes": self.prototypes,
            "gamma": gamma,
            "weights": w,
            "distances": sq_distances
        }


if __name__ == "__main__":
    print("Testing DeepEvidentialRBFHead...")
    head = DeepEvidentialRBFHead(embed_dim=256, num_classes=7, num_prototypes_per_state=4)
    x = torch.randn(16, 256)
    out = head(x)

    # 1. Shape checks
    assert out["evidence"].shape == (16, 7, 2), f"Bad evidence shape: {out['evidence'].shape}"
    assert out["alpha"].shape == (16, 7, 2), f"Bad alpha shape: {out['alpha'].shape}"
    assert out["strength"].shape == (16, 7), f"Bad strength shape: {out['strength'].shape}"
    assert out["probabilities"].shape == (16, 7), f"Bad probabilities shape: {out['probabilities'].shape}"
    assert out["vacuity"].shape == (16, 7), f"Bad vacuity shape: {out['vacuity'].shape}"
    assert out["belief_present"].shape == (16, 7), f"Bad belief_present shape: {out['belief_present'].shape}"
    assert out["belief_absent"].shape == (16, 7), f"Bad belief_absent shape: {out['belief_absent'].shape}"

    # 2. Total prototypes check: 7 classes * 2 states * 4 prototypes = 56 prototypes total
    assert head.prototypes.numel() // 256 == 56, f"Expected 56 total prototypes, got {head.prototypes.numel() // 256}"

    # 3. Bandwidth check gamma = Softplus(raw_gamma) + 0.005 >= 0.005
    assert (out["gamma"] >= 0.005).all(), "Gamma bandwidth must be >= 0.005"

    # 4. Non-negative weights check
    assert (out["weights"] >= 0.0).all(), "Prototype weights must be non-negative"

    # 5. Conservation Law check: b_0 + b_1 + u = 1.0 +/- 1e-6
    sum_mass = out["belief_absent"] + out["belief_present"] + out["vacuity"]
    max_diff = (sum_mass - 1.0).abs().max().item()
    print(f"Max conservation law discrepancy: {max_diff:.8f}")
    assert max_diff < 1e-6, f"Conservation law failed! Max diff: {max_diff}"

    print("All DeepEvidentialRBFHead unit tests passed successfully!")
