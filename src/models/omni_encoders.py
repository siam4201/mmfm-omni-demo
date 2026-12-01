"""
omni_encoders.py
----------------
Modular Encoders and Dynamic Token Packer for Any-Modality Medical Foundation Model.

Components:
  1. CXR2DEncoder: 2D Radiograph patch tokenization (DenseNet / Conv projection) -> [B, N_cxr, d]
  2. CT3DEncoder: 3D Volumetric CT tubelet downsampling -> [B, N_ct, d] (compressed ~64-128 tokens)
  3. MRI3DEncoder: 3D Multi-sequence MRI tubelet downsampling -> [B, N_mri, d]
  4. TabularEHREncoder: Feature tokenizer for Vitals & Labs -> [B, N_ehr, d]
  5. OmniTokenPacker: Dynamic sequence assembler with Modality Type Embeddings and Modality Dropout (DropMod)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any


class CXR2DEncoder(nn.Module):
    """
    2D Chest Radiograph Feature Extractor & Patch Tokenizer.
    Projects 2D images [B, 3, H, W] to [B, N_cxr, embed_dim].
    """
    def __init__(self, in_channels: int = 3, embed_dim: int = 256, patch_size: int = 16, out_grid_size: int = 7):
        super().__init__()
        self.embed_dim = embed_dim
        self.out_grid_size = out_grid_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d((out_grid_size, out_grid_size))
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        # Learnable 2D Spatial Positional Embeddings for anatomical orientation (apical vs basal/diaphragm)
        self.pos_embed_2d = nn.Parameter(torch.zeros(1, out_grid_size * out_grid_size, embed_dim))
        # Learnable View-Conditioning Embeddings: 0=Unknown/Lateral, 1=AP (Supine/Portable ICU), 2=PA (Erect Ambulatory)
        self.view_embed = nn.Embedding(3, embed_dim)
        nn.init.zeros_(self.view_embed.weight) # zero-init guarantees exact identity at initialization

    def forward(self, x: torch.Tensor, view_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, 3, H, W]
        feat = self.conv(x) # [B, embed_dim, out_grid_size, out_grid_size]
        B, C, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2) # [B, H*W, embed_dim]
        tokens = self.proj(tokens)
        
        # Add 2D spatial positional embedding
        if tokens.shape[1] == self.pos_embed_2d.shape[1]:
            tokens = tokens + self.pos_embed_2d
        else:
            # Dynamically interpolate positional embeddings if input grid differs from initialized grid
            orig_grid = int(math.isqrt(self.pos_embed_2d.shape[1]))
            pos = self.pos_embed_2d.transpose(1, 2).reshape(1, self.embed_dim, orig_grid, orig_grid)
            pos_interp = F.interpolate(pos, size=(H, W), mode="bilinear", align_corners=False)
            tokens = tokens + pos_interp.flatten(2).transpose(1, 2)
            
        # Add view-conditioning embedding if provided (broadcast [B, 1, D] -> [B, N, D])
        if view_idx is not None:
            v_emb = self.view_embed(view_idx).unsqueeze(1)
            tokens = tokens + v_emb
            
        return tokens


class Factorized3DRoPE(nn.Module):
    """
    Factorized 3D Rotary Position Embedding (3D-RoPE) for Volumetric CT & MRI.
    Decomposes the feature dimension D into 3 orthogonal physical spatial subspaces (D_z, D_y, D_x)
    and rotates feature pairs by continuous physical millimeter coordinates:
      z = d * spacing_z (axial slice position in mm)
      y = h * spacing_y (coronal position in mm)
      x = w * spacing_x (sagittal position in mm)
    Guarantees that token inner products naturally decay according to continuous Euclidean distance in 3D.
    """
    def __init__(self, embed_dim: int = 256, base: float = 10000.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.dim_z = 84
        self.dim_y = 86
        self.dim_x = 86
        assert self.dim_z + self.dim_y + self.dim_x == embed_dim, "Coordinate subspace dimensions must sum to embed_dim"

        # Inverse frequency bands for each physical axis
        self.register_buffer("inv_freq_z", 1.0 / (base ** (torch.arange(0, self.dim_z, 2).float() / self.dim_z)))
        self.register_buffer("inv_freq_y", 1.0 / (base ** (torch.arange(0, self.dim_y, 2).float() / self.dim_y)))
        self.register_buffer("inv_freq_x", 1.0 / (base ** (torch.arange(0, self.dim_x, 2).float() / self.dim_x)))

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def _apply_rope_1d(self, x_axis: torch.Tensor, pos_axis: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        # pos_axis: [B, N] in mm
        # inv_freq: [D_c / 2]
        angles = pos_axis.unsqueeze(-1) * inv_freq.to(x_axis.device) # [B, N, D_c / 2]
        cos = torch.repeat_interleave(torch.cos(angles), 2, dim=-1)   # [B, N, D_c]
        sin = torch.repeat_interleave(torch.sin(angles), 2, dim=-1)   # [B, N, D_c]
        return (x_axis * cos) + (self._rotate_half(x_axis) * sin)

    def forward(
        self,
        tokens: torch.Tensor,
        grid_size: Tuple[int, int, int] = (4, 4, 4),
        spacings: Optional[Tuple[float, float, float]] = None
    ) -> torch.Tensor:
        # tokens: [B, N, D]
        B, N, D = tokens.shape
        D_g, H_g, W_g = grid_size
        assert D_g * H_g * W_g == N, f"Grid size {grid_size} does not match token count {N}"

        s_z, s_y, s_x = spacings if spacings is not None else (2.5, 1.0, 1.0)
        device = tokens.device

        # Continuous physical coordinates in millimeters
        z_coords = torch.arange(D_g, device=device, dtype=torch.float32) * float(s_z)
        y_coords = torch.arange(H_g, device=device, dtype=torch.float32) * float(s_y)
        x_coords = torch.arange(W_g, device=device, dtype=torch.float32) * float(s_x)

        grid_z, grid_y, grid_x = torch.meshgrid(z_coords, y_coords, x_coords, indexing='ij')
        coords_z = grid_z.flatten().unsqueeze(0).expand(B, -1) # [B, N]
        coords_y = grid_y.flatten().unsqueeze(0).expand(B, -1) # [B, N]
        coords_x = grid_x.flatten().unsqueeze(0).expand(B, -1) # [B, N]

        x_z = tokens[..., :self.dim_z]
        x_y = tokens[..., self.dim_z:self.dim_z + self.dim_y]
        x_x = tokens[..., self.dim_z + self.dim_y:]

        rot_z = self._apply_rope_1d(x_z, coords_z, self.inv_freq_z)
        rot_y = self._apply_rope_1d(x_y, coords_y, self.inv_freq_y)
        rot_x = self._apply_rope_1d(x_x, coords_x, self.inv_freq_x)

        return torch.cat([rot_z, rot_y, rot_x], dim=-1)


class ContinuousTemporalDecay(nn.Module):
    """
    Continuous Time-Delta (Delta_t) Temporal Dynamics for Longitudinal ICU Records.
    Encodes irregular time-gaps between clinical measurements using:
      1. Continuous Fourier Time Coordinate Embeddings
      2. Learned Channel-Wise Exponential Signal Decay: h_decayed = h * exp(-gamma * Delta_t)
      3. Adaptive Temporal Gating
    """
    def __init__(self, embed_dim: int = 256, num_freqs: int = 16):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_freqs = num_freqs

        # Learnable channel-wise exponential decay rate (lambda > 0 via softplus)
        # Renamed to raw_lambda_decay to prevent symbol collision with vacuity power gamma (TODO 7.9.2)
        self.raw_lambda_decay = nn.Parameter(torch.ones(embed_dim) * 0.1)

        # Log-spaced continuous frequency bank
        freq_init = torch.exp(torch.linspace(math.log(0.01), math.log(10.0), num_freqs))
        self.register_buffer("freqs", freq_init)
        self.time_proj = nn.Linear(num_freqs * 2, embed_dim)

        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid()
        )

    @property
    def raw_gamma(self):
        """Backwards compatibility alias for raw_lambda_decay."""
        return self.raw_lambda_decay

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if prefix + "raw_gamma" in state_dict and prefix + "raw_lambda_decay" not in state_dict:
            state_dict[prefix + "raw_lambda_decay"] = state_dict.pop(prefix + "raw_gamma")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def forward(self, tokens: torch.Tensor, delta_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        # tokens: [B, N, D]
        # delta_t: [B, N] in hours (elapsed since admission / previous measurement)
        if delta_t is None:
            return tokens

        B, N, D = tokens.shape
        lambda_decay = F.softplus(self.raw_lambda_decay) # [D]
        decay_factor = torch.exp(-lambda_decay.view(1, 1, D) * delta_t.unsqueeze(-1)) # [B, N, D]
        h_decayed = tokens * decay_factor

        # Continuous Fourier time features
        angles = delta_t.unsqueeze(-1) * self.freqs.view(1, 1, -1) # [B, N, num_freqs]
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1) # [B, N, num_freqs * 2]
        t_emb = self.time_proj(fourier) # [B, N, D]

        # Temporal adaptive gate
        g = self.gate(torch.cat([h_decayed, t_emb], dim=-1))
        return g * h_decayed + (1.0 - g) * t_emb


class CT3DEncoder(nn.Module):
    """
    3D Volumetric CT Tubelet Projector with Spatial Compression and Factorized 3D-RoPE.
    Compresses 3D CT volumes [B, 1, D, H, W] down to 64 spatial tokens
    and injects physical continuous coordinates in millimeters.
    """
    def __init__(self, in_channels: int = 1, embed_dim: int = 256, use_3d_rope: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_3d_rope = use_3d_rope
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(64, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(embed_dim),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool3d((4, 4, 4)) # Produces 64 compact 3D spatial tokens
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.rope3d = Factorized3DRoPE(embed_dim=embed_dim) if use_3d_rope else None

    def forward(
        self,
        x: torch.Tensor,
        spacings: Optional[Tuple[float, float, float]] = None
    ) -> torch.Tensor:
        # x: [B, 1, D, H, W]
        feat = self.conv3d(x) # [B, embed_dim, 4, 4, 4]
        B, C, D, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2) # [B, 64, embed_dim]
        tokens = self.proj(tokens)
        if self.rope3d is not None:
            tokens = self.rope3d(tokens, grid_size=(4, 4, 4), spacings=spacings)
        return tokens


class MRI3DEncoder(nn.Module):
    """
    3D Multi-Sequence MRI Tubelet Projector with Factorized 3D-RoPE.
    Compresses 3D MRI volumes [B, C_seq, D, H, W] down to 64 compact tokens.
    """
    def __init__(self, in_channels: int = 1, embed_dim: int = 256, use_3d_rope: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_3d_rope = use_3d_rope
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv3d(64, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(embed_dim),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool3d((4, 4, 4)) # Produces 64 compact 3D spatial tokens
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.rope3d = Factorized3DRoPE(embed_dim=embed_dim) if use_3d_rope else None

    def forward(
        self,
        x: torch.Tensor,
        spacings: Optional[Tuple[float, float, float]] = None
    ) -> torch.Tensor:
        # x: [B, C_seq, D, H, W]
        feat = self.conv3d(x) # [B, embed_dim, 4, 4, 4]
        B, C, D, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2) # [B, 64, embed_dim]
        tokens = self.proj(tokens)
        if self.rope3d is not None:
            tokens = self.rope3d(tokens, grid_size=(4, 4, 4), spacings=spacings)
        return tokens


class TabularEHREncoder(nn.Module):
    """
    Feature Tokenizer for Longitudinal/Tabular Clinical Vitals & Lab Assays
    with Continuous Temporal Dynamics (Delta_t).
    """
    def __init__(
        self,
        num_vitals: int = 8,
        num_labs: int = 12,
        embed_dim: int = 256,
        use_temporal_decay: bool = True
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_vitals = num_vitals
        self.num_labs = num_labs
        self.use_temporal_decay = use_temporal_decay
        
        # Per-feature scalar projections
        self.vital_proj = nn.Linear(1, embed_dim)
        self.lab_proj = nn.Linear(1, embed_dim)
        
        # Feature ID identity embeddings
        self.vital_id_emb = nn.Parameter(torch.randn(num_vitals, embed_dim) * 0.02)
        self.lab_id_emb = nn.Parameter(torch.randn(num_labs, embed_dim) * 0.02)

        self.temporal_decay = ContinuousTemporalDecay(embed_dim=embed_dim) if use_temporal_decay else None

    def forward(
        self,
        vitals: Optional[torch.Tensor],
        labs: Optional[torch.Tensor],
        vitals_delta_t: Optional[torch.Tensor] = None,
        labs_delta_t: Optional[torch.Tensor] = None
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        # vitals: [B, num_vitals]
        # labs: [B, num_labs]
        # vitals_delta_t: [B, num_vitals] (hours)
        # labs_delta_t: [B, num_labs] (hours)
        vitals_tok = None
        labs_tok = None
        
        if vitals is not None:
            B, V = vitals.shape
            v_expanded = vitals.unsqueeze(-1) # [B, V, 1]
            v_emb = self.vital_proj(v_expanded) + self.vital_id_emb.unsqueeze(0) # [B, V, embed_dim]
            if self.temporal_decay is not None:
                v_emb = self.temporal_decay(v_emb, vitals_delta_t)
            vitals_tok = v_emb
            
        if labs is not None:
            B, L = labs.shape
            l_expanded = labs.unsqueeze(-1) # [B, L, 1]
            l_emb = self.lab_proj(l_expanded) + self.lab_id_emb.unsqueeze(0) # [B, L, embed_dim]
            if self.temporal_decay is not None:
                l_emb = self.temporal_decay(l_emb, labs_delta_t)
            labs_tok = l_emb
            
        return vitals_tok, labs_tok


class OmniTokenPacker(nn.Module):
    """
    Dynamic Omni-Token Assembler.
    Combines active modality tokens, injects learned Modality Type Embeddings,
    and applies Target-Aware Modality Dropout and Intra-Modality 3D Tubelet Masking.
    """
    def __init__(

        self,
        embed_dim: int = 256,
        drop_mod_prob: float = 0.15,
        intra_mask_ratio_3d: float = 0.35,
        intra_mask_ratio_2d: float = 0.25
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.drop_mod_prob = drop_mod_prob
        self.intra_mask_ratio_3d = intra_mask_ratio_3d
        self.intra_mask_ratio_2d = intra_mask_ratio_2d
        
        # 7 Learned Modality Type Embeddings (CXR, CT, MRI, Vitals, Labs, Text, ECG)
        self.mod_emb_cxr = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mod_emb_ct = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mod_emb_mri = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mod_emb_vitals = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mod_emb_labs = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mod_emb_text = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.mod_emb_ecg = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)  # MOD_ECG=6
        
        # [CLS] / Universal Summary Token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        
        # Fallback [NULL_MODALITY] token in case all modalities are dropped
        self.null_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def _apply_intra_token_mask(self, tokens: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        """
        Randomly drops a fraction of spatial/temporal tokens within a modality (Masked Autoencoding Augmentation).
        """
        if not self.training or mask_ratio <= 0.0:
            return tokens
        B, L, D = tokens.shape
        num_keep = max(int(L * (1.0 - mask_ratio)), 4)
        noise = torch.rand(B, L, device=tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_keep = ids_shuffle[:, :num_keep]
        tokens_kept = torch.gather(tokens, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        return tokens_kept

    def forward(
        self,
        cxr_tok: Optional[torch.Tensor] = None,
        ct_tok: Optional[torch.Tensor] = None,
        mri_tok: Optional[torch.Tensor] = None,
        vitals_tok: Optional[torch.Tensor] = None,
        labs_tok: Optional[torch.Tensor] = None,
        text_tok: Optional[torch.Tensor] = None,
        ecg_tok: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        apply_drop_mod: bool = True,
        return_spans: bool = False
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, Tuple[int, int]]]]:
        """
        Packs available tokens into a single unified sequence: [B, Total_Seq_Len, embed_dim].
        Applies target-aware modality dropout and intra-modality 3D tubelet masking.
        Optionally returns modality_spans indicating (start, end) index per modality.
        """
        B = batch_size
        device = self.cls_token.device
        all_inputs = [
            ("cxr", cxr_tok),
            ("ct", ct_tok),
            ("mri", mri_tok),
            ("vitals", vitals_tok),
            ("labs", labs_tok),
            ("text", text_tok),
            ("ecg", ecg_tok)
        ]
        
        # Determine batch size and device
        if B is None:
            for _, t in all_inputs:
                if t is not None:
                    B = t.shape[0]
                    device = t.device
                    break
        if B is None:
            B = 1

        cls_tok = self.cls_token.expand(B, -1, -1)
        token_list = [cls_tok]
        modality_spans: Dict[str, Tuple[int, int]] = {}
        curr_idx = 1 # Index 0 is CLS token

        # 1. Count active modalities to enable Target-Aware Dropout
        active_modalities = [name for name, t in all_inputs if t is not None]
        num_active = len(active_modalities)

        # Decide which modalities to keep
        # If only 1 modality is present (e.g. single 3D CT scan), NEVER drop it completely!
        kept_modalities = {}
        for name, t in all_inputs:
            if t is None:
                kept_modalities[name] = False
            elif not self.training or not apply_drop_mod or num_active <= 1:
                kept_modalities[name] = True
            else:
                # Modality has multi-modal peers: drop with probability drop_mod_prob
                drop = (torch.rand(1).item() < self.drop_mod_prob)
                kept_modalities[name] = not drop

        # Ensure at least one modality remains if multiple were present
        if num_active > 1 and not any(kept_modalities.values()):
            kept_modalities[active_modalities[0]] = True

        # 2. Pack tokens with Intra-Modality Token Masking and record slice spans
        if kept_modalities["cxr"] and cxr_tok is not None:
            toks = self._apply_intra_token_mask(cxr_tok, self.intra_mask_ratio_2d if apply_drop_mod else 0.0)
            token_list.append(toks + self.mod_emb_cxr)
            modality_spans["cxr"] = (curr_idx, curr_idx + toks.shape[1])
            curr_idx += toks.shape[1]

        if kept_modalities["ct"] and ct_tok is not None:
            toks = self._apply_intra_token_mask(ct_tok, self.intra_mask_ratio_3d if apply_drop_mod else 0.0)
            token_list.append(toks + self.mod_emb_ct)
            modality_spans["ct"] = (curr_idx, curr_idx + toks.shape[1])
            curr_idx += toks.shape[1]

        if kept_modalities["mri"] and mri_tok is not None:
            toks = self._apply_intra_token_mask(mri_tok, self.intra_mask_ratio_3d if apply_drop_mod else 0.0)
            token_list.append(toks + self.mod_emb_mri)
            modality_spans["mri"] = (curr_idx, curr_idx + toks.shape[1])
            curr_idx += toks.shape[1]

        if kept_modalities["vitals"] and vitals_tok is not None:
            token_list.append(vitals_tok + self.mod_emb_vitals)
            modality_spans["vitals"] = (curr_idx, curr_idx + vitals_tok.shape[1])
            curr_idx += vitals_tok.shape[1]

        if kept_modalities["labs"] and labs_tok is not None:
            token_list.append(labs_tok + self.mod_emb_labs)
            modality_spans["labs"] = (curr_idx, curr_idx + labs_tok.shape[1])
            curr_idx += labs_tok.shape[1]

        if kept_modalities["text"] and text_tok is not None:
            text_tok = text_tok + self.mod_emb_text
            token_list.append(text_tok)
            modality_spans["text"] = (curr_idx, curr_idx + text_tok.shape[1])
            curr_idx += text_tok.shape[1]

        if ecg_tok is not None:
            if apply_drop_mod and torch.rand(1).item() < self.drop_mod_prob:
                pass  # ECG modality dropout
            else:
                ecg_tok = self._apply_intra_token_mask(ecg_tok, self.intra_mask_ratio_2d)
                ecg_tok = ecg_tok + self.mod_emb_ecg
                token_list.append(ecg_tok)
                modality_spans["ecg"] = (curr_idx, curr_idx + ecg_tok.shape[1])
                curr_idx += ecg_tok.shape[1]

        # Consolidated EHR span (combining vitals + labs)
        if "vitals" in modality_spans and "labs" in modality_spans:
            modality_spans["ehr"] = (modality_spans["vitals"][0], modality_spans["labs"][1])
        elif "vitals" in modality_spans:
            modality_spans["ehr"] = modality_spans["vitals"]
        elif "labs" in modality_spans:
            modality_spans["ehr"] = modality_spans["labs"]

        # Fallback if somehow still empty
        if len(token_list) == 1:
            token_list.append(self.null_token.expand(B, 1, -1))

        packed_tokens = torch.cat(token_list, dim=1) # [B, Variable_Seq_Len, embed_dim]
        attn_mask = torch.ones(B, packed_tokens.shape[1], dtype=torch.bool, device=device)
        
        if return_spans:
            return packed_tokens, attn_mask, modality_spans
        return packed_tokens, attn_mask


# ── ECG12LeadEncoder ──────────────────────────────────────────────────────────
class ECG12LeadEncoder(nn.Module):
    """
    12-Lead Clinical ECG Temporal Tokenizer.

    Projects raw 12-lead ECG waveforms [B, 12, L] to [B, N_ecg, embed_dim] tokens
    suitable for concatenation into the MMFM-Omni unified sequence.

    Architecture:
        - Stage 1: Conv1d(12 -> 64, k=15, s=1, p=7) + BN + SiLU + MaxPool1d(2)  L -> L/2
        - Stage 2: Conv1d(64 -> 128, k=7, s=1, p=3) + BN + SiLU + MaxPool1d(2)  L/2 -> L/4
        - Stage 3: Conv1d(128 -> embed_dim, k=3, s=1, p=1) + BN + SiLU          L/4 unchanged
        - AdaptiveAvgPool1d(N_ecg)                                                 -> [B, embed_dim, N_ecg]
        - Transpose + linear projection + learnable 1D positional embedding

    Args:
        in_leads:    Number of ECG leads (default 12 for standard 12-lead clinical ECG)
        embed_dim:   Output token dimensionality, matches MMFMOmni embed_dim
        num_tokens:  Number of output temporal tokens (N_ecg). Default 16.
    """
    def __init__(self, in_leads: int = 12, embed_dim: int = 256, num_tokens: int = 16):
        super().__init__()
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim

        # 3-stage 1D temporal feature extractor
        self.conv_stages = nn.Sequential(
            # Stage 1: broad receptive field captures low-freq P/QRS/T waves
            nn.Conv1d(in_leads, 64, kernel_size=15, stride=1, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Stage 2: mid-frequency features
            nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            # Stage 3: fine morphology
            nn.Conv1d(128, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(embed_dim),
            nn.SiLU(),
        )

        # Compress to exactly N_ecg tokens regardless of input length
        self.pool = nn.AdaptiveAvgPool1d(num_tokens)

        # Projection (can learn lead-token re-weighting)
        self.proj = nn.Linear(embed_dim, embed_dim)

        # Learnable 1D temporal positional embedding [1, N_ecg, embed_dim]
        self.pos_embed_1d = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embed_1d, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 12, L] raw 12-lead ECG (L typically 1000 for 10s @ 100Hz)
        Returns:
            tokens: [B, N_ecg, embed_dim]
        """
        # Auto-detect time-first layout [B, L, 12] from PTB-XL wfdb loader and transpose to [B, 12, L]
        if x.ndim == 3 and x.shape[-1] == self.conv_stages[0].in_channels:
            x = x.transpose(1, 2)  # [B, L, leads] -> [B, leads, L]
        feats = self.conv_stages(x)   # [B, embed_dim, L']
        pooled = self.pool(feats)     # [B, embed_dim, N_ecg]
        tokens = pooled.transpose(1, 2)  # [B, N_ecg, embed_dim]
        tokens = self.proj(tokens)    # [B, N_ecg, embed_dim]
        tokens = tokens + self.pos_embed_1d
        return tokens
