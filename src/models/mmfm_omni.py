"""
mmfm_omni.py
------------
Any-Modality Medical Foundation Model (MMFM-Omni) Architecture.

Features:
  1. Modular Encoders (2D CXR, 3D CT, 3D MRI, Tabular EHR, Text)
  2. Dynamic Token Packing with Modality Dropout (DropMod)
  3. Explicit Bidirectional Mamba SSM Token Mixer (Forward + Backward SSM + Gated Linear Fusion)
  4. Decoupled Modality Diagnostic Heads (CXR Head, CT Head, MRI Head)
  5. Conditional Autoregressive Report Generation Decoder
  6. Masked Feature Modeling & Cross-Modal Alignment Pretraining Heads
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Union

from .omni_encoders import CXR2DEncoder, CT3DEncoder, MRI3DEncoder, TabularEHREncoder, OmniTokenPacker, ECG12LeadEncoder
from .mamba_decoder import HybridPromptableMambaDecoder, ClinicalConceptVocabulary
from .omni_align import ModalityAlignmentProjectors
from .evidential import DirichletEvidentialHead, abstain_by_vacuity, abstain_by_confidence, abstain_by_entropy


class BidirectionalMambaBlock(nn.Module):
    """
    Full Selective State-Space (S6 / Mamba) Token Mixer with Forward & Backward Scans.
    Propagates information across the entire sequence length L via input-dependent state recurrence:
      h_t = A_bar * h_{t-1} + B_bar * x_t
      y_t = C_t * h_t
    """
    def __init__(self, embed_dim: int = 256, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_state = d_state
        self.d_inner = embed_dim * expand
        
        # Forward SSM components
        self.in_proj_fwd = nn.Linear(embed_dim, self.d_inner * 2, bias=False)
        self.conv1d_fwd = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=d_conv - 1, groups=self.d_inner)
        self.x_proj_fwd = nn.Linear(self.d_inner, self.d_state * 2 + 1, bias=False) # delta, B, C
        self.A_log_fwd = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
        self.out_proj_fwd = nn.Linear(self.d_inner, embed_dim, bias=False)
        
        # Backward SSM components
        self.in_proj_bwd = nn.Linear(embed_dim, self.d_inner * 2, bias=False)
        self.conv1d_bwd = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=d_conv - 1, groups=self.d_inner)
        self.x_proj_bwd = nn.Linear(self.d_inner, self.d_state * 2 + 1, bias=False)
        self.A_log_bwd = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
        self.out_proj_bwd = nn.Linear(self.d_inner, embed_dim, bias=False)
        
        # Bidirectional fusion gate
        self.gate_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def _selective_scan(self, u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B_mat: torch.Tensor, C_mat: torch.Tensor) -> torch.Tensor:
        """
        Input-dependent selective state-space scan across sequence length L.
        u: [B, L, d_inner]
        delta: [B, L, d_inner]
        A: [d_inner, d_state]
        B_mat: [B, L, d_state]
        C_mat: [B, L, d_state]
        """
        B, L, D = u.shape
        N = A.shape[-1]
        
        # Discretization with numerical stability guard
        delta_clamped = torch.clamp(delta, max=20.0)
        delta_A = torch.exp(torch.einsum('bld,dn->bldn', delta_clamped.float(), -A.float())) # [B, L, D, N] in FP32
        delta_B_u = torch.einsum('bld,bln,bld->bldn', delta_clamped.float(), B_mat.float(), u.float()) # [B, L, D, N] in FP32
        
        # Recurrent Scan across sequence length in FP32 (prevents FP16 dynamic range overflow >65504)
        h = torch.zeros(B, D, N, device=u.device, dtype=torch.float32)
        y_list = []
        C_float = C_mat.float()
        for t in range(L):
            h = delta_A[:, t] * h + delta_B_u[:, t]
            h = torch.nan_to_num(h, nan=0.0, posinf=65000.0, neginf=-65000.0)
            y_t = torch.einsum('bdn,bn->bd', h, C_float[:, t])
            # Clamp to safe range to prevent inf overflow before down-casting
            y_t = torch.nan_to_num(y_t, nan=0.0, posinf=65000.0, neginf=-65000.0)
            y_t = torch.clamp(y_t, min=-65000.0, max=65000.0)
            y_list.append(y_t.to(u.dtype))
            
        y = torch.stack(y_list, dim=1) # [B, L, D]
        return y

    def _ssm_pass(self, x: torch.Tensor, in_proj: nn.Linear, conv1d: nn.Conv1d, x_proj: nn.Linear, A_log: nn.Parameter, out_proj: nn.Linear) -> torch.Tensor:
        B, L, D = x.shape
        xz = in_proj(x)
        x_proj_feat, z_proj = xz.chunk(2, dim=-1)
        
        x_conv = conv1d(x_proj_feat.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_act = F.silu(x_conv)
        
        # Compute input-dependent delta, B, C parameters
        ssm_params = x_proj(x_act) # [B, L, 1 + 2*d_state]
        delta_raw, B_raw, C_raw = torch.split(ssm_params, [1, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(delta_raw).repeat(1, 1, self.d_inner) # [B, L, d_inner]
        A = torch.exp(A_log) # [d_inner, d_state]
        
        # Run state-space scan
        y_ssm = self._selective_scan(x_act, delta, A, B_raw, C_raw)
        
        # Gating
        z_act = F.silu(z_proj)
        y = y_ssm * z_act
        y = torch.nan_to_num(y, nan=0.0, posinf=65000.0, neginf=-65000.0)
        out = out_proj(y)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, embed_dim]
        res = x
        
        # 1. Forward selective scan
        h_fwd = self._ssm_pass(x, self.in_proj_fwd, self.conv1d_fwd, self.x_proj_fwd, self.A_log_fwd, self.out_proj_fwd)
        
        # 2. Backward selective scan
        x_rev = torch.flip(x, dims=[1])
        h_bwd_rev = self._ssm_pass(x_rev, self.in_proj_bwd, self.conv1d_bwd, self.x_proj_bwd, self.A_log_bwd, self.out_proj_bwd)
        h_bwd = torch.flip(h_bwd_rev, dims=[1])
        
        # 3. Gated Fusion
        h_cat = torch.cat([h_fwd, h_bwd], dim=-1)
        h_fused = self.gate_proj(h_cat)
        out = self.norm(res + h_fused)
        return torch.nan_to_num(out, nan=0.0)


class ClinicalTextEncoder(nn.Module):
    """
    Lightweight Clinical Text Projector for Open-I Radiology Reports & Clinical Notes.
    Maps clinical report token IDs into the shared embed_dim space with learned 1D position embeddings.
    """
    def __init__(self, vocab_size: int = 1500, embed_dim: int = 256, max_len: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, L]
        B, L = input_ids.shape
        L_eff = min(L, self.max_len)
        ids = input_ids[:, :L_eff]
        tok_emb = self.embedding(ids)
        pos = self.pos_embed[:, :L_eff, :]
        x = self.norm(tok_emb + pos)
        return self.dropout(x)


class TriModalGMUPooler(nn.Module):
    """
    Unified Dual & Tri-Modal Adaptive Gated Cross-Modal Pooler (GMU-V3).
    Dynamically routes information across Visual (CXR), Biochemical (EHR), and Text (Clinical Notes) streams:
      - Mode A (2-Modality Fallback): gate = Sigmoid(Linear([z_vis, z_ehr])) -> gate * z_vis + (1 - gate) * z_ehr
        (100% strict mathematical and parameter match with Tier 8 checkpoint).
      - Mode B (Tri-Modal Softmax Gating): [g_vis, g_ehr, g_text] = Softmax(Linear([z_vis, z_ehr, z_text]))
        z_shared = g_vis * z_vis + g_ehr * z_ehr + g_text * z_text
    """
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        # Token attention scorer (exact shape and keys matching Tier 4/5/6/7/8 checkpoints)
        self.attn_net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1)
        )
        # GMU-V2 Dual-Modality Gating Unit (CXR + EHR)
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        # Initialize gate bias to +1.75 so resting physiological baseline allocates ~85.2% to visual features
        nn.init.constant_(self.gate_mlp[-1].bias, 1.75)

        # GMU-V3 Tri-Modal Gating Unit (CXR + EHR + Text)
        self.gate_mlp_tri = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim * 3)
        )
        # Channel-wise bias initialization: [vis: +1.5, ehr: 0.0, text: +1.0]
        tri_init_bias = torch.cat([
            torch.ones(embed_dim) * 1.5,
            torch.zeros(embed_dim),
            torch.ones(embed_dim) * 1.0
        ])
        nn.init.constant_(self.gate_mlp_tri[-1].bias, 0.0)
        self.gate_mlp_tri[-1].bias.data.copy_(tri_init_bias)

    def forward(
        self,
        h: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        spans: Optional[Dict[str, Tuple[int, int]]] = None,
        return_gate: bool = False,
        return_dict: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]]:
        B, L, D = h.shape
        scores = self.attn_net(h).squeeze(-1) # [B, L]
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e4)

        has_cxr = spans is not None and "cxr" in spans
        has_ehr = spans is not None and "ehr" in spans
        has_text = spans is not None and "text" in spans

        gate_dict: Dict[str, torch.Tensor] = {}

        if has_cxr and has_ehr and has_text:
            cxr_s, cxr_e = spans["cxr"]
            ehr_s, ehr_e = spans["ehr"]
            text_s, text_e = spans["text"]

            # 1. Pool Visual Stream
            vis_scores = scores[:, cxr_s:cxr_e] # [B, N_cxr]
            vis_alpha = F.softmax(vis_scores, dim=-1).unsqueeze(-1)
            z_vis = (h[:, cxr_s:cxr_e] * vis_alpha).sum(dim=1) # [B, D]

            # 2. Pool Tabular EHR Stream
            ehr_scores = scores[:, ehr_s:ehr_e] # [B, N_ehr]
            ehr_alpha = F.softmax(ehr_scores, dim=-1).unsqueeze(-1)
            z_ehr = (h[:, ehr_s:ehr_e] * ehr_alpha).sum(dim=1) # [B, D]

            # 3. Pool Clinical Text Stream
            text_scores = scores[:, text_s:text_e] # [B, N_text]
            text_alpha = F.softmax(text_scores, dim=-1).unsqueeze(-1)
            z_text = (h[:, text_s:text_e] * text_alpha).sum(dim=1) # [B, D]

            # 4. Tri-Modal Softmax Channel Gating
            tri_logits = self.gate_mlp_tri(torch.cat([z_vis, z_ehr, z_text], dim=-1)).view(B, 3, D)
            tri_gates = F.softmax(tri_logits, dim=1) # [B, 3, D]
            g_vis = tri_gates[:, 0] # [B, D]
            g_ehr = tri_gates[:, 1] # [B, D]
            g_text = tri_gates[:, 2] # [B, D]
            pooled = g_vis * z_vis + g_ehr * z_ehr + g_text * z_text

            gate = g_vis # Backward compatible primary visual gate tensor [B, D]
            gate_dict = {
                "vis": g_vis.mean(dim=-1),
                "ehr": g_ehr.mean(dim=-1),
                "text": g_text.mean(dim=-1)
            }

        elif has_cxr and has_ehr:
            cxr_s, cxr_e = spans["cxr"]
            ehr_s, ehr_e = spans["ehr"]

            # 1. Pool Visual Stream
            vis_scores = scores[:, cxr_s:cxr_e] # [B, N_cxr]
            vis_alpha = F.softmax(vis_scores, dim=-1).unsqueeze(-1)
            z_vis = (h[:, cxr_s:cxr_e] * vis_alpha).sum(dim=1) # [B, D]

            # 2. Pool Tabular EHR Stream
            ehr_scores = scores[:, ehr_s:ehr_e] # [B, N_ehr]
            ehr_alpha = F.softmax(ehr_scores, dim=-1).unsqueeze(-1)
            z_ehr = (h[:, ehr_s:ehr_e] * ehr_alpha).sum(dim=1) # [B, D]

            # 3. GMU-V2 Gating (Strict Experiment A formulation)
            gate = torch.sigmoid(self.gate_mlp(torch.cat([z_vis, z_ehr], dim=-1))) # [B, D]
            pooled = gate * z_vis + (1.0 - gate) * z_ehr
            gate_dict = {
                "vis": gate.mean(dim=-1),
                "ehr": (1.0 - gate).mean(dim=-1),
                "text": torch.zeros(B, device=h.device)
            }

        elif has_cxr:
            cxr_s, cxr_e = spans["cxr"]
            vis_scores = scores[:, cxr_s:cxr_e]
            vis_alpha = F.softmax(vis_scores, dim=-1).unsqueeze(-1)
            pooled = (h[:, cxr_s:cxr_e] * vis_alpha).sum(dim=1)
            gate = torch.ones(B, D, device=h.device)
            gate_dict = {"vis": torch.ones(B, device=h.device), "ehr": torch.zeros(B, device=h.device), "text": torch.zeros(B, device=h.device)}

        elif has_ehr:
            ehr_s, ehr_e = spans["ehr"]
            ehr_scores = scores[:, ehr_s:ehr_e]
            ehr_alpha = F.softmax(ehr_scores, dim=-1).unsqueeze(-1)
            pooled = (h[:, ehr_s:ehr_e] * ehr_alpha).sum(dim=1)
            gate = torch.zeros(B, D, device=h.device)
            gate_dict = {"vis": torch.zeros(B, device=h.device), "ehr": torch.ones(B, device=h.device), "text": torch.zeros(B, device=h.device)}

        elif has_text:
            text_s, text_e = spans["text"]
            text_scores = scores[:, text_s:text_e]
            text_alpha = F.softmax(text_scores, dim=-1).unsqueeze(-1)
            pooled = (h[:, text_s:text_e] * text_alpha).sum(dim=1)
            gate = torch.zeros(B, D, device=h.device)
            gate_dict = {"vis": torch.zeros(B, device=h.device), "ehr": torch.zeros(B, device=h.device), "text": torch.ones(B, device=h.device)}

        else:
            # Fallback global pooling (for 3D CT, MRI, or calls without spans)
            alpha = F.softmax(scores, dim=-1).unsqueeze(-1)
            pooled = (h * alpha).sum(dim=1)
            gate = torch.ones(B, D, device=h.device) * 0.85
            gate_dict = {"vis": torch.ones(B, device=h.device) * 0.85, "ehr": torch.ones(B, device=h.device) * 0.15, "text": torch.zeros(B, device=h.device)}

        if return_dict and return_gate:
            return pooled, gate, gate_dict
        if return_gate:
            return pooled, gate
        return pooled


# Backward-compatible aliases
GMUV2AdaptivePooler = TriModalGMUPooler
GlobalAttentivePooler = TriModalGMUPooler



class CXRDiagnosticHead(nn.Module):
    """
    Decoupled 2-Stage Hierarchical Screening & Pathology Head for CXR (7 classes).
    Stage 1: Binary Abnormality Gate P(Abnormal)
    Stage 2: 6-way Disease Differential P(Disease_i | Abnormal)
    """
    def __init__(self, embed_dim: int = 256, num_diseases: int = 6):
        super().__init__()
        self.num_diseases = num_diseases
        self.gate_head = nn.Linear(embed_dim, 1) # Abnormal vs Normal
        self.diff_head = nn.Linear(embed_dim, num_diseases) # 6 specific conditions

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        # latent: [B, embed_dim]
        p_abnormal = torch.sigmoid(self.gate_head(latent)) # [B, 1]
        p_normal = 1.0 - p_abnormal                       # [B, 1]
        
        diff_logits = self.diff_head(latent)              # [B, 6]
        p_diff = F.softmax(diff_logits, dim=-1)           # [B, 6]
        p_diseases = p_abnormal * p_diff                  # [B, 6]
        
        joint_probs = torch.cat([p_normal, p_diseases], dim=-1) # [B, 7]
        logits = torch.log(joint_probs.clamp(min=1e-6))
        return logits


class CTDiagnosticHead(nn.Module):
    """
    CT Pathology / Organ Abnormality Classifier (e.g. 11 classes for OrganMNIST3D).
    """
    def __init__(self, embed_dim: int = 256, num_classes: int = 11):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.classifier(latent)


class MRIDiagnosticHead(nn.Module):
    """
    MRI Tissue / Pathology Classifier (e.g. 5 classes for SynapseMNIST3D).
    """
    def __init__(self, embed_dim: int = 256, num_classes: int = 5):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.classifier(latent)


class ReportDecoderHead(nn.Module):
    """
    Lightweight Autoregressive Radiology Report Decoder.
    Generates clinical text conditioned on the shared multimodal latent token.
    """
    def __init__(self, vocab_size: int = 1000, embed_dim: int = 256, max_len: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_len = max_len
        
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(embed_dim, embed_dim, batch_first=True)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, latent: torch.Tensor, target_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        # latent: [B, embed_dim] (Used as initial hidden state)
        B = latent.shape[0]
        h_0 = latent.unsqueeze(0).contiguous() # [1, B, embed_dim]
        
        if target_tokens is not None:
            # Teacher forcing mode during training
            tok_emb = self.token_emb(target_tokens) # [B, Seq_Len, embed_dim]
            out, _ = self.gru(tok_emb, h_0)
            logits = self.lm_head(out) # [B, Seq_Len, vocab_size]
            return logits

        else:
            # Greedy autoregressive generation mode
            curr_tok = torch.ones(B, 1, dtype=torch.long, device=latent.device) # [BOS]
            generated_logits = []
            h_t = h_0
            for _ in range(self.max_len):
                emb = self.token_emb(curr_tok)
                out, h_t = self.gru(emb, h_t)
                logit = self.lm_head(out) # [B, 1, vocab_size]
                generated_logits.append(logit)
                curr_tok = logit.argmax(dim=-1)
            return torch.cat(generated_logits, dim=1)


class MMFMOmni(nn.Module):
    """
    Omni-Modality Medical Foundation Model (MMFM-Omni).
    Processes any combination of CXR, CT (3D), MRI (3D), Tabular EHR, Text, and 12-Lead ECG.
    """
    def __init__(
        self,
        embed_dim: int = 256,
        num_mamba_layers: int = 4,
        num_vitals: int = 8,
        num_labs: int = 12,
        num_cxr_classes: int = 7,
        num_ct_classes: int = 11,
        num_mri_classes: int = 5,
        vocab_size: int = 1000,
        drop_mod_prob: float = 0.15,
        cxr_grid_size: int = 7
    ):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 1. Modular Input Encoders
        self.cxr_encoder = CXR2DEncoder(in_channels=3, embed_dim=embed_dim, out_grid_size=cxr_grid_size)
        self.ct_encoder = CT3DEncoder(in_channels=1, embed_dim=embed_dim)
        self.mri_encoder = MRI3DEncoder(in_channels=1, embed_dim=embed_dim)
        self.ehr_encoder = TabularEHREncoder(num_vitals=num_vitals, num_labs=num_labs, embed_dim=embed_dim)
        self.clinical_text_encoder = ClinicalTextEncoder(vocab_size=max(vocab_size, 1500), embed_dim=embed_dim, max_len=64)
        self.ecg_encoder = ECG12LeadEncoder(in_leads=12, embed_dim=embed_dim, num_tokens=16)  # Phase 3: ECG
        self.clinical_tokenizer = None
        
        # 2. Dynamic Token Packer with Modality Dropout
        self.token_packer = OmniTokenPacker(embed_dim=embed_dim, drop_mod_prob=drop_mod_prob)
        
        # 3. Bidirectional Mamba SSM Fusion Trunk
        self.mamba_layers = nn.ModuleList([
            BidirectionalMambaBlock(embed_dim=embed_dim) for _ in range(num_mamba_layers)
        ])
        
        # 4. Global Attentive Cross-Modal Pooler
        self.pooler = GlobalAttentivePooler(embed_dim=embed_dim)
        
        # 5. Decoupled Modality Diagnostic Heads
        self.cxr_head = CXRDiagnosticHead(embed_dim=embed_dim, num_diseases=num_cxr_classes - 1)
        self.ct_head = CTDiagnosticHead(embed_dim=embed_dim, num_classes=num_ct_classes)
        self.mri_head = MRIDiagnosticHead(embed_dim=embed_dim, num_classes=num_mri_classes)
        
        # 6. Conditional Report Decoder Head (Legacy GRU)
        self.report_decoder = ReportDecoderHead(vocab_size=vocab_size, embed_dim=embed_dim)
        
        # 7. Self-Supervised Alignment Projection Heads (Legacy + Modality-Specific)
        self.align_proj = nn.Linear(embed_dim, 128)
        self.align_projectors = ModalityAlignmentProjectors(embed_dim=embed_dim)

        # 8. Unified Promptable Hybrid Mamba Task Decoder
        self.promptable_decoder = HybridPromptableMambaDecoder(embed_dim=embed_dim)

        # 9. Dirichlet Evidential Diagnostic Head (Subjective Logic / Epistemic Uncertainty)
        self.evidential_head = DirichletEvidentialHead(embed_dim=embed_dim, num_classes=num_cxr_classes)

    def _tokenize_text(self, text_list: List[str], max_len: int = 64) -> torch.Tensor:
        if self.clinical_tokenizer is None:
            from src.tokenizer import ClinicalTokenizer
            vocab_path = "data/vocab.json"
            if not os.path.exists(vocab_path):
                vocab_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "vocab.json")
            if os.path.exists(vocab_path):
                self.clinical_tokenizer = ClinicalTokenizer.load(vocab_path, max_len=max_len)
            else:
                self.clinical_tokenizer = ClinicalTokenizer(max_len=max_len)
        ids_list = [self.clinical_tokenizer.encode(t, max_len=max_len) for t in text_list]
        device = next(self.parameters()).device
        return torch.tensor(ids_list, dtype=torch.long, device=device)

    def predict_evidential(
        self,
        cxr: Optional[torch.Tensor] = None,
        ct: Optional[torch.Tensor] = None,
        mri: Optional[torch.Tensor] = None,
        vitals: Optional[torch.Tensor] = None,
        labs: Optional[torch.Tensor] = None,
        clinical_text: Optional[Union[torch.Tensor, List[str], str]] = None,
        text_tokens: Optional[torch.Tensor] = None,
        vacuity_threshold: Optional[float] = None,
        batch_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Executes Evidential Deep Learning (EDL) Diagnostic Inference.
        Returns expected class probabilities along with Subjective Logic
        quantities (vacuity, belief masses, Dirichlet strength, confidence, entropy)
        and calibrated clinical abstention flags.
        """
        out = self.forward(
            cxr=cxr, ct=ct, mri=mri, vitals=vitals, labs=labs,
            clinical_text=clinical_text, text_tokens=text_tokens,
            batch_size=batch_size, apply_drop_mod=False
        )
        z_shared = out["shared_latent"]
        evi_dict = self.evidential_head(z_shared)
        evi_dict["shared_latent"] = z_shared
        evi_dict["modality_gate"] = out["modality_gate"]
        evi_dict["modality_gates"] = out.get("modality_gates", {})
        if vacuity_threshold is not None:
            evi_dict["abstain"] = abstain_by_vacuity(evi_dict["vacuity"], vacuity_threshold)
        return evi_dict

    def predict_prompt(
        self,
        task_prompt: str,
        cxr: Optional[torch.Tensor] = None,
        ct: Optional[torch.Tensor] = None,
        mri: Optional[torch.Tensor] = None,
        vitals: Optional[torch.Tensor] = None,
        labs: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Unified Promptable Clinical Inference:
        Encodes whatever modalities are provided (CXR, 3D CT, 3D MRI, EHR),
        passes through Bidirectional Mamba SSM trunk, and routes through the
        Promptable Hybrid Mamba Decoder for structured clinical predictions.
        """
        out = self.forward(
            cxr=cxr, ct=ct, mri=mri, vitals=vitals, labs=labs,
            batch_size=batch_size, apply_drop_mod=False
        )
        z_shared = out["shared_latent"]
        prompt_res = self.promptable_decoder.predict_structured_task(task_prompt, z_shared)
        prompt_res["shared_latent"] = z_shared
        return prompt_res

    def generate_prompt_report(
        self,
        cxr: Optional[torch.Tensor] = None,
        ct: Optional[torch.Tensor] = None,
        mri: Optional[torch.Tensor] = None,
        vitals: Optional[torch.Tensor] = None,
        labs: Optional[torch.Tensor] = None,
        max_new_tokens: int = 32
    ) -> torch.Tensor:
        """
        Autoregressively generates free-text report tokens from multimodal inputs
        using the Causal Mamba SSM decoder with fixed recurrent state.
        """
        out = self.forward(
            cxr=cxr, ct=ct, mri=mri, vitals=vitals, labs=labs, apply_drop_mod=False
        )
        z_shared = out["shared_latent"]
        return self.promptable_decoder.generate_clinical_text("REPORT_GEN", z_shared, max_new_tokens=max_new_tokens)

    def encode_modality_alignment(
        self,
        modality: str,
        cxr: Optional[torch.Tensor] = None,
        ct: Optional[torch.Tensor] = None,
        mri: Optional[torch.Tensor] = None,
        vitals: Optional[torch.Tensor] = None,
        labs: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extracts normalized alignment representation z_modal in R^{B, embed_dim}
        for a given modality stream using dedicated modality-specific projectors.
        """
        out = self.forward(
            cxr=cxr, ct=ct, mri=mri, vitals=vitals, labs=labs,
            batch_size=batch_size, apply_drop_mod=False
        )
        z_shared = out["shared_latent"]
        return self.align_projectors(modality, z_shared)

    def predict_zeroshot(
        self,
        task: str,
        classifier: Any,
        cxr: Optional[torch.Tensor] = None,
        ct: Optional[torch.Tensor] = None,
        mri: Optional[torch.Tensor] = None,
        vitals: Optional[torch.Tensor] = None,
        labs: Optional[torch.Tensor] = None,
        modality: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes zero-shot classification against cached clinical prompt templates.
        """
        if modality is None:
            if ct is not None:
                modality = "ct"
            elif cxr is not None:
                modality = "cxr"
            elif mri is not None:
                modality = "mri"
            else:
                modality = "ehr"

        z_modal = self.encode_modality_alignment(
            modality=modality, cxr=cxr, ct=ct, mri=mri, vitals=vitals, labs=labs
        )
        return classifier.classify_with_cached(task, z_modal)


    def forward(
        self,
        cxr: Optional[torch.Tensor] = None,
        ct: Optional[torch.Tensor] = None,
        mri: Optional[torch.Tensor] = None,
        vitals: Optional[torch.Tensor] = None,
        labs: Optional[torch.Tensor] = None,
        ecg: Optional[torch.Tensor] = None,
        clinical_text: Optional[Union[torch.Tensor, List[str], str]] = None,
        text_tokens: Optional[torch.Tensor] = None,
        target_report_tokens: Optional[torch.Tensor] = None,
        ct_spacings: Optional[Tuple[float, float, float]] = None,
        mri_spacings: Optional[Tuple[float, float, float]] = None,
        vitals_delta_t: Optional[torch.Tensor] = None,
        labs_delta_t: Optional[torch.Tensor] = None,
        cxr_view: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        apply_drop_mod: bool = True
    ) -> Dict[str, Any]:
        """
        Universal forward pass accepting any subset of modalities (CXR, CT, MRI, EHR, Clinical Text, 12-Lead ECG)
        with continuous 3D physical coordinate and longitudinal temporal dynamics.
        """
        # Step 1: Encode active modalities into tokens with continuous 3D-RoPE and temporal decay
        cxr_tok = self.cxr_encoder(cxr, view_idx=cxr_view) if cxr is not None else None
        ct_tok = self.ct_encoder(ct, spacings=ct_spacings) if ct is not None else None
        mri_tok = self.mri_encoder(mri, spacings=mri_spacings) if mri is not None else None
        vitals_tok, labs_tok = self.ehr_encoder(vitals, labs, vitals_delta_t=vitals_delta_t, labs_delta_t=labs_delta_t)
        # Phase 3: 12-Lead ECG -> 16 temporal tokens [B, 16, embed_dim]
        ecg_tok = self.ecg_encoder(ecg) if ecg is not None else None
        
        # Encode clinical text if provided (either raw strings or token ID tensor)
        text_tok = None
        if text_tokens is not None:
            text_tok = self.clinical_text_encoder(text_tokens)
        elif clinical_text is not None:
            if isinstance(clinical_text, torch.Tensor):
                text_tok = self.clinical_text_encoder(clinical_text)
            elif isinstance(clinical_text, (list, tuple)):
                t_ids = self._tokenize_text(list(clinical_text))
                text_tok = self.clinical_text_encoder(t_ids)
            elif isinstance(clinical_text, str):
                t_ids = self._tokenize_text([clinical_text])
                text_tok = self.clinical_text_encoder(t_ids)

        # Step 2: Dynamic Sequence Assembly with Modality Embeddings + DropMod + Span Tracking
        packed_seq, attn_mask, modality_spans = self.token_packer(
            cxr_tok=cxr_tok,
            ct_tok=ct_tok,
            mri_tok=mri_tok,
            vitals_tok=vitals_tok,
            labs_tok=labs_tok,
            text_tok=text_tok,
            ecg_tok=ecg_tok,
            batch_size=batch_size,
            apply_drop_mod=apply_drop_mod,
            return_spans=True
        )

        # Step 3: Bidirectional Mamba SSM Token Mixing
        h = packed_seq
        for layer in self.mamba_layers:
            h = layer(h)

        # Step 4: Extract Adaptive Gated Shared Medical Latent (Tri-Modal GMU-V3)
        shared_latent, modality_gate, gate_dict = self.pooler(h, attn_mask, spans=modality_spans, return_gate=True, return_dict=True)

        # Step 5: Modality-Decoupled Predictions
        cxr_logits = self.cxr_head(shared_latent)
        ct_logits = self.ct_head(shared_latent)
        mri_logits = self.mri_head(shared_latent)
        
        # Step 6: Conditional Report Generation
        report_logits = self.report_decoder(shared_latent, target_tokens=target_report_tokens)
        
        # Step 7: Alignment representation (Modality-specific projection onto unit hypersphere)
        align_feat = self.align_projectors("shared", shared_latent)

        # Step 8: Evidential Deep Learning Prediction (Epistemic Uncertainty & Belief Masses)
        evidential_out = self.evidential_head(shared_latent)

        return {
            "shared_latent": shared_latent,
            "fused_sequence": h,
            "cxr_logits": cxr_logits,
            "ct_logits": ct_logits,
            "mri_logits": mri_logits,
            "report_logits": report_logits,
            "align_feat": align_feat,
            "evidential": evidential_out,
            "modality_gate": modality_gate.mean(dim=-1), # [B] scalar visual weight in [0, 1]
            "modality_gates": gate_dict # {"vis": [B], "ehr": [B], "text": [B]}
        }

