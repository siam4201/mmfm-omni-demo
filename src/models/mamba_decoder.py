"""
mamba_decoder.py
----------------
Hybrid Promptable State-Space (Mamba SSM) Clinical Task Decoder.

Architecture:
  - CausalMambaBlock: Unidirectional, causal Selective State-Space (S6) recurrence.
    h_t = A_bar_t * h_{t-1} + B_bar_t * x_t,  y_t = C_t * h_t + D * x_t.
  - Hybrid Output Engine:
      1. Structured Task Branch: Discrete clinical concept tokens (<BENIGN>, <MALIGNANT>,
         <PNEUMONIA>, <EFFUSION>, etc.) for exact multi-label/multi-class calibrated probabilities.
      2. Generative Task Branch: Autoregressive text generation with fixed-size recurrent state
         (avoiding Transformer KV-cache expansion with generated length).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union


class ClinicalConceptVocabulary:
    """
    Unified vocabulary mapping clinical task prompts and discrete medical concepts.
    """
    TASKS = {
        "CXR_DIAG": 0,
        "CT_NODULE": 1,
        "CT_ORGAN": 2,
        "MRI_TISSUE": 3,
        "REPORT_GEN": 4,
        "TRIAGE": 5
    }
    
    # Structured Concepts for Classification tasks
    CONCEPTS = [
        "<PAD>", "<UNK>",
        # CXR Findings (7 classes)
        "<CXR_NORMAL>", "<PNEUMONIA>", "<CARDIOMEGALY>", "<EFFUSION>", 
        "<INFILTRATE>", "<ATELECTASIS>", "<PNEUMOTHORAX>",
        # CT Nodule Concepts (2 classes)
        "<CT_BENIGN>", "<CT_MALIGNANT>",
        # CT Organ Anatomy (11 classes)
        "<CT_ORGAN_0>", "<CT_ORGAN_1>", "<CT_ORGAN_2>", "<CT_ORGAN_3>", "<CT_ORGAN_4>",
        "<CT_ORGAN_5>", "<CT_ORGAN_6>", "<CT_ORGAN_7>", "<CT_ORGAN_8>", "<CT_ORGAN_9>", "<CT_ORGAN_10>",
        # MRI Tissue Concepts (5 classes)
        "<MRI_TISSUE_0>", "<MRI_TISSUE_1>", "<MRI_TISSUE_2>", "<MRI_TISSUE_3>", "<MRI_TISSUE_4>",
        # General Status
        "<ABNORMAL>", "<ACUTE_RISK>"
    ]
    
    CONCEPT_TO_ID = {c: i for i, c in enumerate(CONCEPTS)}
    ID_TO_CONCEPT = {i: c for i, c in enumerate(CONCEPTS)}
    NUM_CONCEPTS = len(CONCEPTS)



class CausalMambaBlock(nn.Module):
    """
    Unidirectional Causal Selective State-Space (S6) Block for autoregressive decoding.
    Maintains a fixed-size recurrent state h in R^{B, d_model, d_state}.
    """
    def __init__(self, d_model: int = 256, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        
        # In projection: projects input to [d_inner] and gate [d_inner]
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # Causal 1D Convolution (padding on the left to strictly prevent lookahead)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1, # strictly causal
            groups=self.d_inner
        )
        self.d_conv = d_conv
        
        # S6 Parameter projections: Delta (input-dependent step), B (input matrix), C (output matrix)
        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
        
        # Discretized A parameter (structured state decay)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A)) # Log-parameterized for negative exponential decay
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # Out projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def _selective_scan(self, u: torch.Tensor, delta: torch.Tensor, B: torch.Tensor, C: torch.Tensor, prev_state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sequential causal S6 scan across time length L.
        u: [B, L, d_inner]
        delta: [B, L, d_inner]
        B: [B, L, d_state]
        C: [B, L, d_state]
        prev_state: [B, d_inner, d_state] or None
        Returns: (y: [B, L, d_inner], final_state: [B, d_inner, d_state])
        """
        batch_size, seq_len, d_inner = u.shape
        d_state = self.d_state
        
        A = -torch.exp(self.A_log) # [d_inner, d_state] (strictly negative decay)
        
        y_list = []
        if prev_state is not None:
            h = prev_state.clone()
        else:
            h = torch.zeros(batch_size, d_inner, d_state, device=u.device, dtype=u.dtype)
            
        for t in range(seq_len):
            u_t = u[:, t, :] # [B, d_inner]
            dt_t = delta[:, t, :] # [B, d_inner]
            B_t = B[:, t, :] # [B, d_state]
            C_t = C[:, t, :] # [B, d_state]
            
            # Discretize continuous state matrices
            # dA = exp(dt * A)
            dA = torch.exp(dt_t.unsqueeze(-1) * A.unsqueeze(0)) # [B, d_inner, d_state]
            # dB * u = (dt * B) outer u
            dB_u = (dt_t.unsqueeze(-1) * B_t.unsqueeze(1)) * u_t.unsqueeze(-1) # [B, d_inner, d_state]
            
            # Update recurrent state
            h = dA * h + dB_u # [B, d_inner, d_state]
            
            # Compute output: y = C * h
            y_t = (h * C_t.unsqueeze(1)).sum(dim=-1) # [B, d_inner]
            y_list.append(y_t)
            
        y = torch.stack(y_list, dim=1) # [B, L, d_inner]
        return y, h

    def forward(self, x: torch.Tensor, prev_state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, L, d_model]
        Returns: (out: [B, L, d_model], next_state: [B, d_inner, d_state])
        """
        residual = x
        x_norm = self.norm(x)
        B, L, D = x_norm.shape
        
        # Dual In-projection
        projected = self.in_proj(x_norm) # [B, L, 2 * d_inner]
        x_branch, z_gate = torch.chunk(projected, 2, dim=-1)
        
        # Causal convolution
        x_conv = x_branch.transpose(1, 2) # [B, d_inner, L]
        x_conv = self.conv1d(x_conv)[:, :, :L] # Trim causal padding to original length L
        x_conv = x_conv.transpose(1, 2) # [B, L, d_inner]
        x_act = F.silu(x_conv)
        
        # S6 Projections
        ssm_proj = self.x_proj(x_act) # [B, L, 2 * d_state + 1]
        dt_raw = ssm_proj[:, :, :1]
        B_mat = ssm_proj[:, :, 1:self.d_state + 1]
        C_mat = ssm_proj[:, :, self.d_state + 1:]
        delta = F.softplus(self.dt_proj(dt_raw)) # [B, L, d_inner]
        
        # Selective Scan
        y, next_state = self._selective_scan(x_act, delta, B_mat, C_mat, prev_state=prev_state)
        
        # Skip connection D * x
        y = y + x_act * self.D.unsqueeze(0).unsqueeze(0)
        
        # Gating
        out = y * F.silu(z_gate)
        out = self.out_proj(out)
        return out + residual, next_state


class HybridPromptableMambaDecoder(nn.Module):
    """
    Unified Prompt-Conditioned Mamba SSM Clinical Decoder.
    Supports:
      1. Structured Clinical Concept Output (Exact Logits for Multi-Label/Multi-Class tasks)
      2. Generative Free-Text Output (Autoregressive word tokens with O(1) recurrent state)
    """
    def __init__(
        self,
        embed_dim: int = 256,
        num_layers: int = 3,
        d_state: int = 16,
        text_vocab_size: int = 4096
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab = ClinicalConceptVocabulary()
        
        # Learned Task-Prompt Embeddings: [TASK: CXR_DIAG], [TASK: CT_NODULE], [TASK: MRI_TISSUE], etc.
        self.task_prompt_embeddings = nn.Parameter(torch.randn(len(self.vocab.TASKS), 1, embed_dim) * 0.02)
        
        # Generative Text Vocabulary Embedding
        self.text_embed = nn.Embedding(text_vocab_size, embed_dim)
        
        # Stacked Causal Mamba SSM Layers
        self.layers = nn.ModuleList([
            CausalMambaBlock(d_model=embed_dim, d_state=d_state)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        
        # Dual-Branch Output Heads
        # 1. Structured Concept Head (Maps decoder latent to discrete medical concept logits)
        self.concept_head = nn.Linear(embed_dim, self.vocab.NUM_CONCEPTS)
        
        # 2. Generative Text Head (Maps decoder latent to subword/word tokens)
        self.text_head = nn.Linear(embed_dim, text_vocab_size, bias=False)
        self.text_head.weight = self.text_embed.weight # Weight tying for efficiency

    def get_task_prompt_embedding(self, task_name: str, batch_size: int) -> torch.Tensor:
        task_id = self.vocab.TASKS.get(task_name.upper(), 0)
        task_emb = self.task_prompt_embeddings[task_id].expand(batch_size, -1, -1) # [B, 1, embed_dim]
        return task_emb

    def forward_sequence(
        self,
        prefix_tokens: torch.Tensor,
        generated_tokens: Optional[torch.Tensor] = None,
        states: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Propagates sequence through Causal Mamba decoder.
        prefix_tokens: [B, L_prefix, embed_dim] (Task Prompt + Multimodal Encoder tokens)
        generated_tokens: [B, L_gen, embed_dim] or None
        states: List of recurrent states per layer, each [B, d_inner, d_state]
        """
        if generated_tokens is not None:
            seq = torch.cat([prefix_tokens, generated_tokens], dim=1)
        else:
            seq = prefix_tokens
            
        next_states = []
        x = seq
        for i, layer in enumerate(self.layers):
            prev_s = states[i] if states is not None else None
            x, s = layer(x, prev_state=prev_s)
            next_states.append(s)
            
        out = self.final_norm(x)
        return out, next_states

    def predict_structured_task(
        self,
        task_name: str,
        multimodal_latent: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Structured Prediction Route:
        Given a task prompt and the multimodal representation z_shared,
        returns calibrated classification probabilities over clinical concept tokens.
        """
        B = multimodal_latent.shape[0]
        task_emb = self.get_task_prompt_embedding(task_name, B) # [B, 1, embed_dim]
        # Condition on task prompt + multimodal representation
        latent_tok = multimodal_latent.unsqueeze(1) # [B, 1, embed_dim]
        prefix = torch.cat([task_emb, latent_tok], dim=1) # [B, 2, embed_dim]
        
        decoder_out, _ = self.forward_sequence(prefix)
        # Use final output token for classification
        summary_latent = decoder_out[:, -1, :] # [B, embed_dim]
        concept_logits = self.concept_head(summary_latent) # [B, NUM_CONCEPTS]
        
        # Extract task-specific concept probabilities
        results = {"raw_concept_logits": concept_logits}
        
        if "CXR" in task_name:
            # 7 CXR Findings
            cxr_ids = [self.vocab.CONCEPT_TO_ID[c] for c in [
                "<CXR_NORMAL>", "<PNEUMONIA>", "<CARDIOMEGALY>", "<EFFUSION>",
                "<INFILTRATE>", "<ATELECTASIS>", "<PNEUMOTHORAX>"
            ]]
            results["task_logits"] = concept_logits[:, cxr_ids]
            results["probs"] = F.softmax(results["task_logits"], dim=-1)
            
        elif "ORGAN" in task_name or "CT_ORGAN" in task_name:
            # 11 Anatomical Organ Classes (OrganMNIST3D)
            organ_ids = [self.vocab.CONCEPT_TO_ID[f"<CT_ORGAN_{i}>"] for i in range(11)]
            results["task_logits"] = concept_logits[:, organ_ids]
            results["probs"] = F.softmax(results["task_logits"], dim=-1)

        elif "NODULE" in task_name or "CT_NODULE" in task_name or "CT" in task_name:
            # Benign vs Malignant
            ct_ids = [self.vocab.CONCEPT_TO_ID["<CT_BENIGN>"], self.vocab.CONCEPT_TO_ID["<CT_MALIGNANT>"]]
            results["task_logits"] = concept_logits[:, ct_ids]
            results["probs"] = F.softmax(results["task_logits"], dim=-1)

            
        elif "MRI" in task_name:
            # 5 Tissue Classes
            mri_ids = [self.vocab.CONCEPT_TO_ID[f"<MRI_TISSUE_{i}>"] for i in range(5)]
            results["task_logits"] = concept_logits[:, mri_ids]
            results["probs"] = F.softmax(results["task_logits"], dim=-1)
            
        return results

    @torch.no_grad()
    def generate_clinical_text(
        self,
        prompt_task: str,
        multimodal_latent: torch.Tensor,
        max_new_tokens: int = 32,
        start_token_id: int = 1, # <START>
        end_token_id: int = 2     # <EOS>
    ) -> torch.Tensor:
        """
        Autoregressive Free-Text Generation Route:
        Maintains a fixed-size recurrent state h in R^{B, d_inner, d_state}
        without storing a growing KV-cache.
        """
        B = multimodal_latent.shape[0]
        device = multimodal_latent.device
        task_emb = self.get_task_prompt_embedding(prompt_task, B)
        latent_tok = multimodal_latent.unsqueeze(1)
        prefix = torch.cat([task_emb, latent_tok], dim=1) # [B, 2, embed_dim]
        
        # Initial forward pass to compute starting recurrent state from prefix
        _, states = self.forward_sequence(prefix)
        
        generated_token_ids = [torch.full((B, 1), start_token_id, dtype=torch.long, device=device)]
        
        # Autoregressive generation loop
        for step in range(max_new_tokens):
            cur_token = generated_token_ids[-1] # [B, 1]
            cur_token_emb = self.text_embed(cur_token) # [B, 1, embed_dim]
            
            # Step forward through causal Mamba with fixed recurrent state
            next_states = []
            x = cur_token_emb
            for i, layer in enumerate(self.layers):
                x, s = layer(x, prev_state=states[i])
                next_states.append(s)
            states = next_states # Update recurrent states (fixed-size in memory)
            
            out = self.final_norm(x) # [B, 1, embed_dim]
            logits = self.text_head(out[:, -1, :]) # [B, vocab_size]
            next_token = logits.argmax(dim=-1, keepdim=True) # [B, 1]
            generated_token_ids.append(next_token)
            
        return torch.cat(generated_token_ids[1:], dim=1) # [B, max_new_tokens]
