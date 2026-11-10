"""Action Chunking with Transformers (ACT) Policy.

Transformer CVAE architecture for human-to-robot hand pose policy learning.
Implements:
1. PointNet++ 3D geometric visual backbone (z_cloud in R^256)
2. Proprioception & kinematic velocity MLP (z_prop in R^64)
3. CVAE Encoder predicting posterior parameters (mu_z, logvar_z in R^32)
4. Transformer Decoder with learned action queries predicting action chunks (H x 10)
5. Integration with LinearNormalizer and Damped Kinematic Prior
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointnet import PointNet2Encoder
from .normalizer import LinearNormalizer


class ACTPolicy(nn.Module):
    """Transformer CVAE Policy (ACT)."""

    def __init__(
        self,
        action_dim: int = 10,
        pred_horizon: int = 8,
        cloud_dim: int = 256,
        prop_dim: int = 64,
        prop_in_dim: int = 8,
        latent_dim: int = 32,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        kl_weight: float = 1.0,
        normalizer: LinearNormalizer | None = None,
        loss_weights: tuple[float, float, float] | None = (2.0, 0.5, 3.0),
        use_residual: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.kl_weight = kl_weight
        self.normalizer = normalizer
        self.loss_weights = loss_weights
        self.use_residual = use_residual

        # 1. Feature Extractors
        self.cloud_encoder = PointNet2Encoder(in_channel=0, out_dim=cloud_dim)
        self.proprio_encoder = nn.Sequential(
            nn.Linear(prop_in_dim, prop_dim),
            nn.Mish(),
            nn.Linear(prop_dim, prop_dim),
        )

        # Projections to Transformer d_model
        self.cloud_proj = nn.Linear(cloud_dim, d_model)
        self.proprio_proj = nn.Linear(prop_dim, d_model)

        # 2. CVAE Encoder (Action Chunk + Observations -> Latent z in R^32)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.action_in_proj = nn.Linear(action_dim, d_model)
        # Position embeddings: cls (1) + obs (2: cloud, proprio) + actions (H)
        self.pos_emb_enc = nn.Parameter(torch.randn(1, 1 + 2 + pred_horizon, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)
        self.latent_mu = nn.Linear(d_model, latent_dim)
        self.latent_logvar = nn.Linear(d_model, latent_dim)

        # 3. CVAE Decoder (Observations + Latent z -> Action Chunk H x 10)
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.query_embed = nn.Parameter(torch.randn(1, pred_horizon, d_model) * 0.02)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.action_out_proj = nn.Linear(d_model, action_dim)

    def extract_features(self, cloud: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode 3D point cloud and proprioceptive state into observation tokens."""
        z_cloud = self.cloud_encoder(cloud)
        z_prop = self.proprio_encoder(proprio)
        tok_cloud = self.cloud_proj(z_cloud).unsqueeze(1)    # (B, 1, d_model)
        tok_prop = self.proprio_proj(z_prop).unsqueeze(1)     # (B, 1, d_model)
        return tok_cloud, tok_prop

    def encode_latent(
        self,
        actions: torch.Tensor,
        tok_cloud: torch.Tensor,
        tok_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """CVAE posterior encoder q(z | A, O)."""
        B = actions.shape[0]
        cls_tok = self.cls_token.expand(B, -1, -1)
        act_tok = self.action_in_proj(actions)  # (B, H, d_model)

        # Sequence: [CLS, CLOUD, PROPRIO, ACT_1, ..., ACT_H]
        enc_in = torch.cat([cls_tok, tok_cloud, tok_prop, act_tok], dim=1)
        enc_in = enc_in + self.pos_emb_enc[:, :enc_in.shape[1], :]

        enc_out = self.cvae_encoder(enc_in)
        cls_out = enc_out[:, 0, :]  # Extract [CLS] token output

        mu = self.latent_mu(cls_out)
        logvar = torch.clamp(self.latent_logvar(cls_out), min=-10.0, max=10.0)

        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar

    def decode_actions(
        self,
        z: torch.Tensor,
        tok_cloud: torch.Tensor,
        tok_prop: torch.Tensor,
    ) -> torch.Tensor:
        """CVAE decoder p(A | z, O) using chunk-parallel action queries."""
        B = z.shape[0]
        z_tok = self.latent_proj(z).unsqueeze(1)  # (B, 1, d_model)
        memory = torch.cat([tok_cloud, tok_prop, z_tok], dim=1)  # (B, 3, d_model)

        tgt = self.query_embed.expand(B, -1, -1)  # (B, H, d_model)
        dec_out = self.transformer_decoder(tgt, memory)
        pred_actions = self.action_out_proj(dec_out)  # (B, H, action_dim)
        return pred_actions

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        kl_weight_override: float | None = None,
        return_dict: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute training loss for a batch: weighted L1 reconstruction + KL divergence."""
        actions = batch["action"]  # (B, H, 10)
        if self.normalizer is not None:
            actions = self.normalizer.normalize(actions)

        device = actions.device
        tok_cloud, tok_prop = self.extract_features(batch["cloud"], batch["proprio"])
        z, mu, logvar = self.encode_latent(actions, tok_cloud, tok_prop)
        pred_actions = self.decode_actions(z, tok_cloud, tok_prop)

        # 1. Weighted Reconstruction Loss
        if self.loss_weights is not None:
            w_pos, w_rot, w_ap = self.loss_weights
            weights = torch.tensor(
                [w_pos, w_pos, w_pos, w_rot, w_rot, w_rot, w_rot, w_rot, w_rot, w_ap],
                device=device,
                dtype=actions.dtype,
            ).view(1, 1, 10)
            recon_loss = (F.l1_loss(pred_actions, actions, reduction="none") * weights).mean()
        else:
            recon_loss = F.l1_loss(pred_actions, actions)

        # 2. Analytic KL Divergence Loss
        klds = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        total_kld = klds.sum(dim=-1).mean()  # Sum over latent dims, average over batch

        beta = kl_weight_override if kl_weight_override is not None else self.kl_weight
        total_loss = recon_loss + beta * total_kld

        if return_dict:
            loss_dict = {
                "loss": total_loss.item(),
                "recon_loss": recon_loss.item(),
                "kl_loss": total_kld.item(),
                "beta": beta,
            }
            return total_loss, loss_dict
        return total_loss

    @torch.no_grad()
    def predict_action(
        self,
        cloud: torch.Tensor,
        proprio: torch.Tensor,
        sample_latent: bool = False,
    ) -> torch.Tensor:
        """Predict continuous physical action chunk in real physical units."""
        if cloud.ndim == 2:
            cloud = cloud.unsqueeze(0)
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)

        device = cloud.device
        B = cloud.shape[0]

        tok_cloud, tok_prop = self.extract_features(cloud, proprio)

        # Test-time latent: zero vector (mode of N(0, I)) or standard normal sample
        if sample_latent:
            z = torch.randn(B, self.latent_dim, device=device, dtype=tok_cloud.dtype)
        else:
            z = torch.zeros(B, self.latent_dim, device=device, dtype=tok_cloud.dtype)

        pred_actions = self.decode_actions(z, tok_cloud, tok_prop)

        # Denormalize
        if self.normalizer is not None:
            pred_actions = self.normalizer.denormalize(pred_actions)

        # Add Kinematic Prior if residual learning is enabled
        if self.use_residual and proprio.shape[-1] >= 5:
            v_t = proprio[:, 2:5]
            gamma = 0.88
            kin_prior = torch.zeros_like(pred_actions)
            kin_prior[:, :, 3:9] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device, dtype=pred_actions.dtype
            )
            for h in range(self.pred_horizon):
                decay_sum = sum(gamma ** k for k in range(h + 1))
                kin_prior[:, h, :3] = v_t * decay_sum
            pred_actions = kin_prior + pred_actions

        return pred_actions
