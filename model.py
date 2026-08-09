from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin
from transformers.modeling_outputs import ModelOutput

from layers import MLPLayers


@dataclass
class QuantizeOutput(ModelOutput):
    logits: Optional[torch.FloatTensor] = None
    lookahead_logits: Optional[torch.FloatTensor] = None
    item_recon_logits: Optional[torch.FloatTensor] = None
    aux_logits: Optional[torch.FloatTensor] = None
    rank_logits: Optional[torch.FloatTensor] = None
    seq_latents: Optional[torch.FloatTensor] = None
    seq_project_latents: Optional[torch.FloatTensor] = None
    dec_latents: Optional[torch.FloatTensor] = None
    encoder_attention_mask: Optional[torch.BoolTensor] = None


class ItemAwareDualBranchEncoder(nn.Module):
    """Explicitly model every item without discarding any SID token.

    The input is kept as ``[batch, item, SID-depth, hidden]``. A level-aware
    branch retains the SID-position-specific embedding, while an item-local
    branch applies self-attention only among the SID tokens of the same item.
    Their content-adaptive fusion is enriched with an item summary, but all L
    token states are returned.  Consequently, T5 receives ``N * L`` structured
    token states rather than a lossy one-token compression of each item.
    """

    def __init__(
        self,
        hidden_size: int,
        code_length: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by item_encoder_heads ({num_heads})."
            )

        self.hidden_size = hidden_size
        self.code_length = code_length
        self.level_embedding = nn.Embedding(code_length, hidden_size)

        local_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.local_encoder = nn.TransformerEncoder(local_layer, num_layers=num_layers)

        # Two scalar experts form a stable convex fusion instead of forcing two
        # heterogeneous signals into one unconstrained feature gate.
        self.semantic_score = nn.Linear(hidden_size, 1)
        self.collaborative_score = nn.Linear(hidden_size, 1)

        self.summary_score = nn.Linear(hidden_size, 1)
        self.summary_projection = nn.Linear(hidden_size, hidden_size)
        self.summary_gate = nn.Linear(hidden_size * 2, hidden_size)

        self.semantic_norm = nn.LayerNorm(hidden_size)
        self.local_norm = nn.LayerNorm(hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        code_embeddings: torch.Tensor,
        code_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            code_embeddings: [B, N, L, H]
            code_mask:       [B, N, L]

        Returns:
            enriched_tokens: [B, N, L, H]
            item_summaries:  [B, N, H]
            item_mask:       [B, N]
        """
        if code_embeddings.ndim != 4:
            raise ValueError(f"Expected [B,N,L,H], got {tuple(code_embeddings.shape)}")

        batch_size, num_items, code_length, hidden_size = code_embeddings.shape
        if code_length != self.code_length or hidden_size != self.hidden_size:
            raise ValueError(
                f"Expected L={self.code_length}, H={self.hidden_size}; "
                f"got L={code_length}, H={hidden_size}."
            )

        level_ids = torch.arange(code_length, device=code_embeddings.device)
        level = self.level_embedding(level_ids).view(1, 1, code_length, hidden_size)

        semantic = self.semantic_norm(code_embeddings + level)
        semantic = semantic * code_mask.unsqueeze(-1).to(semantic.dtype)

        flat_semantic = semantic.reshape(batch_size * num_items, code_length, hidden_size)
        flat_mask = code_mask.reshape(batch_size * num_items, code_length)
        valid_item = flat_mask.any(dim=-1)

        flat_enriched = torch.zeros_like(flat_semantic)
        flat_summary = torch.zeros(
            batch_size * num_items,
            hidden_size,
            dtype=semantic.dtype,
            device=semantic.device,
        )

        # Avoid all-masked Transformer rows, which can otherwise create NaNs.
        if valid_item.any():
            sem = flat_semantic[valid_item]
            mask = flat_mask[valid_item]

            local = self.local_encoder(sem, src_key_padding_mask=~mask)
            local = self.local_norm(local)

            expert_scores = torch.cat(
                [self.semantic_score(sem), self.collaborative_score(local)], dim=-1
            )
            expert_weights = F.softmax(expert_scores, dim=-1)
            fused = expert_weights[..., :1] * sem + expert_weights[..., 1:] * local
            fused = fused * mask.unsqueeze(-1).to(fused.dtype)

            summary_logits = self.summary_score(fused).squeeze(-1)
            summary_logits = summary_logits.masked_fill(~mask, torch.finfo(fused.dtype).min)
            summary_weights = F.softmax(summary_logits, dim=-1)
            summary = torch.sum(summary_weights.unsqueeze(-1) * fused, dim=1)

            broadcast_summary = self.summary_projection(summary).unsqueeze(1).expand_as(fused)
            inject_gate = torch.sigmoid(
                self.summary_gate(torch.cat([fused, broadcast_summary], dim=-1))
            )
            enriched = self.output_norm(
                fused + inject_gate * self.dropout(broadcast_summary)
            )
            enriched = enriched * mask.unsqueeze(-1).to(enriched.dtype)

            flat_enriched[valid_item] = enriched
            flat_summary[valid_item] = summary

        enriched_tokens = flat_enriched.view(
            batch_size, num_items, code_length, hidden_size
        )
        item_summaries = flat_summary.view(batch_size, num_items, hidden_size)
        item_mask = valid_item.view(batch_size, num_items)
        return enriched_tokens, item_summaries, item_mask


class CausalDepthAdapter(nn.Module):
    """A tiny causal Transformer over the generated SID prefix.

    Position d represents the state used to predict SID depth d.  The adapter
    sees only BOS and already generated coarse codes, so it is valid both under
    teacher forcing and beam search.  It replaces a cumulative sum, which treats
    all previous levels as interchangeable and can blur their roles.
    """

    def __init__(
        self,
        hidden_size: int,
        code_length: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by decoder heads ({num_heads})."
            )
        self.code_length = code_length
        self.depth_embedding = nn.Embedding(code_length, hidden_size)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.prefix_encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.fusion_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, raw_inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        steps = raw_inputs.size(1)
        if steps > self.code_length:
            raise ValueError(f"Decoder steps {steps} exceed code_length={self.code_length}.")

        depth_ids = torch.arange(steps, device=raw_inputs.device)
        marked = raw_inputs + self.depth_embedding(depth_ids).unsqueeze(0)

        causal_mask = torch.full(
            (steps, steps),
            float("-inf"),
            dtype=marked.dtype,
            device=marked.device,
        )
        causal_mask = torch.triu(causal_mask, diagonal=1)
        prefix_state = self.prefix_encoder(marked, mask=causal_mask)

        gate = torch.sigmoid(
            self.fusion_gate(torch.cat([marked, prefix_state], dim=-1))
        )
        adapted = self.output_norm(marked + gate * self.dropout(prefix_state))
        return adapted, prefix_state


class Model(nn.Module, GenerationMixin):
    """HIPSRec with token-preserving item structure and prefix-aware decoding.

    Only the recommender model is changed.  RQ-VAE, data, metrics and the
    alternating optimization protocol remain untouched.
    """

    def __init__(self, config, model, n_items, code_length=1, code_number=256):
        super().__init__()
        self.model = model
        self._supports_cache_class = getattr(model, "_supports_cache_class", False)

        self.config = model.config
        self.base_model_prefix = "model"
        self.generation_config = model.generation_config
        self.main_input_name = model.main_input_name
        self.get_encoder = model.get_encoder
        self.can_generate = lambda: True

        self.hidden_size = model.config.hidden_size
        self.semantic_hidden_size = int(config.get("semantic_hidden_size"))
        self.n_items = n_items
        self.code_length = code_length
        self.code_number = code_number
        # ETEGRec uses L-1 RQ codes plus one appended uniqueness token.
        # RQ transition compatibility is not imposed on the final position.
        self.semantic_code_length = int(
            config.get('semantic_code_length', max(1, code_length - 1))
        )
        self.num_beams = int(config["num_beams"])
        self.device = model.device

        self.use_item_structure = bool(config.get("use_item_structure", True))
        self.use_depth_decoder = bool(config.get("use_depth_decoder", True))
        self.use_transition_bias = bool(config.get("use_transition_bias", True))
        self.constrained_decode = bool(config.get("constrained_decode", True))

        self.semantic_embedding = nn.Embedding(self.n_items, self.semantic_hidden_size)
        self.semantic_embedding.requires_grad_(False)

        self.token_embeddings = nn.ModuleList(
            [nn.Embedding(self.code_number, self.hidden_size) for _ in range(self.code_length)]
        )

        item_heads = int(config.get("item_encoder_heads", model.config.num_heads))
        item_layers = int(config.get("item_encoder_layers", 2))
        item_ffn = int(config.get("item_encoder_ffn", model.config.d_ff))
        item_dropout = float(config.get("item_encoder_dropout", model.config.dropout_rate))
        self.item_encoder = ItemAwareDualBranchEncoder(
            hidden_size=self.hidden_size,
            code_length=self.code_length,
            num_heads=item_heads,
            num_layers=item_layers,
            ffn_dim=item_ffn,
            dropout=item_dropout,
        )

        # The intent token is inserted immediately after the final real history
        # token for each sample, making it a dynamic user-intent readout anchor.
        self.intent_token = nn.Parameter(torch.empty(1, 1, self.hidden_size))

        depth_heads = int(config.get("depth_decoder_heads", model.config.num_heads))
        depth_ffn = int(config.get("depth_decoder_ffn", model.config.d_ff))
        self.depth_adapter = CausalDepthAdapter(
            hidden_size=self.hidden_size,
            code_length=self.code_length,
            num_heads=depth_heads,
            ffn_dim=depth_ffn,
            dropout=float(model.config.dropout_rate),
        )

        # Each SID position transforms the decoder state using the available
        # generated prefix before matching it against that position's codebook.
        self.output_prefix_projection = nn.ModuleList(
            [nn.Linear(self.hidden_size, self.hidden_size) for _ in range(self.code_length)]
        )
        self.output_prefix_gate = nn.ModuleList(
            [nn.Linear(self.hidden_size * 2, self.hidden_size) for _ in range(self.code_length)]
        )
        self.output_norm = nn.ModuleList(
            [nn.LayerNorm(self.hidden_size) for _ in range(self.code_length)]
        )
        self.output_depth_embedding = nn.Embedding(self.code_length, self.hidden_size)
        self.output_scale = nn.Parameter(torch.ones(self.code_length))

        # Replace an unconstrained 256x256 transition table with a low-rank,
        # embedding-grounded compatibility term.  This carries the previous SID
        # semantics across levels and has far fewer opportunities to memorize.
        self.transition_projection = nn.ModuleList(
            [nn.Linear(self.hidden_size, self.hidden_size, bias=False)
             for _ in range(max(0, self.code_length - 1))]
        )
        self.transition_gate = nn.ModuleList(
            [nn.Linear(self.hidden_size * 2, 1)
             for _ in range(max(0, self.code_length - 1))]
        )

        # One-step lookahead heads share output codebooks with the normal
        # autoregressive heads and are used only for training supervision.
        self.lookahead_token_projection = nn.ModuleList(
            [nn.Linear(self.hidden_size, self.hidden_size)
             for _ in range(max(0, self.code_length - 1))]
        )
        self.lookahead_norm = nn.ModuleList(
            [nn.LayerNorm(self.hidden_size)
             for _ in range(max(0, self.code_length - 1))]
        )

        # Directly supervise the item-structure module: the summary of the most
        # recent interacted item must reconstruct all of its SID levels.
        self.item_recon_projection = nn.ModuleList(
            [nn.Linear(self.hidden_size, self.hidden_size) for _ in range(self.code_length)]
        )
        self.item_recon_norm = nn.ModuleList(
            [nn.LayerNorm(self.hidden_size) for _ in range(self.code_length)]
        )
        self.item_recon_depth = nn.Embedding(self.code_length, self.hidden_size)

        self.readout_norm = nn.LayerNorm(self.hidden_size)

        self.enc_adapter = MLPLayers(layers=[self.hidden_size, config["e_dim"]])
        self.dec_adapter = MLPLayers(
            layers=[self.hidden_size, self.semantic_hidden_size]
        )

        self._allowed_next_tokens: Optional[
            Dict[Tuple[int, ...], Tuple[int, ...]]
        ] = None

        self.apply(self._init_weights)
        nn.init.normal_(self.intent_token, mean=0.0, std=0.02)
        self._freeze_disabled_components()

    def _init_weights(self, module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _freeze_disabled_components(self) -> None:
        if not self.use_item_structure:
            self.item_encoder.requires_grad_(False)
            self.intent_token.requires_grad_(False)
            self.item_recon_projection.requires_grad_(False)
            self.item_recon_norm.requires_grad_(False)
            self.item_recon_depth.requires_grad_(False)
        if not self.use_depth_decoder:
            self.depth_adapter.requires_grad_(False)
            self.output_prefix_projection.requires_grad_(False)
            self.output_prefix_gate.requires_grad_(False)
            self.output_norm.requires_grad_(False)
            self.output_depth_embedding.requires_grad_(False)
            self.lookahead_token_projection.requires_grad_(False)
            self.lookahead_norm.requires_grad_(False)
        if not self.use_transition_bias:
            self.transition_projection.requires_grad_(False)
            self.transition_gate.requires_grad_(False)

    def parameter_is_enabled(self, name: str) -> bool:
        name = name.removeprefix("module.")
        if not self.use_item_structure and name.startswith(
            (
                "item_encoder.",
                "intent_token",
                "item_recon_projection.",
                "item_recon_norm.",
                "item_recon_depth.",
            )
        ):
            return False
        if not self.use_depth_decoder and name.startswith(
            (
                "depth_adapter.",
                "output_prefix_projection.",
                "output_prefix_gate.",
                "output_norm.",
                "output_depth_embedding.",
                "lookahead_token_projection.",
                "lookahead_norm.",
            )
        ):
            return False
        if not self.use_transition_bias and name.startswith(
            ("transition_projection.", "transition_gate.")
        ):
            return False
        return True

    def prepare_inputs_for_generation(
        self, input_ids, attention_mask=None, encoder_outputs=None, **kwargs
    ):
        return {
            "decoder_input_ids": input_ids,
            "encoder_outputs": encoder_outputs,
            "attention_mask": attention_mask,
        }

    def _shift_right(self, labels: torch.Tensor) -> torch.Tensor:
        start = torch.full(
            labels.shape[:-1] + (1,),
            self.config.decoder_start_token_id,
            dtype=labels.dtype,
            device=labels.device,
        )
        return torch.cat([start, labels[..., :-1]], dim=-1)

    def _normalise_code_input(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.ndim == 2:
            batch_size, flat_length = input_ids.shape
            if flat_length % self.code_length != 0:
                raise ValueError(
                    f"Flattened SID length {flat_length} is not divisible by code_length={self.code_length}."
                )
            code_ids = input_ids.view(batch_size, -1, self.code_length)
        elif input_ids.ndim == 3:
            code_ids = input_ids
            if code_ids.size(-1) != self.code_length:
                raise ValueError(
                    f"Expected final SID dimension {self.code_length}, got {code_ids.size(-1)}."
                )
        else:
            raise ValueError(
                f"input_ids must be [B,T] or [B,N,L], got {tuple(input_ids.shape)}"
            )

        code_mask = code_ids.ne(-1)
        inferred_item_mask = code_mask.any(dim=-1)

        if attention_mask is None:
            item_mask = inferred_item_mask
        elif attention_mask.ndim == 3:
            item_mask = attention_mask.bool().any(dim=-1) & inferred_item_mask
        elif attention_mask.ndim == 2 and attention_mask.shape == inferred_item_mask.shape:
            item_mask = attention_mask.bool() & inferred_item_mask
        elif attention_mask.ndim == 2 and attention_mask.numel() == code_mask.numel():
            item_mask = (
                attention_mask.view_as(code_mask).bool().any(dim=-1)
                & inferred_item_mask
            )
        else:
            raise ValueError(
                "attention_mask must be item-level [B,N], code-level [B,N,L], "
                "or legacy flattened [B,N*L]."
            )

        code_mask = code_mask & item_mask.unsqueeze(-1)
        safe_code_ids = code_ids.masked_fill(~code_mask, 0).long()
        return safe_code_ids, code_mask, item_mask

    def _embed_codes(self, code_ids: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [
                self.token_embeddings[level](code_ids[:, :, level])
                for level in range(self.code_length)
            ],
            dim=2,
        )

    def _append_intent_token(
        self,
        flat_tokens: torch.Tensor,
        flat_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_size = flat_tokens.shape
        pad = self.model.shared.weight[0].to(flat_tokens.dtype)
        output = pad.view(1, 1, -1).expand(batch_size, seq_len + 1, hidden_size).clone()
        output_mask = torch.zeros(
            batch_size, seq_len + 1, dtype=torch.bool, device=flat_tokens.device
        )

        output[:, :seq_len] = torch.where(
            flat_mask.unsqueeze(-1), flat_tokens, pad.view(1, 1, -1)
        )
        output_mask[:, :seq_len] = flat_mask

        intent_position = flat_mask.long().sum(dim=1)
        rows = torch.arange(batch_size, device=flat_tokens.device)
        output[rows, intent_position] = self.intent_token[0, 0]
        output_mask[rows, intent_position] = True
        return output, output_mask

    def _build_encoder_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        code_ids, code_mask, item_mask = self._normalise_code_input(
            input_ids, attention_mask
        )
        code_embeddings = self._embed_codes(code_ids)

        item_summaries: Optional[torch.Tensor] = None
        if self.use_item_structure:
            structured, item_summaries, structured_item_mask = self.item_encoder(
                code_embeddings, code_mask
            )
            item_mask = item_mask & structured_item_mask
            flat_tokens = structured.reshape(
                structured.size(0), -1, self.hidden_size
            )
            flat_mask = (
                code_mask & item_mask.unsqueeze(-1)
            ).reshape(code_mask.size(0), -1)
            inputs_embeds, encoder_attention_mask = self._append_intent_token(
                flat_tokens, flat_mask
            )
        else:
            inputs_embeds = code_embeddings.reshape(
                code_embeddings.size(0), -1, self.hidden_size
            )
            encoder_attention_mask = code_mask.reshape(code_mask.size(0), -1)
            pad = self.model.shared.weight[0].to(inputs_embeds.dtype)
            inputs_embeds = torch.where(
                encoder_attention_mask.unsqueeze(-1),
                inputs_embeds,
                pad.view(1, 1, -1),
            )

        return (
            inputs_embeds,
            encoder_attention_mask,
            item_summaries,
            code_ids,
            item_mask,
        )

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        return_attention_mask: bool = False,
    ):
        inputs_embeds, encoder_attention_mask, _, _, _ = self._build_encoder_inputs(
            input_ids, attention_mask
        )
        if return_attention_mask:
            return inputs_embeds, encoder_attention_mask
        return inputs_embeds

    def _raw_decoder_embeddings(
        self, decoder_input_ids: torch.Tensor
    ) -> torch.Tensor:
        steps = min(decoder_input_ids.size(1), self.code_length)
        decoder_input_ids = decoder_input_ids[:, :steps]
        embeddings = []
        for pos in range(steps):
            if pos == 0:
                embeddings.append(self.model.shared(decoder_input_ids[:, pos]))
            else:
                token = decoder_input_ids[:, pos].clamp(0, self.code_number - 1)
                embeddings.append(self.token_embeddings[pos - 1](token))
        return torch.stack(embeddings, dim=1)

    def _get_decoder_embeddings(
        self, decoder_input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self._raw_decoder_embeddings(decoder_input_ids)
        if not self.use_depth_decoder:
            return raw, raw
        return self.depth_adapter(raw)

    def _sequence_readout(
        self,
        encoder_hidden: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        lengths = attention_mask.long().sum(dim=1).clamp_min(1)
        if self.use_item_structure:
            # The last valid position is the learned intent token.
            index = (lengths - 1).view(-1, 1, 1).expand(
                -1, 1, encoder_hidden.size(-1)
            )
            return self.readout_norm(
                encoder_hidden.gather(dim=1, index=index).squeeze(1)
            )

        mask_f = attention_mask.unsqueeze(-1).to(encoder_hidden.dtype)
        return (encoder_hidden * mask_f).sum(dim=1) / lengths.unsqueeze(-1)

    def _compute_code_logits(
        self,
        decoder_hidden: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        prefix_state: torch.Tensor,
    ) -> torch.Tensor:
        logits_per_level = []
        steps = min(decoder_hidden.size(1), self.code_length)

        for level in range(steps):
            hidden = decoder_hidden[:, level]
            prefix = prefix_state[:, level]

            if self.use_depth_decoder:
                prefix_delta = self.output_prefix_projection[level](prefix)
                gate = torch.sigmoid(
                    self.output_prefix_gate[level](torch.cat([hidden, prefix], dim=-1))
                )
                query = self.output_norm[level](
                    hidden
                    + gate * prefix_delta
                    + self.output_depth_embedding.weight[level].view(1, -1)
                )
            else:
                query = hidden

            logits = self.output_scale[level] * torch.matmul(
                query, self.token_embeddings[level].weight.t()
            )

            if (
                self.use_transition_bias
                and level > 0
                and level < self.semantic_code_length
            ):
                previous_code = decoder_input_ids[:, level].clamp(
                    0, self.code_number - 1
                )
                previous_embedding = self.token_embeddings[level - 1](previous_code)
                transition_query = self.transition_projection[level - 1](
                    previous_embedding
                )
                transition_logits = torch.matmul(
                    transition_query,
                    self.token_embeddings[level].weight.t(),
                ) / (self.hidden_size ** 0.5)
                transition_strength = torch.sigmoid(
                    self.transition_gate[level - 1](
                        torch.cat([hidden, prefix], dim=-1)
                    )
                )
                logits = logits + transition_strength * transition_logits

            logits_per_level.append(logits)

        return torch.stack(logits_per_level, dim=1)

    def _compute_lookahead_logits(
        self,
        decoder_hidden: torch.Tensor,
        prefix_state: torch.Tensor,
        labels: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if (
            labels is None
            or not self.use_depth_decoder
            or self.code_length <= 1
            or decoder_hidden.size(1) < self.code_length
        ):
            return None

        all_logits = []
        for level in range(self.code_length - 1):
            current_code = labels[:, level].clamp(0, self.code_number - 1)
            current_embedding = self.token_embeddings[level](current_code)
            state = self.lookahead_norm[level](
                decoder_hidden[:, level]
                + prefix_state[:, level]
                + self.lookahead_token_projection[level](current_embedding)
            )
            all_logits.append(
                torch.matmul(state, self.token_embeddings[level + 1].weight.t())
            )
        return torch.stack(all_logits, dim=1)

    def _last_item_summary(
        self,
        item_summaries: Optional[torch.Tensor],
        item_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if item_summaries is None or item_mask is None:
            return None
        lengths = item_mask.long().sum(dim=1).clamp_min(1)
        index = (lengths - 1).view(-1, 1, 1).expand(
            -1, 1, item_summaries.size(-1)
        )
        return item_summaries.gather(dim=1, index=index).squeeze(1)

    def _compute_item_recon_logits(
        self, last_item_summary: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if last_item_summary is None or not self.use_item_structure:
            return None
        all_logits = []
        for level in range(self.code_length):
            query = self.item_recon_norm[level](
                self.item_recon_projection[level](last_item_summary)
                + self.item_recon_depth.weight[level].view(1, -1)
            )
            all_logits.append(
                torch.matmul(query, self.token_embeddings[level].weight.t())
            )
        return torch.stack(all_logits, dim=1)

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        labels=None,
        decoder_input_ids=None,
        decoder_inputs_embeds=None,
        encoder_outputs=None,
        **kwargs,
    ):
        item_summaries = None
        item_mask = None
        if input_ids is not None:
            (
                inputs_embeds,
                attention_mask,
                item_summaries,
                _,
                item_mask,
            ) = self._build_encoder_inputs(input_ids, attention_mask)

        if decoder_input_ids is None and labels is None:
            if inputs_embeds is not None:
                batch_size = inputs_embeds.size(0)
                device = inputs_embeds.device
            elif encoder_outputs is not None:
                batch_size = encoder_outputs.last_hidden_state.size(0)
                device = encoder_outputs.last_hidden_state.device
            else:
                raise ValueError(
                    "Cannot infer batch size without encoder input or encoder_outputs."
                )
            decoder_input_ids = torch.full(
                (batch_size, 1),
                self.config.decoder_start_token_id,
                dtype=torch.long,
                device=device,
            )
        elif decoder_input_ids is None and labels is not None:
            decoder_input_ids = self._shift_right(labels)

        if decoder_inputs_embeds is None:
            decoder_inputs_embeds, prefix_state = self._get_decoder_embeddings(
                decoder_input_ids
            )
        else:
            prefix_state = decoder_inputs_embeds

        model_outputs = self.model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds,
            output_hidden_states=True,
            encoder_outputs=encoder_outputs,
            use_cache=False,
            return_dict=True,
        )

        decoder_hidden = model_outputs.decoder_hidden_states[-1]
        code_logits = self._compute_code_logits(
            decoder_hidden, decoder_input_ids, prefix_state
        )

        encoder_hidden = model_outputs.encoder_last_hidden_state
        sequence_state = self._sequence_readout(
            encoder_hidden, attention_mask.bool()
        )
        seq_project_latents = self.enc_adapter(sequence_state)
        dec_latents = self.dec_adapter(decoder_hidden[:, 0])

        lookahead_logits = self._compute_lookahead_logits(
            decoder_hidden, prefix_state, labels
        )
        last_item_summary = self._last_item_summary(item_summaries, item_mask)
        item_recon_logits = self._compute_item_recon_logits(last_item_summary)

        return QuantizeOutput(
            logits=code_logits,
            lookahead_logits=lookahead_logits,
            item_recon_logits=item_recon_logits,
            # Backward-compatible name; the v2 trainer uses lookahead_logits.
            aux_logits=lookahead_logits,
            seq_latents=sequence_state,
            seq_project_latents=seq_project_latents,
            dec_latents=dec_latents,
            encoder_attention_mask=attention_mask.bool(),
        )

    def set_generation_codebook(
        self,
        all_item_codes: Sequence[Sequence[int]] | torch.Tensor,
        enabled: Optional[bool] = None,
    ) -> None:
        if enabled is not None:
            self.constrained_decode = bool(enabled)

        if isinstance(all_item_codes, torch.Tensor):
            codes = all_item_codes.detach().cpu().tolist()
        else:
            codes = [list(code) for code in all_item_codes]

        allowed: Dict[Tuple[int, ...], set] = defaultdict(set)
        valid_count = 0
        for code in codes:
            if len(code) != self.code_length or any(int(token) < 0 for token in code):
                continue
            valid_count += 1
            code = [int(token) for token in code]
            for depth in range(self.code_length):
                allowed[tuple(code[:depth])].add(code[depth])

        if valid_count == 0:
            raise ValueError(
                "No valid item code was found when building the generation trie."
            )
        self._allowed_next_tokens = {
            prefix: tuple(sorted(tokens)) for prefix, tokens in allowed.items()
        }

    def _apply_catalog_constraint(
        self,
        scores: torch.Tensor,
        decoder_input_ids: torch.Tensor,
    ) -> torch.Tensor:
        if not self.constrained_decode or not self._allowed_next_tokens:
            return scores

        constrained = torch.full_like(scores, torch.finfo(scores.dtype).min)
        prefixes = decoder_input_ids[:, 1:].detach().cpu().tolist()
        for row, prefix in enumerate(prefixes):
            allowed = self._allowed_next_tokens.get(tuple(int(x) for x in prefix))
            if not allowed:
                constrained[row] = scores[row]
                continue
            allowed_tensor = torch.as_tensor(
                allowed, dtype=torch.long, device=scores.device
            )
            constrained[row, allowed_tensor] = scores[row, allowed_tensor]
        return constrained

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        n_return_sequences: int = 1,
        prefix_allowed_tokens_fn=None,
    ) -> torch.Tensor:
        if n_return_sequences > self.num_beams:
            raise ValueError(
                f"n_return_sequences={n_return_sequences} exceeds num_beams={self.num_beams}."
            )
        outputs = self.my_beam_search(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.code_length + 1,
            num_beams=self.num_beams,
            num_return_sequences=n_return_sequences,
            return_score=False,
        )
        return outputs[:, 1:].reshape(
            -1, n_return_sequences, self.code_length
        )

    @torch.no_grad()
    def my_beam_search(
        self,
        input_ids,
        attention_mask,
        max_length=6,
        num_beams=1,
        num_return_sequences=1,
        return_score=False,
    ):
        batch_size = input_ids.shape[0]
        (
            input_ids,
            attention_mask,
            decoder_input_ids,
            beam_scores,
            beam_idx_offset,
        ) = self.prepare_beam_search_inputs(
            input_ids, attention_mask, batch_size, num_beams
        )

        inputs_embeds, encoder_attention_mask = self.get_input_embeddings(
            input_ids, attention_mask, return_attention_mask=True
        )
        encoder_outputs = self.get_encoder()(
            inputs_embeds=inputs_embeds,
            attention_mask=encoder_attention_mask,
            return_dict=True,
        )

        while decoder_input_ids.shape[1] < max_length:
            outputs = self.forward(
                encoder_outputs=encoder_outputs,
                attention_mask=encoder_attention_mask,
                decoder_input_ids=decoder_input_ids,
            )
            decoder_input_ids, beam_scores = self.beam_search_step(
                outputs.logits,
                decoder_input_ids,
                beam_scores,
                beam_idx_offset,
                batch_size,
                num_beams,
            )

        selection = torch.zeros(
            batch_size,
            num_beams,
            dtype=torch.bool,
            device=decoder_input_ids.device,
        )
        selection[:, :num_return_sequences] = True
        selection = selection.view(-1)

        selected_sequences = decoder_input_ids[selection]
        if return_score:
            selected_scores = beam_scores[selection] / max(
                decoder_input_ids.shape[1] - 1, 1
            )
            return selected_sequences, selected_scores
        return selected_sequences

    def prepare_beam_search_inputs(
        self, input_ids, attention_mask, batch_size, num_beams
    ):
        device = input_ids.device
        initial_decoder_input_ids = torch.full(
            (batch_size * num_beams, 1),
            self.config.decoder_start_token_id,
            device=device,
            dtype=torch.long,
        )

        beam_scores = torch.zeros(
            (batch_size, num_beams), dtype=torch.float, device=device
        )
        beam_scores[:, 1:] = -1e9
        beam_scores = beam_scores.view(batch_size * num_beams)

        beam_idx_offset = (
            torch.arange(batch_size, device=device).repeat_interleave(num_beams)
            * num_beams
        )
        input_ids = input_ids.repeat_interleave(num_beams, dim=0)
        attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)

        return (
            input_ids,
            attention_mask,
            initial_decoder_input_ids,
            beam_scores,
            beam_idx_offset,
        )

    def beam_search_step(
        self,
        logits,
        decoder_input_ids,
        beam_scores,
        beam_idx_offset,
        batch_size,
        num_beams,
    ):
        if batch_size * num_beams != logits.shape[0]:
            raise ValueError("Beam/logit batch dimension mismatch.")

        vocab_size = logits.shape[-1]
        next_token_scores = F.log_softmax(logits[:, -1], dim=-1)
        next_token_scores = self._apply_catalog_constraint(
            next_token_scores, decoder_input_ids
        )
        next_token_scores = next_token_scores + beam_scores[:, None]
        next_token_scores = next_token_scores.view(
            batch_size, num_beams * vocab_size
        )

        topk = min(2 * num_beams, next_token_scores.size(1))
        next_token_scores, next_tokens = torch.topk(
            next_token_scores, topk, dim=1, largest=True, sorted=True
        )
        next_indices = torch.div(
            next_tokens, vocab_size, rounding_mode="floor"
        )
        next_tokens = next_tokens % vocab_size

        beam_scores = next_token_scores[:, :num_beams].reshape(-1)
        beam_next_tokens = next_tokens[:, :num_beams].reshape(-1)
        beam_idx = next_indices[:, :num_beams].reshape(-1)

        decoder_input_ids = torch.cat(
            [
                decoder_input_ids[beam_idx + beam_idx_offset],
                beam_next_tokens.unsqueeze(-1),
            ],
            dim=-1,
        )
        return decoder_input_ids, beam_scores
