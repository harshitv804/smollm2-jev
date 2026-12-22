"""Clef-style Joint-Schema Decision Head using Gated SDPA Attention and SwiGLU."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import HeadConfig
from encoder import EncodedRecord


class GatedMultiHeadSDPA(nn.Module):
    """Multi-head SDPA with an input-dependent sigmoid gate applied right after SDPA."""

    def __init__(self, width: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert width % num_heads == 0, f"width ({width}) must be divisible by num_heads ({num_heads})"
        self.width = width
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.dropout = dropout

        self.query_proj = nn.Linear(width, width, bias=False)
        self.key_proj = nn.Linear(width, width, bias=False)
        self.value_proj = nn.Linear(width, width, bias=False)
        self.gate_proj = nn.Linear(width, width, bias=True)
        self.output_proj = nn.Linear(width, width, bias=False)

    def forward(self, query_inputs: torch.Tensor, key_value_inputs: torch.Tensor) -> torch.Tensor:
        batch_size, query_len, _ = query_inputs.shape
        kv_len = key_value_inputs.size(1)

        queries = self.query_proj(query_inputs).view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        keys = self.key_proj(key_value_inputs).view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.value_proj(key_value_inputs).view(batch_size, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_output = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, query_len, self.width)

        # Elementwise query-dependent sigmoid gate right after SDPA, before output projection
        attn_gate = torch.sigmoid(self.gate_proj(query_inputs))
        return self.output_proj(attn_output * attn_gate)


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.dropout(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class EvidenceRoutingBlock(nn.Module):
    """Cross-attends candidate option queries against all prompt hidden states via SDPA."""

    def __init__(self, width: int, num_heads: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.cross_attention = GatedMultiHeadSDPA(width, num_heads, dropout=dropout)

        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = SwiGLUFFN(width, ffn_dim, width, dropout=dropout)

    def forward(self, option_queries: torch.Tensor, prompt_memory: torch.Tensor) -> torch.Tensor:
        option_queries = option_queries + self.cross_attention(
            self.query_norm(option_queries),
            self.memory_norm(prompt_memory),
        )
        return option_queries + self.ffn(self.ffn_norm(option_queries))


class CrossFieldReasoningBlock(nn.Module):
    """Self-attention across fields followed by cross-attention to prompt memory via SDPA."""

    def __init__(self, width: int, num_heads: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn_norm = nn.LayerNorm(width)
        self.self_attention = GatedMultiHeadSDPA(width, num_heads, dropout=dropout)

        self.cross_attn_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.cross_attention = GatedMultiHeadSDPA(width, num_heads, dropout=dropout)

        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = SwiGLUFFN(width, ffn_dim, width, dropout=dropout)

    def forward(self, field_vectors: torch.Tensor, prompt_memory: torch.Tensor) -> torch.Tensor:
        normed_fields = self.self_attn_norm(field_vectors)
        field_vectors = field_vectors + self.self_attention(normed_fields, normed_fields)
        field_vectors = field_vectors + self.cross_attention(
            self.cross_attn_norm(field_vectors),
            self.memory_norm(prompt_memory),
        )
        return field_vectors + self.ffn(self.ffn_norm(field_vectors))


class JointSchemaHead(nn.Module):
    """Maps backbone `last_hidden_state` and span bookmarks to per-option decision logits."""

    def __init__(self, hidden_size: int, cfg: HeadConfig | None = None) -> None:
        super().__init__()
        cfg = cfg or HeadConfig()
        width = cfg.width

        self.backbone_hidden_norm = nn.LayerNorm(hidden_size)
        self.prompt_memory_proj = nn.Linear(hidden_size, width, bias=False)
        self.question_proj = nn.Linear(hidden_size, width, bias=False)
        self.option_question_proj = nn.Linear(hidden_size, width, bias=False)
        self.global_summary_proj = nn.Linear(hidden_size, width, bias=False)
        self.option_context_proj = nn.Linear(hidden_size, width, bias=False)
        self.option_lexical_proj = nn.Linear(hidden_size, width, bias=False)
        self.question_type_embedding = nn.Embedding(3, width)  # 0=noul, 1=choice, 2=score

        self.evidence_routing_blocks = nn.ModuleList(
            [EvidenceRoutingBlock(width, cfg.num_heads, cfg.ffn_dim, cfg.dropout) for _ in range(cfg.routing_layers)]
        )
        self.option_summary_norm = nn.LayerNorm(width)

        self.cross_field_blocks = nn.ModuleList(
            [CrossFieldReasoningBlock(width, cfg.num_heads, cfg.ffn_dim, cfg.dropout) for _ in range(cfg.reasoning_layers)]
        )

        self.final_field_norm = nn.LayerNorm(width)
        self.final_option_norm = nn.LayerNorm(width)
        self.pair_comparison_mlp = SwiGLUFFN(width * 4, width, out_dim=1, dropout=cfg.dropout)

        self.log_prior_scale = nn.Parameter(torch.zeros(()))
        self.log_joint_scale = nn.Parameter(torch.zeros(()))
        self.residual_gate_logit = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        records: list[EncodedRecord],
        token_embedding_weight: torch.Tensor,
    ) -> list[list[torch.Tensor]]:
        head_dtype = self.prompt_memory_proj.weight.dtype
        normed_hidden = self.backbone_hidden_norm(hidden_states.to(head_dtype))
        static_embeddings = token_embedding_weight.detach().to(device=normed_hidden.device, dtype=head_dtype)

        prior_scale = self.log_prior_scale.clamp(max=math.log(100.0)).exp()
        joint_scale = self.log_joint_scale.clamp(max=math.log(100.0)).exp()
        joint_gate = torch.sigmoid(self.residual_gate_logit)

        batch_logits: list[list[torch.Tensor]] = []

        for batch_idx, record in enumerate(records):
            seq_len = int(attention_mask[batch_idx].sum().item())
            prompt_hidden = normed_hidden[batch_idx, :seq_len]
            prompt_memory = self.prompt_memory_proj(prompt_hidden).unsqueeze(0)
            global_summary = prompt_hidden[-1]

            question_vectors = torch.stack(
                [prompt_hidden[s:e].mean(dim=0) for s, e in record.question_spans]
            )
            question_type_ids = torch.tensor(record.question_types, device=prompt_hidden.device, dtype=torch.long)

            option_queries_per_question: list[torch.Tensor] = []
            option_lexical_per_question: list[torch.Tensor] = []
            option_counts: list[int] = []

            for q_idx, opt_spans in enumerate(record.option_spans):
                option_context = torch.stack([prompt_hidden[s:e].mean(dim=0) for s, e in opt_spans])
                option_lexical = torch.stack(
                    [static_embeddings[input_ids[batch_idx, s:e]].mean(dim=0) for s, e in opt_spans]
                )
                option_lexical_per_question.append(option_lexical)
                option_counts.append(len(opt_spans))

                option_queries_per_question.append(
                    self.option_context_proj(option_context)
                    + self.option_lexical_proj(option_lexical)
                    + self.option_question_proj(question_vectors[q_idx]).unsqueeze(0)
                )

            routed_options = torch.cat(option_queries_per_question, dim=0).unsqueeze(0)
            for routing_block in self.evidence_routing_blocks:
                routed_options = routing_block(routed_options, prompt_memory)
            routed_options_per_question = torch.split(routed_options[0], option_counts, dim=0)

            base_field_vectors = self.question_proj(question_vectors)
            option_summaries: list[torch.Tensor] = []
            for base_field, q_routed_opts in zip(base_field_vectors, routed_options_per_question):
                attn_scores = (q_routed_opts @ base_field) / math.sqrt(q_routed_opts.size(-1))
                attn_weights = torch.softmax(attn_scores.float(), dim=0).to(q_routed_opts.dtype)
                option_summaries.append((attn_weights.unsqueeze(-1) * q_routed_opts).sum(dim=0))

            field_vectors = (
                base_field_vectors
                + self.option_summary_norm(torch.stack(option_summaries))
                + self.global_summary_proj(global_summary).unsqueeze(0)
                + self.question_type_embedding(question_type_ids)
            ).unsqueeze(0)

            for reasoning_block in self.cross_field_blocks:
                field_vectors = reasoning_block(field_vectors, prompt_memory)
            field_vectors = self.final_field_norm(field_vectors[0])

            record_logits: list[torch.Tensor] = []
            for q_idx, (field_vec, opt_lexical, opt_routed) in enumerate(
                zip(field_vectors, option_lexical_per_question, routed_options_per_question)
            ):
                question_anchor = F.normalize((question_vectors[q_idx] + global_summary).float(), dim=-1)
                lexical_prior_logits = prior_scale * (F.normalize(opt_lexical.float(), dim=-1) @ question_anchor)

                normed_opts = self.final_option_norm(opt_routed)
                repeated_field = field_vec.unsqueeze(0).expand_as(normed_opts)
                cosine_score = F.cosine_similarity(repeated_field.float(), normed_opts.float(), dim=-1)

                pair_features = torch.cat(
                    [repeated_field, normed_opts, repeated_field * normed_opts, (repeated_field - normed_opts).abs()],
                    dim=-1,
                )
                mlp_score = self.pair_comparison_mlp(pair_features).squeeze(-1).float()
                record_logits.append(lexical_prior_logits + joint_gate * (joint_scale * cosine_score + mlp_score))

            batch_logits.append(record_logits)

        return batch_logits


def decision_distill_loss(
    batch_logits: list[list[torch.Tensor]],
    records: list[EncodedRecord],
    brier_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Soft cross-entropy + soft Brier loss in float32 for teacher-distilled probabilities."""
    ce_terms: list[torch.Tensor] = []
    brier_terms: list[torch.Tensor] = []
    correct_count = 0
    total_count = 0

    for record_logits, record in zip(batch_logits, records):
        assert record.targets is not None, f"Record {record.record_id!r} has no targets"
        for logits, target_probs in zip(record_logits, record.targets):
            logits_f32 = logits.float()
            target_f32 = torch.tensor(target_probs, device=logits_f32.device, dtype=torch.float32)

            log_probs = F.log_softmax(logits_f32, dim=-1)
            probs = log_probs.exp()

            ce_terms.append(-(target_f32 * log_probs).sum())
            brier_terms.append(((probs - target_f32) ** 2).sum())

            correct_count += int(probs.argmax().item() == target_f32.argmax().item())
            total_count += 1

    mean_ce = torch.stack(ce_terms).mean()
    mean_brier = torch.stack(brier_terms).mean()
    total_loss = mean_ce + brier_weight * mean_brier

    return total_loss, {
        "loss": total_loss.item(),
        "soft_ce": mean_ce.item(),
        "brier": mean_brier.item(),
        "acc": correct_count / max(total_count, 1),
    }


def logits_to_predictions(
    batch_logits: list[list[torch.Tensor]],
    records: list[EncodedRecord],
) -> list[list[dict[str, float]]]:
    """Convert raw logits into {option_label: probability} dicts."""
    return [
        [
            {
                label: round(prob, 4)
                for label, prob in zip(labels, torch.softmax(logits.detach().float(), dim=-1).tolist())
            }
            for logits, labels in zip(record_logits, record.option_labels)
        ]
        for record_logits, record in zip(batch_logits, records)
    ]
