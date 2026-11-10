"""Model execution constraints resolved before loading a trace profile."""
from dataclasses import dataclass

from .glm5_next_geometry import MODEL_TYPES as GLM5_NEXT_TYPES, pipeline_handoff_bytes


@dataclass(frozen=True)
class AttentionSPLayout:
    """Catalog boundaries for one token-sharded decoder forward."""
    input_projections: tuple[str, ...]
    output_projections: tuple[str, ...]
    fused_mhc_pre: str
    shard_after: str
    local_head: tuple[str, ...]  # Gather after the last kernel in this prefix.


_V41_SP = AttentionSPLayout(
    ('input_projections',), ('output_projections',), 'mhc_shifted_post_pre',
    'engram_lookup', ('stack_post', 'hc_collapse', 'final_layernorm'))
_GLM_SP = AttentionSPLayout(
    ('kda_in_proj', 'mla_in_proj'), ('kda_o_proj', 'mla_o_proj'), 'mhc_fused_post_pre',
    'embedding', ('mhc_post', 'mhc_contract'))
ATTENTION_SP_LAYOUTS = {
    **dict.fromkeys(('deepseek_v41', 'deepseek_v41_text'), _V41_SP),
    **dict.fromkeys(GLM5_NEXT_TYPES, _GLM_SP),
}


@dataclass(frozen=True)
class DrafterExecution:
    head_layer: str
    head_pair_bytes: int
    reuse_flag: str
    reuse_layers: tuple
    embedding_layer: str = ''


@dataclass(frozen=True)
class TraceExecutionContract:
    """Activation element width and explicitly unsupported trace modes.

    An absent restriction preserves the existing trace path; it does not
    certify measured accuracy or runtime/backend support for a model.
    """
    activation_bytes: int
    unsupported_modes: tuple = ()
    pipeline_transfer_bytes: object = None
    drafter: object = None

    def validate(self, *, pp_size, num_speculative_tokens, pd_type,
                 enable_attn_offloading):
        requested = {
            'pipeline_parallel': pp_size != 1,
            'speculative_decode': bool(num_speculative_tokens),
            'prefill_decode_split': pd_type is not None,
            'attention_offload': bool(enable_attn_offloading),
        }
        for mode, reason in self.unsupported_modes:
            if requested[mode]:
                raise NotImplementedError(reason)


# The FP8 checkpoint's MLA/KDA and residual streams remain BF16. These
# restrictions describe missing trace implementations, independently of timing
# acquisition. A shared PIM object alone does not enable attention offloading.
_GLM5_NEXT_CONTRACT = TraceExecutionContract(
    activation_bytes=2,
    pipeline_transfer_bytes=pipeline_handoff_bytes,
    drafter=DrafterExecution('mtp_head', 8, 'index_share_for_mtp_iteration',
        ('indexer_wq_b_proj', 'indexer_wk_weights_proj', 'indexer_glue', 'indexer'),
        embedding_layer='mtp_embed'),
    unsupported_modes=(
        ('prefill_decode_split',
         'GLM-5.3 P/D traces need MLA cache and KDA state transfer; '
         'the current qkv_proj transfer hook matches neither path'),
        ('attention_offload',
         'GLM-5.3 attention offload needs PIM cache-traffic sizing '
         'for its pooled MLA layout'),
    ),
)
_MODEL_CONTRACTS = dict.fromkeys(GLM5_NEXT_TYPES, _GLM5_NEXT_CONTRACT)


def resolve_trace_execution(config, default_fp):
    """Select declared execution constraints, preserving other models' dtype."""
    return _MODEL_CONTRACTS.get(config.get('model_type'),
                                TraceExecutionContract(activation_bytes=default_fp))
