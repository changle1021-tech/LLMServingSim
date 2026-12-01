"""Select trace tensor sizing once, keeping batch geometry at the call site."""
from functools import partial

from .component_sizes import CONTEXTUAL_PROFILE
from .glm5_next_geometry import MODEL_TYPES as GLM5_NEXT_TYPES, logical_sizes
from .memory_model import calculate_sizes


def build_trace_sizes(ctx):
    """Return a sizing callable for the trace's fixed model/runtime contract.

    Calls accept ``(bctx, name, category, source_role=None, layer_index=None)``.
    Keep the complete batch so contextual boundaries and exact cache histories
    are available without reconstructing them from aggregate token counts.
    """
    model_type = ctx.config.get('model_type')
    if model_type in GLM5_NEXT_TYPES:
        return partial(_glm5_next_sizes, config=ctx.config,
                       tp=ctx.tp_size, ep=ctx.ep_total, sequence_parallel=ctx.attention_sequence_parallel)
    if getattr(ctx.component_sizes, 'schema', None) == CONTEXTUAL_PROFILE:
        return partial(_contextual_sizes, component_sizes=ctx.component_sizes)
    return partial(
        _ordinary_sizes, model=ctx.model, tp=ctx.tp_size, fp=ctx.fp,
        component_sizes=ctx.component_sizes,
        exact_histories=model_type == 'minimax_m3_vl',
        attention_sp=(ctx.attention_sequence_parallel
                      if model_type in ('deepseek_v41', 'deepseek_v41_text') else None),
    )


def _glm5_next_sizes(bctx, name, category, source_role=None, layer_index=None,
                     *, config, tp, ep, sequence_parallel):
    rows = bctx.lm_head_len if category == 'per_sequence' else bctx.total_len
    return logical_sizes(config, name, rows, tp, layer_index, ep=ep,
                         sequence_parallel=sequence_parallel)


def _contextual_sizes(bctx, name, category, source_role=None, layer_index=None,
                      *, component_sizes):
    return component_sizes.sizes_for(bctx, name, source_role, layer_index)


def _ordinary_sizes(bctx, name, category, source_role=None, layer_index=None,
                    *, model, tp, fp, component_sizes, exact_histories, attention_sp):
    rows = bctx.lm_head_len if category == 'per_sequence' else bctx.total_len
    if name == 'attention':
        return calculate_sizes(
            model, name, bctx.total_len,
            kv_len=bctx.kv_prefill + bctx.n_decode * bctx.kv_decode_mean,
            parallel=tp, fp=fp)
    if exact_histories and name in ('indexer', 'sparse_attention'):
        # Cap each sparse-attention history separately; the indexer scans all
        # of each history. A floored mean loses this information.
        return calculate_sizes(
            model, name, bctx.total_len,
            kv_lens=[*bctx.batch.prefill_k_list, *bctx.batch.decode_k_list],
            parallel=tp, fp=fp)
    options = {}
    if attention_sp is not None:
        options = dict(sequence_parallel=attention_sp,
                       model_rows=bctx.model_rows, layer_index=layer_index)
    return calculate_sizes(model, name, rows, parallel=tp, fp=fp,
                           component_sizes=component_sizes, **options)
