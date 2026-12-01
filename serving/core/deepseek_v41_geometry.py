"""Logical tensor and cache geometry for DeepSeek V4.1."""

MODEL_TYPES = frozenset(('deepseek_v41', 'deepseek_v41_text'))
BOUNDARIES = frozenset(('engram_hash', 'engram_lookup', 'input_projections',
    'qkv_norm', 'q_b_proj', 'swa_rope_cache', 'compress_state_norm',
    'compressed_cache_write', 'indexer_prepare', 'indexer_attention'))


def pipeline_handoff_bytes(config, rows):
    """Deferred mHC state across PP boundaries: hidden, residual streams, post and comb."""
    if type(rows) is not int or rows < 0:
        raise ValueError('V4.1 pipeline rows must be a nonnegative integer')
    h = config['hidden_size']
    hc = config['hc_mult']
    return rows * ((1 + hc) * h * 2 + (hc + hc * hc) * 4)


def _mla_token_bytes(config, kv_fp):
    head_dim = config['head_dim']
    rope_dim = config.get('qk_rope_head_dim') or 0
    if kv_fp == 1:
        nope_dim = max(head_dim - rope_dim, 0)
        scales = (nope_dim + 63) // 64
        # FP8 NoPE + BF16 RoPE + block scales + pad (584 B for 512/64).
        return nope_dim + rope_dim * 2 + scales + (1 if scales % 2 else 0)
    return (head_dim + rope_dim) * kv_fp


def cache_bytes(config, tokens, kv_fp=1, *, num_spec_tokens=0, layer_range=None):
    """Return ``(token_cache_bytes, fixed_sequence_bytes)`` across V4.1 layers.

    Global compressed KV and indexer caches live on ``kv_source_layer_ids``
    (replicated across TP, compressed by ``compress_ratios``). SWA KV is
    bounded by ``sliding_window`` per layer and held alongside private
    compressor ring buffers as fixed per-sequence capacity.
    """
    if type(tokens) is not int or tokens < 0:
        raise ValueError('V4.1 cached tokens must be a nonnegative integer')
    if type(num_spec_tokens) is not int or num_spec_tokens < 0:
        raise ValueError('V4.1 speculative tokens must be a nonnegative integer')
    num_layers = config['num_hidden_layers']
    start, end = (0, num_layers) if layer_range is None else layer_range
    window = config.get('sliding_window') or 128
    ratios = config['compress_ratios']
    sources = [layer for layer in config['kv_source_layer_ids'] if start <= layer < end]
    index_sources = set(config['index_source_layer_ids'])
    idx_dim = config.get('index_head_dim') or 0
    mla_width = _mla_token_bytes(config, kv_fp)
    idx_width = (idx_dim + (idx_dim // 128) * 4) if idx_dim else 0

    token_bytes = 0
    ring_sources = 0
    for layer in sources:
        ratio = max(int(ratios[layer]), 1)
        if ratio > 1:
            ring_sources += 1
        if tokens > 0:
            comp_tokens = (tokens + ratio - 1) // ratio
            token_bytes += comp_tokens * (mla_width + (idx_width if layer in index_sources else 0))

    stage_layers = max(end - start, 0)
    swa_cap = stage_layers * window * mla_width
    ring_bytes = ring_sources * (8 + num_spec_tokens) * 2 * config['head_dim'] * 4
    return token_bytes, swa_cap + ring_bytes


def prefix_chunk_bytes(config, chunk_tokens, kv_fp=1):
    """Lower-tier (CPU/CXL) host chunk bytes for ``chunk_tokens`` V4.1 tokens.

    Includes compressed global KV + indexer entries for ``chunk_tokens`` plus
    the SWA boundary window tail required to resume cleanly from the chunk end.
    """
    global_bytes, _ = cache_bytes(config, chunk_tokens, kv_fp)
    window = min(chunk_tokens, config.get('sliding_window') or 128)
    swa_tail = config['num_hidden_layers'] * window * _mla_token_bytes(config, kv_fp)
    return global_bytes + swa_tail


def pim_attention_io_bytes(config, tp, fp=2):
    """Per-decode-request NPU<->PIM activation transfer bytes (Q write, O read)."""
    heads = config['num_attention_heads']
    if heads % tp:
        raise ValueError('V4.1 attention heads must divide TP')
    local_q = (heads // tp) * config['head_dim']
    return local_q * fp, 0, local_q * fp


def pim_effective_kv_len(config, seq_len, layer_index=None):
    """Effective KV span scanned by V4.1 decode attention on PIM."""
    window = config.get('sliding_window') or 128
    topk = config.get('index_topk') or 0
    if layer_index is not None:
        ratio = config['compress_ratios'][layer_index]
        if ratio == 0:
            return min(seq_len, window)
        return min(seq_len, window) + min((seq_len + ratio - 1) // ratio, topk)
    return min(seq_len, window + topk)


def mtp_weight_bytes(config, tp=1, ep=1, fp=2):
    """Per-rank weight bytes for one V4.1 MTP/DSpark drafter module."""
    h = config['hidden_size']
    d = config['head_dim']
    q = config['q_lora_rank']
    heads = config['num_attention_heads']
    groups = config['o_groups']
    o_rank = config['o_lora_rank']
    vocab = ((config['vocab_size'] + 63) // 64) * 64
    local_q = (heads // tp) * d
    # Norms + 2h->h projection + shared head + compressed_reuse attention + experts.
    wrapper = 3 * h * fp + 2 * h * h * fp + (vocab // tp) * h * fp
    attn = (h * (q + d) * fp + (q + d) * fp + q * local_q * fp
            + ((heads * d // groups) * (groups * o_rank // tp)
               + (groups * o_rank // tp) * h) * fp)
    experts = config.get('dspark_n_routed_experts', config.get('n_routed_experts', 0))
    shared = config.get('n_shared_experts', 0)
    moe_w = config.get('moe_intermediate_size', h)
    # FP4 experts (0.5 B/elem) or weight dtype fallback.
    quant = config.get('quantization_config') or {}
    expert_b = 0.5 if quant.get('expert_dtype') == 'fp4' else 1
    routed_w = moe_w if ep > 1 else moe_w // tp
    moe = int(h * experts * fp + (experts // max(ep, 1)) * 3 * h * routed_w * expert_b
              + shared * 3 * h * (moe_w // tp) * fp)
    return wrapper + attn + moe


def logical_sizes(config, name, rows, tp, fp, layer_index):
    """Do not infer packed storage or sparse cache traffic from logical shapes.

    Cache occupancy comes from the native arena. Parameters of quantized
    operators may be replaced with observed weight and scale bytes at emission.
    """
    if type(rows) is not int or rows < 0 or type(tp) is not int or tp < 1:
        raise ValueError('Invalid V4.1 token rows or TP size')
    if name in ('engram_hash', 'engram_lookup'):
        # NgramHashState emits int32 [tokens, layers, hash_columns]. The
        # NVIDIA table lookup stages BF16 rows; CPU storage is counted apart.
        heads = (config['engram_max_ngram_size']-1)*config['engram_n_heads']
        n = len(config['engram_layer_ids']) * rows * heads
        if name == 'engram_hash':
            return 16*rows, 0, 4*n  # int64 token IDs and positions
        return 4*n, 0, n*config['engram_head_dim']*fp

    if (type(layer_index) is not int
            or not 0 <= layer_index < config['num_hidden_layers']):
        raise ValueError('V4.1 attention sizing requires the decoder layer index')
    h, d, q, heads = (config[key] for key in
                       ('hidden_size', 'head_dim', 'q_lora_rank', 'num_attention_heads'))
    if heads % tp:
        raise ValueError('V4.1 attention heads must divide TP')
    local_q = heads//tp*d
    kv_source = layer_index in config['kv_source_layer_ids']
    index_source = layer_index in config['index_source_layer_ids']
    ratio = config['compress_ratios'][layer_index]
    ih, idim = config['index_n_heads'], config['index_head_dim']
    score_cols = d*(1+int(ratio > 1)) if kv_source else 0

    if name == 'input_projections':
        # Replicated fused Q/KV, compressor score and indexer weight GEMMs.
        weights = h*(q+d+score_cols+(ih if index_source else 0))*fp
        out = rows*((q+d+(ih if index_source else 0))*fp + score_cols*4)
        return rows*h*fp, weights, out
    if name == 'qkv_norm':
        return rows*(q+d)*fp, (q+d)*fp, rows*(q+d)*fp
    if name == 'q_b_proj':
        return rows*q*fp, q*local_q*fp, rows*local_q*fp
    if name == 'swa_rope_cache':
        return rows*((local_q+d)*fp+8), 0, rows*local_q*fp
    if name in ('compress_state_norm', 'compressed_cache_write'):
        if not kv_source or ratio not in (1, 2):
            raise ValueError('V4.1 compressor runs only on a compressed KV source')
        if name == 'compress_state_norm':
            return rows*(score_cols*4+8), d*fp, rows*d*fp
        # insert_cache writes native state and returns no activation tensor.
        return rows*(d*fp+8), 0, 0
    if name == 'indexer_prepare':
        if not index_source:
            raise ValueError('V4.1 indexer preparation requires an index source')
        input_width = q + ih + (d if kv_source else 0)
        weights = q*ih*idim + ((d+1)*idim if kv_source else 0)
        # Logical upper bound: the short-context branch can skip query work.
        return rows*(input_width*fp+8), weights*fp, rows*(ih*idim*fp+ih*4)
    if name == 'indexer_attention':
        index_query = (ih*idim*fp+ih*4) if index_source else 0
        return rows*(local_q*fp+index_query), (heads//tp)*4, rows*local_q*fp
    raise ValueError(f'Unknown V4.1 logical boundary: {name}')
