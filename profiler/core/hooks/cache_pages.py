"""Physical page allocation shared by synthetic requests and KV preparation."""


def allocate_counts(counts_by_group, num_blocks):
    """Group-major contiguous allocations from one physical pool, reserving 0.

    Return request-major tuple-of-group block IDs, matching NewRequestData.
    Counts include every group's actual physical page need, not a token proxy.
    """
    if type(num_blocks) is not int or num_blocks < 2 or not counts_by_group:
        raise ValueError('A shared cache pool with a reserved null block is required')
    n_requests = len(counts_by_group[0])
    if not n_requests or any(len(row) != n_requests for row in counts_by_group):
        raise ValueError('Inconsistent group/request page counts')
    if any(type(n) is not int or n < 1 for row in counts_by_group for n in row):
        raise ValueError('Positive integer page counts required')
    required = sum(sum(row) for row in counts_by_group)
    if required + 1 > num_blocks:
        raise ValueError(f'Shared cache capacity exceeded: {required} assigned + 1 null > {num_blocks}')
    result = [[] for _ in range(n_requests)]
    cursor = 1
    for row in counts_by_group:
        for request, count in enumerate(row):
            result[request].append(list(range(cursor, cursor + count)))
            cursor += count
    return [tuple(groups) for groups in result]


def effective_mamba_cache_mode(cache_config) -> str:
    """Resolve the effective Mamba state cache mode across vLLM versions.

    vLLM 0.35 (PR #63830) removed ``CacheConfig.mamba_cache_mode`` and
    automatically selects aligned checkpointing when prefix caching is enabled
    and single-slot uncached state when prefix caching is disabled. Older
    releases expose ``cache_config.mamba_cache_mode`` explicitly.
    """
    mode = getattr(cache_config, 'mamba_cache_mode', None)
    if mode is not None:
        return str(mode)
    return 'align' if getattr(cache_config, 'enable_prefix_caching', False) else 'none'


def group_layer_specs(group):
    """Return the installed vLLM group's cache spec for each local layer."""
    if hasattr(group, 'kv_cache_specs'):
        return group.kv_cache_specs
    spec = group.kv_cache_spec
    if hasattr(spec, 'kv_cache_specs'):
        return spec.kv_cache_specs
    return dict.fromkeys(group.layer_names, spec)


def allocate_shot_blocks(shot, runner):
    """Size synthetic block tables with the installed cache manager policy."""
    from vllm.v1 import kv_cache_interface
    from vllm.v1.kv_cache_interface import MambaSpec

    fixed_specs = tuple(
        spec for name in ('CircularBufferSpec', 'KpoolTailSpec')
        if (spec := getattr(kv_cache_interface, name, None)) is not None
    )
    cache = runner.kv_cache_config
    counts = []
    for group in cache.kv_cache_groups:
        specs = tuple(group_layer_specs(group).values())
        if getattr(group, 'host_resident', False):
            raise ValueError('Synthetic profiling requires device-resident cache groups')
        group_size = getattr(group, 'max_num_blocks_per_req', None)
        if group_size is not None and any(isinstance(spec, MambaSpec) for spec in specs):
            mode = effective_mamba_cache_mode(runner.vllm_config.cache_config)
            if mode != 'none':
                raise ValueError(f'Unsupported synthetic Mamba state cache mode: {mode}')
        per_request = []
        for new_tokens, history in shot.requests:
            if (type(new_tokens) is not int or type(history) is not int
                    or new_tokens < 1 or history < 0):
                raise ValueError('Invalid synthetic request geometry')
            if group_size is not None:
                per_request.append(group_size(runner.vllm_config, new_tokens + history))
                continue
            needs = []
            for spec in specs:
                size = int(spec.block_size)
                if size < 1:
                    raise ValueError('Invalid group cache block size')
                count = (new_tokens + history + size - 1) // size
                if isinstance(spec, MambaSpec):
                    mode = effective_mamba_cache_mode(runner.vllm_config.cache_config)
                    extra = int(spec.num_speculative_blocks)
                    if extra < 0:
                        raise ValueError('Invalid speculative state count')
                    if mode == 'none':
                        count = 1 + extra
                    elif mode == 'all':
                        count += extra
                    else:
                        # align needs sparse/null historical entries and checkpoint
                        # placement. Prefix-disabled profiler boots use none.
                        raise ValueError(f'Unsupported synthetic Mamba state cache mode: {mode}')
                elif isinstance(spec, fixed_specs):
                    # A ring is resident for the request lifetime; its block
                    # size is capacity, not a sequence-position page span.
                    count = spec.max_num_blocks_per_req(
                        runner.vllm_config, new_tokens + history)
                needs.append(count)
            per_request.append(max(needs))
        counts.append(per_request)
    return allocate_counts(counts, int(cache.num_blocks))


def assigned_group_spans(requests, groups, num_blocks):
    """Validate disjoint group spans, IDs in range, and the actual total budget."""
    spans, seen = [], set()
    for index, _group in enumerate(groups):
        pages = [p for request in requests for p in request.block_ids[index]]
        if any(type(page) is not int for page in pages):
            raise ValueError('Physical cache IDs must be integers')
        if (not pages or pages[0] < 1 or pages[-1] >= num_blocks
                or pages != list(range(pages[0], pages[0] + len(pages)))):
            raise ValueError('Assigned cache pages must form a non-null in-range group span')
        if seen.intersection(pages):
            raise ValueError('Synthetic cache groups alias physical pages')
        seen.update(pages)
        spans.append((pages[0], len(pages)))
    if len(seen) + 1 > num_blocks:
        raise ValueError('Assigned shared-pool pages exceed capacity')
    return spans


def select_pages(cache, axis, first_block, count, num_blocks):
    """Select the actual physical span, including backend-subdivided blocks.

    The caller obtains axis from the existing backend/logical-layout resolver.
    For recurrent state, axis=0 and cache.shape[0]=num_blocks.
    """
    if (type(first_block) is not int or type(count) is not int or
            first_block < 1 or count < 1 or first_block + count > num_blocks):
        raise ValueError('Invalid physical page span')
    if cache.shape[axis] % num_blocks:
        raise ValueError('Backend block count is not a multiple of manager blocks')
    factor = cache.shape[axis] // num_blocks
    if factor < 1:
        raise ValueError('No physical cache blocks')
    return cache.narrow(axis, first_block * factor, count * factor)
