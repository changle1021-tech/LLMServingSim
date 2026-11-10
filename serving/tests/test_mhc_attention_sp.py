"""Communication and row domains through generate_trace, with synthetic timings."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from profiler.core.moe_deployment import MoeTarget
from serving.core import moe_execution, trace_generator as trace
from serving.core.memory_model import MemoryModel
from serving.core.request import Batch, Request
from serving.core.utils import get_architecture, get_config


GLM = 'zai-org/GLM-5.3-Flash'
DEEPSEEK = 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
TP_GATHER = 'ALLGATHER:1,0'
TP_SCATTER = 'REDUCESCATTER:1,0'


@pytest.fixture
def generate(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, '_variant_root', lambda hw, model, variant: tmp_path / model)
    monkeypatch.setattr(trace, '_perf_db_cache', {})

    # Exercise native MoE routing and dispatch with deterministic component timings.
    def component_table(root, *, target, expected):
        target = MoeTarget(**target)
        contract = dict(expected, input_dtype='torch.bfloat16', topk_weights_dtype='torch.float32',
                        topk_ids_dtype='torch.int32', gate_weight_bytes=1, expert_weight_bytes=1)
        return SimpleNamespace(target=target, contract=contract, components=target.components,
                               independent_assignments=True, execution_mode=Mock(return_value='eager'),
                               local_ns=Mock(return_value=1), expert_ns=Mock(return_value=2))

    monkeypatch.setattr(moe_execution, 'component_index', lambda root: {})
    monkeypatch.setattr(moe_execution, 'MoeComponentTable', component_table)

    def run(model, tokens, *, counts=(), tp=2, rank=0, idle=False, omit=()):
        root = tmp_path / model
        catalog = get_architecture(model)['catalog']
        for degree in {1, tp}:
            folder = root / f'tp{degree}'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'dense.csv').write_text('layer,tokens,time_us\n' + ''.join(
                f'{name},{n},{10 * degree + n}\n' for name in catalog['dense']
                if name not in omit for n in range(1, 7)))
            (folder / 'per_sequence.csv').write_text('layer,sequences,time_us\n' + ''.join(
                f'{name},1,1\n' for name in catalog['per_sequence']))
            (folder / 'attention.csv').write_text('layer,prefill_chunk,kv_prefill,n_decode,kv_decode,time_us\n'
                + ''.join(f'{name},{tokens},1,0,0,1\n' for name in catalog['attention']))
            if 'linear_attention' in catalog:
                (folder / 'linear_attention.csv').write_text('layer,prefill_tokens,n_decode,time_us\n'
                    + ''.join(f'{name},{tokens},0,1\n' for name in catalog['linear_attention']))
        meta = {}
        if model == DEEPSEEK:
            meta['engram_execution'] = {'per_tp': {str(tp): dict(tp=tp, dp=len(counts),
                sequence_parallel=True, wkv_tp_size=1, effective_edp_size=1)}}
        (root / 'meta.yaml').write_text(yaml.safe_dump(meta))
        batch = Batch(0, model, tokens, 0, [tokens], [0], 1, 0, [tokens], [0], [], 0, 0)
        if not idle:
            batch.requests.append(Request(0, model, tokens, tokens + 1, 0, 0))
        return trace.generate_trace(
            batch, 'test', tp, 1, tp, tp * max(len(counts), 1), dp_rank=rank,
            dp_token_counts=counts, dp_sum_total_len=sum(counts), dp_min_total_len=min(counts, default=0),
            tp_dim=[True, False], ep_dim=[True, True], inputs_root=str(tmp_path),
            placement={'default': {'weights': 'LOCAL'}, 'layer': {}}).rows
    return run


@pytest.mark.parametrize('counts,rank,idle', [((3, 4), 0, False), ((3, 4), 1, False), ((1, 3), 0, True)])
def test_glm_attention_sp(generate, counts, rank, idle):
    tokens = counts[rank]
    rows = generate(GLM, tokens, counts=counts, rank=rank, idle=idle)
    names = [row[0] for row in rows]
    config = get_config(GLM)
    width = config['hidden_size'] * 2
    shard = (tokens + 1) // 2
    padded = tokens % 2 != 0
    prologue = ['embedding', 'sp_input_padding', 'mhc_expand'] if padded else ['embedding', 'mhc_expand']
    assert names[:len(prologue)] == prologue
    assert rows[names.index('mhc_expand')][3] == str(shard * width)
    assert names.count('kda_in_proj') == 34
    assert names.count('mla_in_proj') == 11
    assert names.count('sp_output_padding') == (45 if padded else 0)
    for i, name in enumerate(names):
        if name in ('kda_in_proj', 'mla_in_proj'):
            assert names[i - 1] in ('mhc_pre', 'mhc_fused_post_pre')
            assert rows[i - 1][8:10] == (TP_GATHER, str(shard * width))
            assert rows[i][3] == str(tokens * width)
        if name in ('kda_o_proj', 'mla_o_proj'):
            boundary = i + int(padded)
            if padded:
                assert rows[i][8] == 'NONE'
                assert names[boundary] == 'sp_output_padding'
            assert rows[boundary][8:10] == (TP_SCATTER, str(shard * 2 * width))
            assert names[boundary + 1] == 'mhc_fused_post_pre'
            assert rows[boundary + 1][8] == 'NONE'
        if name == 'down_proj':
            assert rows[i][1] == str((10 + shard) * 1000)  # TP1 weights on local rows
            assert rows[i][5] == str(config['hidden_size'] * config['intermediate_size'])
            assert rows[i][8] == 'NONE'
        if name == 'moe_gate_routing':
            assert rows[i][3] == str(shard * width)
        if name == 'moe_experts':
            assert rows[i][3] == str(sum((n + 1) // 2 * 2 for n in counts) * width)
    assert sum(row[8] == TP_GATHER for row in rows if len(row) > 1) == 46 + int(not idle)
    assert names.count('EXPERT END NONE 0') == 42
    assert rows[names.index('mhc_contract')][8:10] == (TP_GATHER, str(shard * width))
    assert rows[names.index('final_layernorm')][3] == str(tokens * width)
    assert ('lm_head' in names) == (not idle)


@pytest.mark.parametrize('tp,expected', [(1, 'NONE'), (2, 'ALLREDUCE:1,0')])
def test_glm_ordinary_tp(generate, tp, expected):
    rows = generate(GLM, 3, tp=tp)
    for row in rows:
        if row[0] in ('kda_o_proj', 'mla_o_proj', 'down_proj'):
            assert row[8] == expected
        if row[0] in ('mhc_pre', 'mhc_fused_post_pre', 'mhc_contract'):
            assert row[8] == 'NONE'
    assert all(row[0] not in ('sp_output_padding', 'sp_input_padding') for row in rows)


def test_deepseek_uses_same_attention_boundaries(generate):
    rows = generate(DEEPSEEK, 3, counts=(3, 4))
    names = [row[0] for row in rows]
    width = get_config(DEEPSEEK)['hidden_size'] * 2
    for i, name in enumerate(names):
        if name == 'input_projections':
            assert rows[i - 1][8:10] == (TP_GATHER, str(2 * width))
        if name == 'output_projections':
            assert rows[i + 1][0] == 'sp_output_padding'
            assert rows[i + 1][8:10] == (TP_SCATTER, str(4 * width))
    assert 'engram_select_rows' in names
    assert rows[names.index('final_layernorm')][8:10] == (TP_GATHER, str(2 * width))


@pytest.mark.parametrize('name', ['sp_input_padding', 'sp_output_padding', 'mla_o_proj'])
def test_refuses_partial_sp_trace(generate, name):
    with pytest.raises(ValueError, match=f'Missing {name} profile'):
        generate(GLM, 3, counts=(3, 4), omit=(name,))


def test_requires_matching_sp_moe_tables(generate, monkeypatch):
    monkeypatch.setattr(moe_execution, 'component_index', lambda root: None)
    with pytest.raises(moe_execution.MoeCoverageError, match='matching native MoE components'):
        generate(GLM, 4, counts=(4, 3))


def test_requires_kda_timing_for_selected_regime(generate, monkeypatch):
    monkeypatch.setattr(trace, '_lookup_linear_attention', lambda *args: None)
    with pytest.raises(ValueError, match='Missing kda_core profile for this SP batch regime'):
        generate(GLM, 4, counts=(4, 3))


def test_glm_sp_dense_weights_in_capacity_admission():
    cfg = get_config(GLM)
    memory = SimpleNamespace(model=GLM, config=cfg, tp_size=2, pp_size=1, ep_size=4, fp=2)
    full_width_bytes = cfg['hidden_size'] * cfg['intermediate_size']
    assert MemoryModel._layer_weight(memory, 'down_proj') == full_width_bytes
    memory.ep_size = 2
    assert MemoryModel._layer_weight(memory, 'down_proj') == full_width_bytes // 2
