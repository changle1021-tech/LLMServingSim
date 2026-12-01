"""Unit and backend tests for ns-3 multi-subflow splitting granularity."""
import csv
import json
import math
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from serving.core.config_error import ConfigError
from serving.core.ns3_config import (
    DEFAULT_MIN_SUBFLOW_BYTES,
    ns3_backend_args,
    prepare_ns3_inputs,
)


def _repo_root():
    return Path(__file__).resolve().parents[2]


def _astra_sim_dir():
    return _repo_root() / 'astra-sim'


def _ns3_binary():
    return _astra_sim_dir() / 'extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-optimized'


def _make_run_paths(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    net_cfg = tmp_path / 'network.yml'
    net_cfg.write_text('npus_count: [2]\n')
    sys_cfg = tmp_path / 'system.json'
    sys_cfg.write_text(json.dumps({
        'scheduling-policy': 'LIFO',
        'endpoint-delay': 10,
        'active-chunks-per-dimension': 1,
        'preferred-dataset-splits': 1,
        'all-reduce-implementation': ['ring'],
        'all-gather-implementation': ['ring'],
        'reduce-scatter-implementation': ['ring'],
        'all-to-all-implementation': ['ring'],
        'collective-optimization': 'localBWAware',
        'local-mem-bw': 768,
        'boost-mode': 0,
    }, indent=2) + '\n')
    mem_cfg = tmp_path / 'memory_expansion.json'
    mem_cfg.write_text(json.dumps({
        'remote_mem': {
            'memory-type': 'PER_NODE_MEMORY_EXPANSION',
            'mem-bw': 256,
            'mem-latency': 0,
            'num-devices': 1,
        }
    }, indent=2) + '\n')
    return SimpleNamespace(
        inputs_root=str(tmp_path),
        network_config=str(net_cfg),
        system_config=str(sys_cfg),
        memory_config=str(mem_cfg),
    )


def _four_rail_options(**extra):
    """2 NPUs connected through 4 parallel RDMA switches (4 interfaces per NPU)."""
    links = []
    for sw in (2, 3, 4, 5):
        links.append({'src': 0, 'dst': sw, 'bandwidth_gbps': 200, 'latency_ns': 500, 'link_class': 'rdma'})
        links.append({'src': 1, 'dst': sw, 'bandwidth_gbps': 200, 'latency_ns': 500, 'link_class': 'rdma'})
    opts = {
        'switches': [2, 3, 4, 5],
        'links': links,
        'packet_payload_size': 1000,
        'max_subflows': 0,
    }
    opts.update(extra)
    return opts


def test_min_subflow_bytes_validation_and_manifest(tmp_path):
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 500}

    # Default manifest records max(8192, packet_payload_size) and CLI omits flag.
    rp_default = _make_run_paths(tmp_path / 'default')
    opts_default = _four_rail_options()
    prepare_ns3_inputs(str(_astra_sim_dir()), rp_default, cluster, opts_default)
    manifest = json.loads((tmp_path / 'default/ns3/network_manifest.json').read_text())
    assert manifest['min_subflow_bytes'] == DEFAULT_MIN_SUBFLOW_BYTES == 8192
    cli_default = ns3_backend_args(rp_default, opts_default)
    assert '--max-subflows=0' in cli_default
    assert not any(arg.startswith('--min-subflow-bytes=') for arg in cli_default)

    # Large packet_payload_size raises the effective default floor in manifest.
    rp_jumbo = _make_run_paths(tmp_path / 'jumbo')
    opts_jumbo = _four_rail_options(packet_payload_size=16384)
    prepare_ns3_inputs(str(_astra_sim_dir()), rp_jumbo, cluster, opts_jumbo)
    manifest_jumbo = json.loads((tmp_path / 'jumbo/ns3/network_manifest.json').read_text())
    assert manifest_jumbo['min_subflow_bytes'] == 16384

    # Explicit value is validated, passed on CLI, and recorded verbatim in manifest.
    rp_explicit = _make_run_paths(tmp_path / 'explicit')
    opts_explicit = _four_rail_options(min_subflow_bytes=16384)
    prepare_ns3_inputs(str(_astra_sim_dir()), rp_explicit, cluster, opts_explicit)
    manifest_explicit = json.loads((tmp_path / 'explicit/ns3/network_manifest.json').read_text())
    assert manifest_explicit['min_subflow_bytes'] == 16384
    cli_explicit = ns3_backend_args(rp_explicit, opts_explicit)
    assert '--min-subflow-bytes=16384' in cli_explicit

    # Invalid values are rejected with ConfigError.
    for bad in (0, -1, True, '8192', 8192.5, 2**64):
        rp_bad = _make_run_paths(tmp_path / f'bad_{type(bad).__name__}_{bad}')
        with pytest.raises(ConfigError) as exc:
            prepare_ns3_inputs(
                str(_astra_sim_dir()), rp_bad, cluster,
                _four_rail_options(min_subflow_bytes=bad),
            )
        assert exc.value.path == '/ns3/min_subflow_bytes'


def _run_allgather_subflows(tmp_path, comm_size, **ns3_extra):
    from chakra.src.converter.llm_converter import LLMConverter

    binary = _ns3_binary()
    if not binary.is_file():
        pytest.skip('ns-3 backend binary is not compiled')

    rp = _make_run_paths(tmp_path / 'inputs')
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 500}
    opts = _four_rail_options(
        config={'ENABLE_COMM_TRACE': 2, 'ENABLE_NETWORK_MONITOR': 0},
        **ns3_extra,
    )
    network, logical = prepare_ns3_inputs(str(_astra_sim_dir()), rp, cluster, opts)

    workload_dir = tmp_path / 'workload'
    workload_dir.mkdir()
    workload = workload_dir / 'llm'
    rows = [
        ['collective_0', '1', 'REMOTE', '0', 'LOCAL', '0', 'REMOTE', '0', 'ALLGATHER', str(comm_size), 'NONE'],
        ['finish_1', '1', 'REMOTE', '0', 'LOCAL', '0', 'REMOTE', '0', 'NONE', '0', 'NONE'],
    ]
    LLMConverter(str(workload_dir / 'trace.txt'), str(workload), 2, 0, False).convert_rows(
        'DECODE model_parallel_NPU_group: 1', rows
    )

    cmd = [
        str(binary),
        '--workload-configuration=' + str(workload),
        '--system-configuration=' + rp.system_config,
        '--network-configuration=' + network,
        '--memory-configuration=' + rp.memory_config,
        '--logical-topology-configuration=' + logical,
        '--start-npu-ids=0,1',
    ] + ns3_backend_args(rp, opts)

    pattern = re.compile(r'sys\[(\d+)\] iteration (\d+) finished, (\d+) cycles')
    proc = subprocess.Popen(
        cmd, cwd=workload_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    finished = set()
    log_lines = []
    for line in proc.stdout:
        log_lines.append(line)
        m = pattern.search(line)
        if m:
            finished.add(int(m.group(1)))
        if 'Waiting' in line:
            proc.stdin.write('exit\n' if len(finished) == 2 else 'done\n')
            proc.stdin.flush()
    assert proc.wait() == 0, ''.join(log_lines[-30:])
    assert finished == {0, 1}

    subflow_csv = Path(rp.inputs_root) / 'ns3/output/comm_subflows.csv'
    with subflow_csv.open() as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if int(r['src']) == 0 and int(r['dst']) == 1]


def test_backend_subflow_granularity_and_packet_alignment(tmp_path):
    """Verify real AstraSimNetwork subflow count gating and packet-aligned sizing."""
    # < 2 * 8192 (4096 B, 8192 B, 16383 B) must stay unsplit (1 subflow).
    for small_size in (4096, 8192, 16383):
        sfs = _run_allgather_subflows(tmp_path / f'small_{small_size}', small_size)
        assert len(sfs) == 1
        assert int(sfs[0]['size_bytes']) == small_size

    # 16384 B (2 * 8192) -> 2 subflows, packet-aligned (1000 B pkt): 8000 + 8384 (17 pkts).
    sfs_2 = _run_allgather_subflows(tmp_path / 'two', 16384)
    sizes_2 = sorted(int(r['size_bytes']) for r in sfs_2)
    assert sizes_2 == [8000, 8384]
    assert sum(math.ceil(s / 1000) for s in sizes_2) == math.ceil(16384 / 1000)
    assert len({r['path_start'] for r in sfs_2}) == 2

    # 25000 B (3 * 8192 + 424) -> 3 subflows, packet-aligned: 8000, 8000, 9000 (25 pkts).
    sfs_3 = _run_allgather_subflows(tmp_path / 'three', 25000)
    sizes_3 = sorted(int(r['size_bytes']) for r in sfs_3)
    assert sizes_3 == [8000, 8000, 9000]
    assert sum(math.ceil(s / 1000) for s in sizes_3) == math.ceil(25000 / 1000)
    assert len({r['path_start'] for r in sfs_3}) == 3

    # 32768 B (4 * 8192) -> 4 subflows (all 4 interfaces), packet-aligned: 8000*3 + 8768 (33 pkts).
    sfs_4 = _run_allgather_subflows(tmp_path / 'four', 32768)
    sizes_4 = sorted(int(r['size_bytes']) for r in sfs_4)
    assert sizes_4 == [8000, 8000, 8000, 8768]
    assert sum(math.ceil(s / 1000) for s in sizes_4) == math.ceil(32768 / 1000)
    assert len({r['path_start'] for r in sfs_4}) == 4

    # Explicit max_subflows caps below interfaces.size() while keeping packet alignment.
    sfs_cap = _run_allgather_subflows(tmp_path / 'capped', 32768, max_subflows=2)
    assert sorted(int(r['size_bytes']) for r in sfs_cap) == [16000, 16768]
    assert len({r['path_start'] for r in sfs_cap}) == 2

    # Jumbo packet_payload_size=16384 raises the default floor to 16384 B/subflow.
    sfs_jumbo_1 = _run_allgather_subflows(tmp_path / 'jumbo_20000', 20000, packet_payload_size=16384)
    assert len(sfs_jumbo_1) == 1
    assert int(sfs_jumbo_1[0]['size_bytes']) == 20000
    sfs_jumbo_2 = _run_allgather_subflows(tmp_path / 'jumbo_32768', 32768, packet_payload_size=16384)
    assert sorted(int(r['size_bytes']) for r in sfs_jumbo_2) == [16384, 16384]

    # Explicit min_subflow_bytes=1 allows splitting below packet_payload_size with byte-even fallback.
    sfs_legacy = _run_allgather_subflows(tmp_path / 'legacy', 1000, min_subflow_bytes=1)
    assert sorted(int(r['size_bytes']) for r in sfs_legacy) == [250, 250, 250, 250]
    assert len({r['path_start'] for r in sfs_legacy}) == 4
