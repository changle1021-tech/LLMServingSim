"""Unit tests for v2 ns-3 runtime link fault injection (UT-01 .. UT-09)."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from serving.core.ns3_config import prepare_ns3_inputs
from serving.core.ns3_faults import (
    LEGACY_FAULTS_ERROR,
    MAX_EVENTS_LIMIT,
    check_legacy_faults,
    has_active_fault_injection,
    prepare_fault_injection,
    warn_if_ignored_on_backend,
)


def _sample_edges():
    return {
        (0, 2): (200_000_000_000, 1000.0, 0.0, 'rdma'),
        (0, 3): (200_000_000_000, 1000.0, 0.0, 'rdma'),
        (1, 2): (200_000_000_000, 1000.0, 0.0, 'rdma'),
        (1, 3): (200_000_000_000, 1000.0, 0.0, 'rdma'),
    }


def _make_run_paths(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    net_cfg = tmp_path / 'network.yml'
    net_cfg.write_text('npus_count: [2]\n')
    return SimpleNamespace(inputs_root=str(tmp_path), network_config=str(net_cfg))


def _base_options(fault_injection=None, config=None):
    opts = {
        'switches': [2, 3],
        'links': [
            {'src': 0, 'dst': 2, 'bandwidth_gbps': 200, 'latency_ns': 1000},
            {'src': 0, 'dst': 3, 'bandwidth_gbps': 200, 'latency_ns': 1000},
            {'src': 1, 'dst': 2, 'bandwidth_gbps': 200, 'latency_ns': 1000},
            {'src': 1, 'dst': 3, 'bandwidth_gbps': 200, 'latency_ns': 1000},
        ],
    }
    if fault_injection is not None:
        opts['fault_injection'] = fault_injection
    if config is not None:
        opts['config'] = config
    return opts


def _astra_sim_dir():
    return str(Path(__file__).resolve().parents[2] / 'astra-sim')


def test_ut01_legacy_ns3_faults_rejected(tmp_path):
    """UT-01: legacy v1 ns3.faults raises ValueError with migration hint."""
    with pytest.raises(ValueError, match='ns3.fault_injection'):
        check_legacy_faults({'faults': []})
    run_paths = _make_run_paths(tmp_path)
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 1000}
    opts = _base_options()
    opts['faults'] = [{'type': 'loss', 'link': [0, 2], 't_start_ns': 100, 'error_rate': 0.01}]
    with pytest.raises(ValueError) as exc:
        prepare_ns3_inputs(_astra_sim_dir(), run_paths, cluster, opts)
    assert LEGACY_FAULTS_ERROR in str(exc.value)


def test_ut02_non_ns3_backend_warns(caplog):
    """UT-02: non-ns3 backend logs WARNING for active fault_injection and skips silently when disabled."""
    active_ns3 = {
        'fault_injection': {
            'enabled': True,
            'faults': [{
                'id': 'f0',
                'target': {'link': [0, 2]},
                'effect': {'type': 'loss', 'error_rate': 0.01},
                'schedule': {'mode': 'window', 'start_ns': 100},
            }],
        },
    }
    with caplog.at_level(logging.WARNING):
        warned = warn_if_ignored_on_backend(active_ns3, 'analytical')
    assert warned is True
    assert any('ns3.fault_injection is ignored under --network-backend analytical' in r.message for r in caplog.records)

    caplog.clear()
    disabled_ns3 = {'fault_injection': {'enabled': False, 'faults': active_ns3['fault_injection']['faults']}}
    with caplog.at_level(logging.WARNING):
        warned_off = warn_if_ignored_on_backend(disabled_ns3, 'analytical')
    assert warned_off is False
    assert not caplog.records

    # ns3 backend does not warn
    with caplog.at_level(logging.WARNING):
        assert warn_if_ignored_on_backend(active_ns3, 'ns3') is False
    assert not caplog.records


def test_ut02_enabled_switches(tmp_path):
    """UT-02: global enabled=False produces zero files/RTO; per-rule enabled=False skips only that rule."""
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 1000}

    # Global enabled=False
    rp1 = _make_run_paths(tmp_path / 'disabled_global')
    fi_off = {
        'enabled': False,
        'faults': [{
            'id': 'f0',
            'target': {'link': [0, 2]},
            'effect': {'type': 'loss', 'error_rate': 0.01},
            'schedule': {'mode': 'window', 'start_ns': 100},
        }],
    }
    assert not has_active_fault_injection({'fault_injection': fi_off})
    cfg_path, _ = prepare_ns3_inputs(_astra_sim_dir(), rp1, cluster, _base_options(fault_injection=fi_off))
    assert not (tmp_path / 'disabled_global' / 'ns3' / 'faults.txt').exists()
    cfg_text = Path(cfg_path).read_text()
    assert 'IB_TIMEOUT' not in cfg_text
    assert 'FAULT_FILE' not in cfg_text

    # Per-rule enabled=False
    rp2 = _make_run_paths(tmp_path / 'disabled_rule')
    fi_partial = {
        'enabled': True,
        'faults': [
            {
                'id': 'skip_me',
                'enabled': False,
                'target': {'link': [0, 2]},
                'effect': {'type': 'loss', 'error_rate': 0.05},
                'schedule': {'mode': 'window', 'start_ns': 100},
            },
            {
                'id': 'keep_me',
                'target': {'link': [1, 3], 'direction': 'forward'},
                'effect': {'type': 'loss', 'error_rate': 0.001},
                'schedule': {'mode': 'window', 'start_ns': 200},
            },
        ],
    }
    assert has_active_fault_injection({'fault_injection': fi_partial})
    prepare_ns3_inputs(_astra_sim_dir(), rp2, cluster, _base_options(fault_injection=fi_partial))
    lines = (tmp_path / 'disabled_rule' / 'ns3' / 'faults.txt').read_text().splitlines()
    assert lines == ['200 keep_me inject loss forward 1 3 0.001 0']


def test_ut03_bandwidth_validation_and_ecn_map(tmp_path):
    """UT-03: bandwidth_gbps vs scale mutual exclusion + ECN map auto-completion."""
    edges = _sample_edges()
    # Both or neither rejected
    for eff in [
        {'type': 'bandwidth'},
        {'type': 'bandwidth', 'bandwidth_gbps': 20, 'scale': 0.1},
        {'type': 'bandwidth', 'bandwidth_gbps': 0},
        {'type': 'bandwidth', 'scale': -0.5},
    ]:
        with pytest.raises(ValueError):
            prepare_fault_injection({
                'faults': [{
                    'id': 'bad_bw',
                    'target': {'link': [0, 2]},
                    'effect': eff,
                    'schedule': {'start_ns': 100},
                }],
            }, edges, 2, [2, 3])

    # Valid abs + scale populate ECN maps
    rp = _make_run_paths(tmp_path)
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 1000}
    fi = {
        'faults': [
            {
                'id': 'bw_abs',
                'target': {'link': [0, 2], 'direction': 'both'},
                'effect': {'type': 'bandwidth', 'bandwidth_gbps': 25},
                'schedule': {'start_ns': 100, 'duration_ns': 400},
            },
            {
                'id': 'bw_scale',
                'target': {'link': [1, 3], 'direction': 'forward'},
                'effect': {'type': 'bandwidth', 'scale': 0.1},
                'schedule': {'start_ns': 200},
            },
        ],
    }
    cfg_path, _ = prepare_ns3_inputs(_astra_sim_dir(), rp, cluster, _base_options(fault_injection=fi))
    cfg_text = Path(cfg_path).read_text()
    assert '25000000000' in cfg_text
    assert '20000000000' in cfg_text


def test_ut04_delay_and_jitter_validation():
    """UT-04: delay_ns vs scale mutual exclusion; recover resets base delay and jitter=0."""
    edges = _sample_edges()
    plan = prepare_fault_injection({
        'faults': [
            {
                'id': 'd_abs',
                'target': {'link': [0, 2], 'direction': 'both'},
                'effect': {'type': 'delay', 'delay_ns': 50000, 'jitter_ns': 10000},
                'schedule': {'start_ns': 100, 'end_ns': 500},
            },
            {
                'id': 'd_scale',
                'target': {'link': [3, 1], 'direction': 'forward'},
                'effect': {'type': 'delay', 'scale': 25.5},
                'schedule': {'start_ns': 200},
            },
        ],
    }, edges, 2, [2, 3])
    assert plan.events == [
        (100, 'd_abs', 'inject', 'delay', 'both', 0, 2, 50000, 10000),
        (200, 'd_scale', 'inject', 'delay', 'forward', 3, 1, 25500, 0),
        (500, 'd_abs', 'recover', 'delay', 'both', 0, 2, 1000, 0),
    ]
    for eff in [
        {'type': 'delay'},
        {'type': 'delay', 'delay_ns': 5000, 'scale': 2.0},
        {'type': 'delay', 'delay_ns': -1},
        {'type': 'delay', 'delay_ns': 5000, 'jitter_ns': -1},
        {'type': 'delay', 'scale': 0},
    ]:
        with pytest.raises(ValueError):
            prepare_fault_injection({
                'faults': [{
                    'target': {'link': [0, 2]},
                    'effect': eff,
                    'schedule': {'start_ns': 100},
                }],
            }, edges, 2, [2, 3])


def test_ut05_down_modes_and_directions():
    """UT-05: down(hard)+forward rejected; down(blackhole) allows both & forward."""
    edges = _sample_edges()
    with pytest.raises(ValueError, match='blackhole'):
        prepare_fault_injection({
            'faults': [{
                'target': {'link': [0, 2], 'direction': 'forward'},
                'effect': {'type': 'down', 'mode': 'hard'},
                'schedule': {'start_ns': 100},
            }],
        }, edges, 2, [2, 3])

    plan = prepare_fault_injection({
        'faults': [
            {
                'id': 'bh_fwd',
                'target': {'link': [2, 0], 'direction': 'forward'},
                'effect': {'type': 'down', 'mode': 'blackhole'},
                'schedule': {'start_ns': 100, 'duration_ns': 50},
            },
            {
                'id': 'bh_both',
                'target': {'link': [1, 3], 'direction': 'both'},
                'effect': {'type': 'down', 'mode': 'blackhole'},
                'schedule': {'start_ns': 200},
            },
        ],
    }, edges, 2, [2, 3])
    assert plan.events == [
        (100, 'bh_fwd', 'inject', 'blackhole', 'forward', 2, 0, 0, 0),
        (150, 'bh_fwd', 'recover', 'blackhole', 'forward', 2, 0, 0, 0),
        (200, 'bh_both', 'inject', 'blackhole', 'both', 1, 3, 0, 0),
    ]


def test_ut06_schedule_window_and_periodic():
    """UT-06: window end_ns/duration_ns & periodic count/until_ns mutual exclusion and max_events."""
    edges = _sample_edges()
    # Periodic with count
    p1 = prepare_fault_injection({
        'faults': [{
            'id': 'flap',
            'target': {'link': [0, 2]},
            'effect': {'type': 'down', 'mode': 'hard'},
            'schedule': {'mode': 'periodic', 'start_ns': 1000, 'on_duration_ns': 50, 'period_ns': 200, 'count': 3},
        }],
    }, edges, 2, [2, 3])
    assert [(e[0], e[2]) for e in p1.events] == [
        (1000, 'inject'), (1050, 'recover'),
        (1200, 'inject'), (1250, 'recover'),
        (1400, 'inject'), (1450, 'recover'),
    ]
    assert p1.manifest['faults'][0]['expanded_windows'] == 3

    # Periodic with until_ns truncation
    p2 = prepare_fault_injection({
        'faults': [{
            'id': 'flap_u',
            'target': {'link': [0, 2]},
            'effect': {'type': 'loss', 'error_rate': 0.01},
            'schedule': {'mode': 'periodic', 'start_ns': 1000, 'on_duration_ns': 50, 'period_ns': 200, 'until_ns': 1420},
        }],
    }, edges, 2, [2, 3])
    assert [e[0] for e in p2.events] == [1000, 1050, 1200, 1250, 1400, 1420]

    # Invalid schedules
    for sched in [
        {'mode': 'window', 'start_ns': 100, 'end_ns': 200, 'duration_ns': 100},
        {'mode': 'window', 'start_ns': 100, 'end_ns': 100},
        {'mode': 'window', 'start_ns': 100, 'duration_ns': 0},
        {'mode': 'periodic', 'start_ns': 100, 'on_duration_ns': 50, 'period_ns': 50, 'count': 2},
        {'mode': 'periodic', 'start_ns': 100, 'on_duration_ns': 50, 'period_ns': 200},
        {'mode': 'periodic', 'start_ns': 100, 'on_duration_ns': 50, 'period_ns': 200, 'count': 2, 'until_ns': 500},
        {'mode': 'periodic', 'start_ns': 0, 'on_duration_ns': 1, 'period_ns': 2, 'count': 100},
    ]:
        with pytest.raises(ValueError):
            prepare_fault_injection({
                'max_events': 10,
                'faults': [{
                    'target': {'link': [0, 2]},
                    'effect': {'type': 'loss', 'error_rate': 0.01},
                    'schedule': sched,
                }],
            }, edges, 2, [2, 3])

    # max_events upper bound [1, 10_000_000]
    for bad_max in (0, MAX_EVENTS_LIMIT + 1):
        with pytest.raises(ValueError, match='max_events'):
            prepare_fault_injection({'max_events': bad_max, 'faults': []}, edges, 2, [2, 3])


def test_ut07_five_axis_conflicts_and_ordering():
    """UT-07: 5-axis x directed_edge disjointness; blackhole+loss allowed; recover before inject."""
    edges = _sample_edges()
    # Allowed: opposite forward loss + concurrent blackhole + back-to-back bandwidth
    plan = prepare_fault_injection({
        'faults': [
            {
                'id': 'loss_fwd',
                'target': {'link': [0, 2], 'direction': 'forward'},
                'effect': {'type': 'loss', 'error_rate': 0.01},
                'schedule': {'start_ns': 100, 'end_ns': 500},
            },
            {
                'id': 'loss_rev',
                'target': {'link': [2, 0], 'direction': 'forward'},
                'effect': {'type': 'loss', 'error_rate': 0.02},
                'schedule': {'start_ns': 100, 'end_ns': 500},
            },
            {
                'id': 'bh_same',
                'target': {'link': [0, 2], 'direction': 'forward'},
                'effect': {'type': 'down', 'mode': 'blackhole'},
                'schedule': {'start_ns': 200, 'end_ns': 300},
            },
            {
                'id': 'bw_1',
                'target': {'link': [0, 2], 'direction': 'forward'},
                'effect': {'type': 'bandwidth', 'scale': 0.5},
                'schedule': {'start_ns': 100, 'end_ns': 400},
            },
            {
                'id': 'bw_2',
                'target': {'link': [0, 2], 'direction': 'forward'},
                'effect': {'type': 'bandwidth', 'scale': 0.2},
                'schedule': {'start_ns': 400, 'end_ns': 600},
            },
        ],
    }, edges, 2, [2, 3])
    at_400 = [e for e in plan.events if e[0] == 400]
    assert [(e[1], e[2]) for e in at_400] == [('bw_1', 'recover'), ('bw_2', 'inject')]

    # Overlap on same axis + same direction must fail naming both fault IDs
    with pytest.raises(ValueError, match=r"loss_both.*loss_uni|loss_uni.*loss_both"):
        prepare_fault_injection({
            'faults': [
                {
                    'id': 'loss_both',
                    'target': {'link': [0, 2], 'direction': 'both'},
                    'effect': {'type': 'loss', 'error_rate': 0.01},
                    'schedule': {'start_ns': 100, 'end_ns': 500},
                },
                {
                    'id': 'loss_uni',
                    'target': {'link': [2, 0], 'direction': 'forward'},
                    'effect': {'type': 'loss', 'error_rate': 0.02},
                    'schedule': {'start_ns': 200},
                },
            ],
        }, edges, 2, [2, 3])


def test_ut08_partition_policy_and_rto_conflict(caplog):
    """UT-08: on_partition warn vs error; rto + ns3.config IB_* conflict rejected."""
    edges = {
        (0, 2): (200_000_000_000, 1000.0, 0.0, 'supernode'),
        (1, 2): (200_000_000_000, 1000.0, 0.0, 'supernode'),
    }
    fi = {
        'on_partition': 'warn',
        'faults': [{
            'id': 'cut02',
            'target': {'link': [0, 2]},
            'effect': {'type': 'down', 'mode': 'hard'},
            'schedule': {'start_ns': 100, 'duration_ns': 50},
        }],
    }
    with caplog.at_level(logging.WARNING):
        plan = prepare_fault_injection(fi, edges, 2, [2])
    assert plan.active
    assert any('supernode' in r.message and 'cut02' in r.message for r in caplog.records)

    fi_err = dict(fi, on_partition='error')
    with pytest.raises(ValueError, match='supernode'):
        prepare_fault_injection(fi_err, edges, 2, [2])

    # RTO conflict with ns3.config.IB_TIMEOUT
    with pytest.raises(ValueError, match='IB_TIMEOUT'):
        prepare_fault_injection(
            {'rto': {'enabled': True, 'ib_timeout': 14}, 'faults': []},
            edges, 2, [2], config_overrides={'IB_TIMEOUT': 12},
        )


def test_cross_tier_fallback_disabled_by_default(caplog):
    """Same-tier routing lock: supernode cut partitions when allow_cross_tier_fallback=False (default)."""
    # 2 NPUs connected via supernode switch 2 AND rdma switch 3
    edges = {
        (0, 2): (900_000_000_000, 400.0, 0.0, 'supernode'),
        (1, 2): (900_000_000_000, 400.0, 0.0, 'supernode'),
        (0, 3): (200_000_000_000, 500.0, 0.0, 'rdma'),
        (1, 3): (200_000_000_000, 500.0, 0.0, 'rdma'),
    }
    fi_default = {
        'on_partition': 'error',
        'faults': [{
            'id': 'sn_cut',
            'target': {'link': [0, 2]},
            'effect': {'type': 'down', 'mode': 'hard'},
            'schedule': {'start_ns': 100, 'duration_ns': 50},
        }],
    }
    # Default allow_cross_tier_fallback=False: supernode cut is a same-tier partition!
    with pytest.raises(ValueError, match='same-tier NPU endpoints.*supernode'):
        prepare_fault_injection(fi_default, edges, 2, [2, 3])

    # Default with on_partition=warn logs warning and emits FAULT_ALLOW_CROSS_TIER_FALLBACK=0
    fi_warn = dict(fi_default, on_partition='warn')
    with caplog.at_level(logging.WARNING):
        plan_default = prepare_fault_injection(fi_warn, edges, 2, [2, 3])
    assert plan_default.config_settings['FAULT_ALLOW_CROSS_TIER_FALLBACK'] == '0'
    assert plan_default.manifest['allow_cross_tier_fallback'] is False
    assert any('same-tier NPU endpoints' in r.message for r in caplog.records)

    # Opt-in allow_cross_tier_fallback=True permits falling back from supernode to rdma
    fi_opt_in = dict(fi_default, allow_cross_tier_fallback=True)
    plan_opt = prepare_fault_injection(fi_opt_in, edges, 2, [2, 3])
    assert plan_opt.config_settings['FAULT_ALLOW_CROSS_TIER_FALLBACK'] == '1'
    assert plan_opt.manifest['allow_cross_tier_fallback'] is True


def test_ut09_nine_column_protocol_and_manifest(tmp_path):
    """UT-09: 9-column faults.txt, config.txt keys, target.links, and manifest format."""
    rp = _make_run_paths(tmp_path)
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 1000}
    fi = {
        'enabled': True,
        'seed': 42,
        'on_partition': 'warn',
        'pump_window_ns': 500000,
        'rto': {'enabled': True, 'ib_timeout': 14, 'ib_retry_cnt': 5},
        'faults': [
            {
                'id': 'multi_bw',
                'target': {'links': [[0, 2], [1, 3]], 'direction': 'forward'},
                'effect': {'type': 'bandwidth', 'bandwidth_gbps': 20},
                'schedule': {'mode': 'window', 'start_ns': 500, 'duration_ns': 1000},
            },
            {
                'id': 'dj',
                'target': {'link': [0, 3], 'direction': 'forward'},
                'effect': {'type': 'delay', 'delay_ns': 50000, 'jitter_ns': 10000},
                'schedule': {'mode': 'window', 'start_ns': 1200, 'end_ns': 1800},
            },
        ],
    }
    cfg_path, _ = prepare_ns3_inputs(_astra_sim_dir(), rp, cluster, _base_options(fault_injection=fi))
    cfg_text = Path(cfg_path).read_text()
    assert 'FAULT_SEED 42\n' in cfg_text
    assert 'FAULT_PUMP_WINDOW_NS 500000\n' in cfg_text
    assert 'IB_TIMEOUT 14\n' in cfg_text
    assert 'IB_RETRY_CNT 5\n' in cfg_text

    lines = (tmp_path / 'ns3' / 'faults.txt').read_text().splitlines()
    assert len(lines) == 6
    assert all(len(line.split()) == 9 for line in lines)
    assert lines == [
        '500 multi_bw inject bandwidth forward 0 2 20000000000 0',
        '500 multi_bw inject bandwidth forward 1 3 20000000000 0',
        '1200 dj inject delay forward 0 3 50000 10000',
        '1500 multi_bw recover bandwidth forward 0 2 200000000000 0',
        '1500 multi_bw recover bandwidth forward 1 3 200000000000 0',
        '1800 dj recover delay forward 0 3 1000 0',
    ]

    manifest = json.loads((tmp_path / 'ns3' / 'network_manifest.json').read_text())
    assert 'faults' not in manifest
    fi_m = manifest['fault_injection']
    assert fi_m['enabled'] is True
    assert fi_m['seed'] == 42
    assert fi_m['pump_window_ns'] == 500000
    assert fi_m['rto'] == {'enabled': True, 'ib_timeout': 14, 'ib_retry_cnt': 5}
    assert fi_m['total_events'] == 6
    assert fi_m['faults'][0]['expanded_windows'] == 2


def test_external_fault_config_file(tmp_path, caplog):
    """ns3.fault_injection accepts a standalone JSON file path (relative or absolute)."""
    faults_dir = tmp_path / 'configs' / 'faults'
    faults_dir.mkdir(parents=True)
    fault_file = faults_dir / 'loss_only.json'
    fault_file.write_text(json.dumps({
        'enabled': True,
        'seed': 7,
        'faults': [{
            'id': 'ext_loss',
            'target': {'link': [0, 2], 'direction': 'forward'},
            'effect': {'type': 'loss', 'error_rate': 0.01},
            'schedule': {'mode': 'window', 'start_ns': 100, 'end_ns': 500},
        }],
    }))

    rel_path = 'configs/faults/loss_only.json'
    cluster = {'total_npu': 2, 'link_bw': 25.0, 'link_latency': 1000}

    # Relative path resolved via base_dirs (repo root / cluster dir)
    rp = _make_run_paths(tmp_path / 'run_rel')
    cfg_path, _ = prepare_ns3_inputs(
        _astra_sim_dir(), rp, cluster,
        _base_options(fault_injection=rel_path),
        base_dirs=(str(tmp_path),),
    )
    assert 'FAULT_SEED 7\n' in Path(cfg_path).read_text()
    manifest = json.loads((tmp_path / 'run_rel' / 'ns3' / 'network_manifest.json').read_text())
    assert manifest['fault_injection']['source_file'] == str(fault_file.resolve())
    assert manifest['fault_injection']['total_events'] == 2

    # Non-ns3 warning also resolves external file paths
    with caplog.at_level(logging.WARNING):
        warned = warn_if_ignored_on_backend(
            {'fault_injection': rel_path}, 'analytical', base_dirs=(str(tmp_path),),
        )
    assert warned is True

    # Missing file and non-object JSON raise clear errors
    with pytest.raises(FileNotFoundError):
        prepare_fault_injection('configs/faults/does_not_exist.json', _sample_edges(), 2, [2, 3], base_dirs=(str(tmp_path),))

    bad_file = faults_dir / 'not_obj.json'
    bad_file.write_text('[]')
    with pytest.raises(ValueError, match='JSON object'):
        prepare_fault_injection(str(bad_file), _sample_edges(), 2, [2, 3])
