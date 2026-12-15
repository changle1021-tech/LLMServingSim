"""v2 runtime link fault compiler for the ns-3 packet-network backend.

Validates ``ns3.fault_injection``, rejects legacy ``ns3.faults`` with a
migration message, statically expands targets and window/periodic schedules
into a fixed 9-column event list (``ns3/faults.txt``), checks 5-axis
directed-edge overlap and NPU connectivity, and produces the manifest record.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from .logger import get_logger
from .config_error import ConfigError

_logger = get_logger("ns3_faults")

_INT64_MAX = 2**63 - 1
_UINT64_MAX = 2**64 - 1
_FAULT_ID_RE = re.compile(r'^[A-Za-z0-9_.-]{1,64}$')

DEFAULT_PUMP_WINDOW_NS = 1_000_000
MIN_PUMP_WINDOW_NS = 1_000
MAX_PUMP_WINDOW_NS = 100_000_000
DEFAULT_MAX_EVENTS = 100_000
MAX_EVENTS_LIMIT = 10_000_000
DEFAULT_IB_TIMEOUT = 20
DEFAULT_IB_RETRY_CNT = 7

_TOP_LEVEL_FIELDS = {
    'enabled', 'seed', 'on_partition', 'pump_window_ns', 'max_events',
    'allow_cross_tier_fallback', 'rto', 'faults',
}
_LINK_CLASS_TIER = {'nvlink': 0, 'supernode': 1, 'rdma': 2, 'interconnect': 2}
_RULE_FIELDS = {'id', 'enabled', 'target', 'effect', 'schedule'}
_TARGET_FIELDS = {'link', 'links', 'direction'}
_RTO_FIELDS = {'enabled', 'ib_timeout', 'ib_retry_cnt'}
_DIRECTIONS = ('both', 'forward')
_PARTITION_POLICIES = ('warn', 'error')

_EFFECT_FIELDS = {
    'bandwidth': {'type', 'bandwidth_gbps', 'scale'},
    'loss': {'type', 'error_rate', 'mode'},
    'delay': {'type', 'delay_ns', 'scale', 'jitter_ns'},
    'down': {'type', 'mode'},
}
_SCHEDULE_WINDOW_FIELDS = {'mode', 'start_ns', 'end_ns', 'duration_ns'}
_SCHEDULE_PERIODIC_FIELDS = {'mode', 'start_ns', 'on_duration_ns', 'period_ns', 'count', 'until_ns'}

LEGACY_FAULTS_ERROR = (
    "ns3.faults (v1) has been removed; migrate to ns3.fault_injection "
    "with orthogonal target/effect/schedule rules (see docs/docs/simulator/ns3-backend.md)"
)


@dataclass
class FaultInjectionPlan:
    active: bool
    events: list
    extra_rates_bps: list
    config_settings: dict
    rto_explicit: bool
    manifest: dict | None


def check_legacy_faults(ns3_options):
    """Raise ConfigError immediately if legacy v1 ``ns3.faults`` is present."""
    if isinstance(ns3_options, dict) and 'faults' in ns3_options:
        raise ConfigError(LEGACY_FAULTS_ERROR, path='/ns3/faults')


def resolve_fault_injection_config(raw_fi, base_dirs=()):
    """Resolve inline dict or external JSON file path for ``ns3.fault_injection``.

    Returns ``(config_dict_or_none, resolved_source_path_or_none)``.
    """
    if raw_fi is None:
        return None, None
    if isinstance(raw_fi, dict):
        return raw_fi, None
    if isinstance(raw_fi, str):
        if not raw_fi.strip() or '\n' in raw_fi or '\r' in raw_fi:
            raise ValueError('ns3.fault_injection file path must be a non-empty string')
        p = Path(raw_fi)
        candidates = [p] if p.is_absolute() else [*(Path(d) / p for d in base_dirs if d), p]
        resolved = None
        for cand in candidates:
            if cand.is_file():
                resolved = cand.resolve()
                break
        if resolved is None:
            raise FileNotFoundError(f"ns3.fault_injection config file not found: '{raw_fi}'")
        try:
            loaded = json.loads(resolved.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in ns3.fault_injection file '{resolved}': {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"ns3.fault_injection file '{resolved}' must contain a JSON object")
        return loaded, str(resolved)
    raise ValueError('ns3.fault_injection must be an object or a JSON file path')


def has_active_fault_injection(ns3_options, base_dirs=()):
    """Return True when ``ns3.fault_injection`` is enabled with >= 1 enabled rule."""
    if not isinstance(ns3_options, dict):
        return False
    check_legacy_faults(ns3_options)
    fi, _ = resolve_fault_injection_config(ns3_options.get('fault_injection'), base_dirs=base_dirs)
    if not isinstance(fi, dict):
        return False
    if not fi.get('enabled', True):
        return False
    faults = fi.get('faults')
    if not isinstance(faults, list):
        return False
    return any(isinstance(rule, dict) and rule.get('enabled', True) for rule in faults)


def warn_if_ignored_on_backend(ns3_options, network_backend, logger=None, base_dirs=()):
    """Validate against legacy ``ns3.faults`` and warn when non-ns3 ignores active rules."""
    check_legacy_faults(ns3_options)
    if network_backend != 'ns3' and has_active_fault_injection(ns3_options, base_dirs=base_dirs):
        (_logger if logger is None else logger).warning(
            'ns3.fault_injection is ignored under --network-backend %s', network_backend,
        )
        return True
    return False


def _finite_number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be {"positive" if positive else "nonnegative"}')
    return value


def _int_in_range(value, name, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
    return value


def _bool_field(value, name):
    if type(value) is not bool:
        raise ValueError(f'{name} must be a boolean')
    return value


def _reachable_pairs_in_tier(count, switches, edges, tier):
    """Return set of ordered NPU pairs (u, v) reachable using only edges in ``tier``."""
    switch_set = set(switches)
    neighbors = {}
    for (a, b), props in edges.items():
        if _LINK_CLASS_TIER.get(props[3], 2) != tier:
            continue
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    pairs = set()
    for source in range(count):
        seen = {source}
        todo = [source]
        while todo:
            node = todo.pop()
            for nxt in neighbors.get(node, set()) - seen:
                seen.add(nxt)
                if nxt in switch_set:
                    todo.append(nxt)
        for dst in seen:
            if dst < count and dst != source:
                pairs.add((source, dst))
    return pairs


def _initial_pair_tiers(count, switches, edges):
    """Map each initially reachable NPU pair (u, v) to its highest-priority tier."""
    pair_tier = {}
    for tier in (0, 1, 2):
        for pair in _reachable_pairs_in_tier(count, switches, edges, tier):
            pair_tier.setdefault(pair, tier)
    return pair_tier


def _same_tier_connected(count, switches, remaining_edges, initial_tiers):
    """True when every NPU pair remains reachable within its initial tier."""
    by_tier = {}
    for pair, tier in initial_tiers.items():
        by_tier.setdefault(tier, set()).add(pair)
    for tier, required in by_tier.items():
        if not required <= _reachable_pairs_in_tier(count, switches, remaining_edges, tier):
            return False
    return True


def _npus_connected(count, switches, edges):
    """True when every NPU reaches every other NPU using only switches as transit."""
    switch_set = set(switches)
    neighbors = {}
    for a, b in edges:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    for source in range(count):
        seen = {source}
        todo = [source]
        while todo:
            node = todo.pop()
            for nxt in neighbors.get(node, set()) - seen:
                seen.add(nxt)
                if nxt in switch_set:
                    todo.append(nxt)
        if not set(range(count)) <= seen:
            return False
    return True


def _parse_rto(raw_rto):
    if raw_rto is None:
        return dict(enabled=True, ib_timeout=DEFAULT_IB_TIMEOUT, ib_retry_cnt=DEFAULT_IB_RETRY_CNT), False
    if not isinstance(raw_rto, dict):
        raise ValueError('ns3.fault_injection.rto must be an object')
    unknown = set(raw_rto) - _RTO_FIELDS
    if unknown:
        raise ValueError(f'ns3.fault_injection.rto has unknown fields: {sorted(unknown)}')
    enabled = _bool_field(raw_rto.get('enabled', True), 'ns3.fault_injection.rto.enabled')
    ib_timeout = _int_in_range(
        raw_rto.get('ib_timeout', DEFAULT_IB_TIMEOUT),
        'ns3.fault_injection.rto.ib_timeout',
        1,
        31,
    )
    ib_retry_cnt = _int_in_range(
        raw_rto.get('ib_retry_cnt', DEFAULT_IB_RETRY_CNT),
        'ns3.fault_injection.rto.ib_retry_cnt',
        0,
        7,
    )
    return dict(enabled=enabled, ib_timeout=ib_timeout, ib_retry_cnt=ib_retry_cnt), True


def _parse_target(target, name, edges):
    if not isinstance(target, dict):
        raise ValueError(f'{name}.target must be an object')
    unknown = set(target) - _TARGET_FIELDS
    if unknown:
        raise ValueError(f'{name}.target has unknown fields: {sorted(unknown)}')
    has_link = target.get('link') is not None
    has_links = target.get('links') is not None
    if has_link == has_links:
        raise ValueError(f'{name}.target must specify exactly one of link or links')
    direction = target.get('direction', 'both')
    if not isinstance(direction, str) or direction not in _DIRECTIONS:
        raise ValueError(f'{name}.target.direction must be one of {list(_DIRECTIONS)}')
    raw_links = [target['link']] if has_link else target['links']
    if not isinstance(raw_links, list) or not raw_links:
        raise ValueError(f'{name}.target.links must be a non-empty list of [src, dst] pairs')
    resolved_links = []
    seen_targets = set()
    for i, pair in enumerate(raw_links):
        field = f'{name}.target.link' if has_link else f'{name}.target.links[{i}]'
        if not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair):
            raise ValueError(f'{field} must be a [src, dst] pair of node IDs')
        if pair[0] == pair[1]:
            raise ValueError(f'{field} must not be a self-loop')
        edge = tuple(sorted(pair))
        if edge not in edges:
            raise ValueError(f'{field} {pair} is not a configured ns3 link')
        directed = (pair[0], pair[1])
        dedup_key = directed if direction == 'forward' else edge
        if dedup_key in seen_targets:
            raise ValueError(f'{name}.target contains duplicate link {pair}')
        seen_targets.add(dedup_key)
        resolved_links.append((directed, edge))
    return resolved_links, direction


def _parse_schedule(schedule, name, max_events):
    if not isinstance(schedule, dict):
        raise ValueError(f'{name}.schedule must be an object')
    mode = schedule.get('mode', 'window')
    if mode == 'window':
        unknown = set(schedule) - _SCHEDULE_WINDOW_FIELDS
        if unknown:
            raise ValueError(f'{name}.schedule has fields not valid for window: {sorted(unknown)}')
        start = _int_in_range(schedule.get('start_ns'), f'{name}.schedule.start_ns', 0, _INT64_MAX)
        has_end = schedule.get('end_ns') is not None
        has_dur = schedule.get('duration_ns') is not None
        if has_end and has_dur:
            raise ValueError(f'{name}.schedule.end_ns and duration_ns are mutually exclusive')
        if has_end:
            end = _int_in_range(schedule['end_ns'], f'{name}.schedule.end_ns', 0, _INT64_MAX)
            if end <= start:
                raise ValueError(f'{name}.schedule.end_ns must be greater than start_ns')
            rec = dict(mode='window', start_ns=start, end_ns=end)
        elif has_dur:
            dur = _int_in_range(schedule['duration_ns'], f'{name}.schedule.duration_ns', 1, _INT64_MAX)
            if start + dur > _INT64_MAX:
                raise ValueError(f'{name}.schedule start_ns + duration_ns exceeds int64')
            end = start + dur
            rec = dict(mode='window', start_ns=start, duration_ns=dur, end_ns=end)
        else:
            end = None
            rec = dict(mode='window', start_ns=start, end_ns=None)
        return [(start, end)], rec

    if mode == 'periodic':
        unknown = set(schedule) - _SCHEDULE_PERIODIC_FIELDS
        if unknown:
            raise ValueError(f'{name}.schedule has fields not valid for periodic: {sorted(unknown)}')
        start = _int_in_range(schedule.get('start_ns'), f'{name}.schedule.start_ns', 0, _INT64_MAX)
        on_dur = _int_in_range(
            schedule.get('on_duration_ns'), f'{name}.schedule.on_duration_ns', 1, _INT64_MAX,
        )
        period = _int_in_range(
            schedule.get('period_ns'), f'{name}.schedule.period_ns', 1, _INT64_MAX,
        )
        if period <= on_dur:
            raise ValueError(f'{name}.schedule.period_ns must be greater than on_duration_ns')
        has_count = schedule.get('count') is not None
        has_until = schedule.get('until_ns') is not None
        if has_count == has_until:
            raise ValueError(f'{name}.schedule (periodic) must specify exactly one of count or until_ns')
        if has_count:
            count = _int_in_range(schedule['count'], f'{name}.schedule.count', 1, _INT64_MAX)
            if count * 2 > max_events:
                raise ValueError(
                    f'{name}.schedule expands to {count * 2} events, exceeding max_events={max_events}'
                )
            spans = []
            for k in range(count):
                w_start = start + k * period
                w_end = w_start + on_dur
                if w_end > _INT64_MAX:
                    raise ValueError(f'{name}.schedule window {k} exceeds int64 timestamp limit')
                spans.append((w_start, w_end))
            rec = dict(
                mode='periodic', start_ns=start, on_duration_ns=on_dur,
                period_ns=period, count=count,
            )
            return spans, rec
        until = _int_in_range(schedule['until_ns'], f'{name}.schedule.until_ns', 0, _INT64_MAX)
        if until <= start:
            raise ValueError(f'{name}.schedule.until_ns must be greater than start_ns')
        num_windows = ((until - 1 - start) // period) + 1
        if num_windows * 2 > max_events:
            raise ValueError(
                f'{name}.schedule expands to {num_windows * 2} events, exceeding max_events={max_events}'
            )
        spans = []
        for k in range(num_windows):
            w_start = start + k * period
            w_end = min(w_start + on_dur, until)
            spans.append((w_start, w_end))
        rec = dict(
            mode='periodic', start_ns=start, on_duration_ns=on_dur,
            period_ns=period, until_ns=until,
        )
        return spans, rec

    raise ValueError(f"{name}.schedule.mode must be 'window' or 'periodic'")


def _parse_effect(effect, name, direction):
    if not isinstance(effect, dict):
        raise ValueError(f'{name}.effect must be an object')
    etype = effect.get('type')
    if etype not in _EFFECT_FIELDS:
        raise ValueError(f'{name}.effect.type must be one of {sorted(_EFFECT_FIELDS)}')
    unknown = set(effect) - _EFFECT_FIELDS[etype]
    if unknown:
        raise ValueError(f'{name}.effect has fields not valid for {etype}: {sorted(unknown)}')

    if etype == 'bandwidth':
        has_bw = effect.get('bandwidth_gbps') is not None
        has_scale = effect.get('scale') is not None
        if has_bw == has_scale:
            raise ValueError(f'{name}.effect (bandwidth) must specify exactly one of bandwidth_gbps or scale')
        if has_bw:
            bw_gbps = _finite_number(effect['bandwidth_gbps'], f'{name}.effect.bandwidth_gbps', positive=True)
            return 'bandwidth', dict(type='bandwidth', bandwidth_gbps=bw_gbps), ('abs', bw_gbps)
        scale = _finite_number(effect['scale'], f'{name}.effect.scale', positive=True)
        return 'bandwidth', dict(type='bandwidth', scale=scale), ('scale', scale)

    if etype == 'loss':
        err = _finite_number(effect.get('error_rate'), f'{name}.effect.error_rate', positive=True)
        if err > 1:
            raise ValueError(f'{name}.effect.error_rate must be a probability in (0, 1]')
        mode = effect.get('mode', 'bernoulli')
        if mode != 'bernoulli':
            raise ValueError(f"{name}.effect.mode must be 'bernoulli'")
        return 'loss', dict(type='loss', error_rate=err, mode=mode), err

    if etype == 'delay':
        has_ns = effect.get('delay_ns') is not None
        has_scale = effect.get('scale') is not None
        if has_ns == has_scale:
            raise ValueError(f'{name}.effect (delay) must specify exactly one of delay_ns or scale')
        jitter_raw = effect.get('jitter_ns', 0)
        if jitter_raw is None:
            jitter_raw = 0
        jitter = _int_in_range(jitter_raw, f'{name}.effect.jitter_ns', 0, _INT64_MAX)
        if has_ns:
            delay_ns = _int_in_range(effect['delay_ns'], f'{name}.effect.delay_ns', 0, _INT64_MAX)
            return 'delay', dict(type='delay', delay_ns=delay_ns, jitter_ns=jitter), ('abs', delay_ns, jitter)
        scale = _finite_number(effect['scale'], f'{name}.effect.scale', positive=True)
        return 'delay', dict(type='delay', scale=scale, jitter_ns=jitter), ('scale', scale, jitter)

    # etype == 'down'
    mode = effect.get('mode', 'hard')
    if mode not in ('hard', 'blackhole'):
        raise ValueError(f"{name}.effect.mode must be 'hard' or 'blackhole'")
    if mode == 'hard' and direction == 'forward':
        raise ValueError(
            f"{name}.target.direction 'forward' is not supported for down(mode='hard'); "
            "use down(mode='blackhole') for unidirectional link blackout"
        )
    axis = 'down' if mode == 'hard' else 'blackhole'
    return axis, dict(type='down', mode=mode), mode


def _resolve_params(axis, parsed_effect, edge_props, name):
    base_rate, base_latency, base_error = edge_props[:3]
    if axis == 'bandwidth':
        spec_kind, val = parsed_effect
        if spec_kind == 'abs':
            target_bps = max(1, int(round(val * 1e9)))
        else:
            target_bps = max(1, int(round(base_rate * val)))
        return target_bps, 0, base_rate, 0
    if axis == 'loss':
        return parsed_effect, 0, base_error, 0
    if axis == 'delay':
        spec_kind, val, jitter = parsed_effect
        if spec_kind == 'abs':
            target_delay = val
        else:
            target_delay = int(round(base_latency * val))
            if not 0 <= target_delay <= _INT64_MAX:
                raise ValueError(f'{name}.effect.scale scaled delay exceeds int64')
        return target_delay, jitter, int(round(base_latency)), 0
    # down / blackhole
    return 0, 0, 0, 0


def format_fault_events(events):
    """Serialize expanded 9-column events for ``ns3/faults.txt``."""
    lines = []
    for time_ns, fault_id, action, kind, direction, src, dst, p1, p2 in events:
        if kind == 'loss':
            p1_str = repr(float(p1))
        else:
            p1_str = str(int(p1))
        p2_str = str(int(p2))
        lines.append(
            f'{time_ns} {fault_id} {action} {kind} {direction} {src} {dst} {p1_str} {p2_str}\n'
        )
    return ''.join(lines)


def prepare_fault_injection(raw_fi, edges, count, switches, config_overrides=None, base_dirs=()):
    """Validate and compile ``ns3.fault_injection`` into a ``FaultInjectionPlan``."""
    raw_fi, source_file = resolve_fault_injection_config(raw_fi, base_dirs=base_dirs)
    if raw_fi is None:
        return FaultInjectionPlan(
            active=False, events=[], extra_rates_bps=[],
            config_settings={}, rto_explicit=False, manifest=None,
        )
    unknown = set(raw_fi) - _TOP_LEVEL_FIELDS
    if unknown:
        raise ValueError(f'ns3.fault_injection has unknown fields: {sorted(unknown)}')

    enabled = _bool_field(raw_fi.get('enabled', True), 'ns3.fault_injection.enabled')
    seed = _int_in_range(raw_fi.get('seed', 0), 'ns3.fault_injection.seed', 0, _UINT64_MAX)
    on_partition = raw_fi.get('on_partition', 'warn')
    if not isinstance(on_partition, str) or on_partition not in _PARTITION_POLICIES:
        raise ValueError(f'ns3.fault_injection.on_partition must be one of {list(_PARTITION_POLICIES)}')
    pump_window_ns = _int_in_range(
        raw_fi.get('pump_window_ns', DEFAULT_PUMP_WINDOW_NS),
        'ns3.fault_injection.pump_window_ns',
        MIN_PUMP_WINDOW_NS,
        MAX_PUMP_WINDOW_NS,
    )
    max_events = _int_in_range(
        raw_fi.get('max_events', DEFAULT_MAX_EVENTS),
        'ns3.fault_injection.max_events',
        1,
        MAX_EVENTS_LIMIT,
    )
    allow_cross_tier_fallback = _bool_field(
        raw_fi.get('allow_cross_tier_fallback', False),
        'ns3.fault_injection.allow_cross_tier_fallback',
    )
    rto, rto_explicit = _parse_rto(raw_fi.get('rto'))

    # Single source of truth for IB RTO: forbid setting both fault_injection.rto and ns3.config.IB_*.
    overrides = config_overrides or {}
    if rto_explicit and ({'IB_TIMEOUT', 'IB_RETRY_CNT'} & set(overrides)):
        raise ValueError(
            'Do not specify IB_TIMEOUT / IB_RETRY_CNT in both ns3.fault_injection.rto and ns3.config; '
            'use ns3.fault_injection.rto'
        )

    raw_faults = raw_fi.get('faults', [])
    if not isinstance(raw_faults, list):
        raise ValueError('ns3.fault_injection.faults must be a list')

    if not enabled:
        manifest = dict(
            enabled=False, seed=seed, on_partition=on_partition,
            pump_window_ns=pump_window_ns,
            allow_cross_tier_fallback=allow_cross_tier_fallback,
            rto=rto, total_events=0, faults=[],
        )
        if source_file is not None:
            manifest['source_file'] = source_file
        return FaultInjectionPlan(
            active=False, events=[], extra_rates_bps=[],
            config_settings={}, rto_explicit=rto_explicit, manifest=manifest,
        )

    seen_ids = set()
    raw_events = []  # (time_ns, action_prio, rule_order, sub_idx, fault_id, action, kind, dir, src, dst, p1, p2)
    windows = {}     # (axis, directed_edge) -> [(start, end_or_inf, fault_id)]
    extra_rates = set()
    manifest_faults = []

    for rule_idx, rule in enumerate(raw_faults):
        name = f'ns3.fault_injection.faults[{rule_idx}]'
        if not isinstance(rule, dict):
            raise ValueError(f'{name} must be an object')
        unknown_rule = set(rule) - _RULE_FIELDS
        if unknown_rule:
            raise ValueError(f'{name} has unknown fields: {sorted(unknown_rule)}')
        fault_id = rule.get('id')
        if fault_id is None:
            fault_id = f'fault_{rule_idx}'
        elif not isinstance(fault_id, str) or not _FAULT_ID_RE.match(fault_id):
            raise ValueError(
                f'{name}.id must match ^[A-Za-z0-9_.-]{{1,64}}$ (no whitespace or commas)'
            )
        if fault_id in seen_ids:
            raise ValueError(f"Duplicate fault id '{fault_id}' in ns3.fault_injection.faults")
        seen_ids.add(fault_id)

        rule_enabled = _bool_field(rule.get('enabled', True), f'{name}.enabled')
        # Always validate schema even when enabled=False so typos are caught early.
        target_links, direction = _parse_target(rule.get('target'), f"{name}('{fault_id}')", edges)
        axis, effect_rec, parsed_effect = _parse_effect(
            rule.get('effect'), f"{name}('{fault_id}')", direction,
        )
        spans, sched_rec = _parse_schedule(rule.get('schedule'), f"{name}('{fault_id}')", max_events)

        manifest_entry = dict(
            id=fault_id,
            enabled=rule_enabled,
            target=dict(
                links=[list(d if direction == 'forward' else e) for d, e in target_links],
                direction=direction,
            ),
            effect=effect_rec,
            schedule=sched_rec,
            expanded_windows=len(spans) * len(target_links) if rule_enabled else 0,
        )
        manifest_faults.append(manifest_entry)

        if not rule_enabled:
            continue

        for link_idx, (directed, edge) in enumerate(target_links):
            p1, p2, r_p1, r_p2 = _resolve_params(axis, parsed_effect, edges[edge], f"{name}('{fault_id}')")
            pair = directed if direction == 'forward' else edge
            affected_dirs = [directed] if direction == 'forward' else [(edge[0], edge[1]), (edge[1], edge[0])]
            if axis == 'bandwidth':
                extra_rates.add(p1)
                extra_rates.add(r_p1)
            for w_start, w_end in spans:
                for d_edge in affected_dirs:
                    windows.setdefault((axis, d_edge), []).append(
                        (w_start, w_end if w_end is not None else float('inf'), fault_id)
                    )
                raw_events.append((
                    w_start, 1, rule_idx, link_idx,
                    fault_id, 'inject', axis, direction, pair[0], pair[1], p1, p2,
                ))
                if w_end is not None:
                    raw_events.append((
                        w_end, 0, rule_idx, link_idx,
                        fault_id, 'recover', axis, direction, pair[0], pair[1], r_p1, r_p2,
                    ))
                if len(raw_events) > max_events:
                    raise ValueError(
                        f'ns3.fault_injection expands to more than max_events={max_events} events; '
                        'increase period_ns, narrow schedule range, or raise max_events'
                    )

    # Check disjointness per (axis, directed_edge)
    for (axis, d_edge), spans in windows.items():
        spans.sort()
        for (_, prev_end, prev_id), (next_start, _, cur_id) in zip(spans, spans[1:]):
            if next_start < prev_end:
                raise ValueError(
                    f"Faults '{prev_id}' and '{cur_id}' overlap on axis '{axis}' "
                    f"for link direction {list(d_edge)}"
                )

    # Sort by (time_ns, action_priority[recover=0 < inject=1], rule_idx, link_idx)
    raw_events.sort(key=lambda row: (row[0], row[1], row[2], row[3]))

    # Check NPU connectivity across hard down/recover transitions.
    # When cross-tier fallback is disabled (default), every initially reachable
    # NPU pair must remain reachable within its original tier.
    initial_tiers = None if allow_cross_tier_fallback else _initial_pair_tiers(count, switches, edges)
    down_state = {}
    for row in raw_events:
        kind = row[6]
        if kind != 'down':
            continue
        edge = tuple(sorted((row[8], row[9])))
        down_state[edge] = (row[5] == 'inject')
        remaining = {e: props for e, props in edges.items() if not down_state.get(e, False)}
        connected = (
            _npus_connected(count, switches, remaining)
            if allow_cross_tier_fallback
            else _same_tier_connected(count, switches, remaining, initial_tiers)
        )
        if not connected:
            link_class = edges[edge][3]
            scope = 'same-tier ' if not allow_cross_tier_fallback else ''
            msg = (
                f"ns3.fault_injection fault '{row[4]}' partitions {scope}NPU endpoints when "
                f"{link_class} link {list(edge)} goes down"
            )
            if on_partition == 'error':
                raise ValueError(msg)
            _logger.warning(
                '%s; collectives spanning disconnected ranks will wait for link recovery or IB RTO',
                msg,
            )
            break

    events = [
        (row[0], row[4], row[5], row[6], row[7], row[8], row[9], row[10], row[11])
        for row in raw_events
    ]
    active = bool(events)
    config_settings = {}
    if active:
        config_settings['FAULT_SEED'] = str(seed)
        config_settings['FAULT_PUMP_WINDOW_NS'] = str(pump_window_ns)
        config_settings['FAULT_ALLOW_CROSS_TIER_FALLBACK'] = '1' if allow_cross_tier_fallback else '0'
        if rto['enabled']:
            config_settings['IB_TIMEOUT'] = str(rto['ib_timeout'])
            config_settings['IB_RETRY_CNT'] = str(rto['ib_retry_cnt'])
        else:
            config_settings['IB_TIMEOUT'] = '0'

    manifest = dict(
        enabled=True,
        seed=seed,
        on_partition=on_partition,
        pump_window_ns=pump_window_ns,
        allow_cross_tier_fallback=allow_cross_tier_fallback,
        rto=rto,
        total_events=len(events),
        faults=manifest_faults,
    )
    if source_file is not None:
        manifest['source_file'] = source_file
    return FaultInjectionPlan(
        active=active,
        events=events,
        extra_rates_bps=sorted(extra_rates),
        config_settings=config_settings,
        rto_explicit=rto_explicit,
        manifest=manifest,
    )
