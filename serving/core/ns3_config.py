"""Generate run-isolated packet-network and logical-rank inputs for ns-3."""
import json
import math
from pathlib import Path

import yaml


# Congestion-control modes implemented by the checked-in RdmaHw. The template
# value is not trusted: an unimplemented mode silently disables rate control.
SUPPORTED_CC_MODES = {1: 'DCQCN', 3: 'HPCC', 7: 'TIMELY', 8: 'DCTCP', 10: 'HPCC-PINT'}
DEFAULT_CC_MODE = 1
DEFAULT_PACKET_PAYLOAD_SIZE = 1000


def _number(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be {"positive" if positive else "nonnegative"}')
    return value


def _uniform(value, name):
    values = value if isinstance(value, list) else [value]
    if not values or any(v != values[0] for v in values):
        raise ValueError(f'ns3 requires uniform {name}, or explicit ns3.links')
    return _number(values[0], name, name == 'link_bw')


def _npus_connected(count, switches, edges):
    """True when every NPU reaches every other NPU, with only switches as transit."""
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
                if nxt in switches:
                    todo.append(nxt)
        if not set(range(count)) <= seen:
            return False
    return True


_FAULT_FIELDS = {'degrade': {'bw_scale'}, 'loss': {'error_rate'}, 'down': set()}
_INT64_MAX = 2**63 - 1


def _expand_faults(faults, edges, count, switches):
    """Expand ``ns3.faults`` into time-ordered, absolute link events.

    Each fault is a window ``[t_start_ns, t_end_ns)`` on one physical link, in
    ASTRA-Sim/ns-3 simulation time. ``t_end_ns`` is optional: omitting it
    makes the fault permanent. Every window becomes one start event and, when
    it ends, one event restoring the link's configured value, so the backend
    only ever applies absolute values:

    ``rate``  set both directions of the link to ``value`` bit/s
    ``loss``  set the per-packet receive error probability to ``value``
    ``down``  take the link down (``value`` is 0)
    ``up``    bring the link back up (``value`` is 0)

    Windows of one fault type on one link must not overlap. A schedule that
    leaves any NPU pair unreachable at some moment is refused: collectives
    over a partition never complete and the run would hang silently.

    Returns ``(events, resolved)``: ``events`` rows are
    ``(time_ns, kind, a, b, value)`` and ``resolved`` is the manifest record.
    """
    if not isinstance(faults, list):
        raise ValueError('ns3.faults must be a list')
    events, resolved, windows = [], [], {}
    for index, fault in enumerate(faults):
        name = f'ns3.faults[{index}]'
        if not isinstance(fault, dict):
            raise ValueError(f'{name} must be an object')
        kind = fault.get('type')
        if kind not in _FAULT_FIELDS:
            raise ValueError(f'{name}.type must be one of {sorted(_FAULT_FIELDS)}')
        unknown = set(fault) - {'type', 'link', 't_start_ns', 't_end_ns'} - _FAULT_FIELDS[kind]
        if unknown:
            raise ValueError(f'{name} has fields not valid for {kind}: {sorted(unknown)}')
        link = fault.get('link')
        if not isinstance(link, list) or len(link) != 2 or any(type(v) is not int for v in link):
            raise ValueError(f'{name}.link must be a [src, dst] pair of node IDs')
        edge = tuple(sorted(link))
        if edge not in edges:
            raise ValueError(f'{name}.link {link} is not a configured ns3 link')
        start, end = fault.get('t_start_ns'), fault.get('t_end_ns')
        if type(start) is not int or not 0 <= start <= _INT64_MAX:
            raise ValueError(f'{name}.t_start_ns must be a nonnegative integer in ns')
        if end is not None and (type(end) is not int or not start < end <= _INT64_MAX):
            raise ValueError(f'{name}.t_end_ns must be an integer in ns greater than t_start_ns')
        base_rate, _, base_error = edges[edge]
        record = dict(type=kind, link=list(edge), t_start_ns=start, t_end_ns=end)
        if kind == 'degrade':
            scale = fault.get('bw_scale')
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not 0 < scale < 1:
                raise ValueError(f'{name}.bw_scale must be a number between 0 and 1, exclusive')
            value, restore = max(1, int(round(base_rate * scale))), base_rate
            begin_kind = end_kind = 'rate'
            record.update(bw_scale=scale, degraded_bps=value, restored_bps=restore)
        elif kind == 'loss':
            value = fault.get('error_rate')
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
                raise ValueError(f'{name}.error_rate must be a probability in (0, 1]')
            restore = base_error
            begin_kind = end_kind = 'loss'
            record.update(error_rate=value, restored_error_rate=restore)
        else:
            value, restore, begin_kind, end_kind = 0, 0, 'down', 'up'
        windows.setdefault((kind, edge), []).append((start, end if end is not None else float('inf'), name))
        events.append((start, 1, index, begin_kind, edge, value))
        if end is not None:
            events.append((end, 0, index, end_kind, edge, restore))
        resolved.append(record)
    for (kind, edge), spans in windows.items():
        spans.sort()
        for (_, previous_end, previous), (next_start, _, current) in zip(spans, spans[1:]):
            if next_start < previous_end:
                raise ValueError(f'{previous} and {current} overlap on link {list(edge)}; '
                                 f'{kind} windows on one link must be disjoint')
    # Restores sort before starts at one instant so back-to-back windows hand over cleanly.
    events.sort(key=lambda row: (row[0], row[1], row[2]))
    # Replay the down/up edges and require NPU connectivity after every change.
    down = {}
    for _, _, _, kind, edge, _ in events:
        if kind not in ('down', 'up'):
            continue
        down[edge] = kind == 'down'
        remaining = [e for e in edges if not down.get(e, False)]
        if not _npus_connected(count, switches, remaining):
            raise ValueError(f'ns3.faults disconnect NPU endpoints when link {list(edge)} goes down; '
                             'a partitioned collective never completes')
    return [(time, kind, edge[0], edge[1], value) for time, _, _, kind, edge, value in events], resolved


def prepare_ns3_inputs(astra_sim, run_paths, cluster, options=None):
    """Keep logical collectives separate from physical packet links.

    Common cluster bandwidth is GiB/s; explicit packet links use decimal Gbit/s.
    An explicit switch list uses contiguous IDs following all NPU endpoint IDs.
    Analytical per-operation timing overrides have no packet-level equivalent.
    """
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError('ns3 must be an object')
    unknown = set(options) - {'links', 'switches', 'packet_payload_size', 'config', 'host_dispatch_latency_ns', 'faults'}
    if unknown:
        raise ValueError(f'Unknown ns3 settings: {sorted(unknown)}')
    host_delay = options.get('host_dispatch_latency_ns', 0)
    if type(host_delay) is not int or not 0 <= host_delay <= 2**63-1:
        raise ValueError('ns3.host_dispatch_latency_ns must be a nonnegative int64')
    count = cluster['total_npu']
    directory = Path(run_paths.inputs_root) / 'ns3'
    output = directory / 'output'
    output.mkdir(parents=True, exist_ok=True)
    network = yaml.safe_load(Path(run_paths.network_config).read_text())
    dimensions = network['npus_count']
    if math.prod(dimensions) != count:
        raise ValueError('Logical ns3 dimensions do not cover all NPUs')
    logical = directory / 'logical_topology.json'
    logical.write_text(json.dumps({'logical-dims': [str(v) for v in dimensions]}, indent=2)+'\n')
    switches = options.get('switches', [])
    if not isinstance(switches, list) or any(type(v) is not int for v in switches) or switches != list(range(count, count+len(switches))):
        raise ValueError('ns3.switches must be consecutive IDs following the NPU ranks')
    node_count = count + len(switches)
    supplied = options.get('links')
    if supplied is None:
        if switches:
            raise ValueError('Explicit ns3 switches require explicit links')
        bw = _uniform(cluster['link_bw'], 'link_bw') * 8 * 1024**3 / 1e9
        latency = _uniform(cluster['link_latency'], 'link_latency')
        supplied = [dict(src=a,dst=b,bandwidth_gbps=bw,latency_ns=latency)
                    for a in range(count) for b in range(a+1,count)]
    if not isinstance(supplied, list):
        raise ValueError('ns3.links must be a list')
    links, edges, neighbors = [], {}, {n:set() for n in range(node_count)}
    for entry in supplied:
        if not isinstance(entry, dict) or set(entry)-{'src','dst','bandwidth_gbps','latency_ns','error_rate'}:
            raise ValueError('Invalid ns3 link fields')
        a,b = entry.get('src'),entry.get('dst')
        if type(a) is not int or type(b) is not int or not 0 <= a < node_count or not 0 <= b < node_count or a == b:
            raise ValueError('Invalid ns3 link endpoints')
        edge = tuple(sorted((a,b)))
        rate = int(round(_number(entry['bandwidth_gbps'],'bandwidth_gbps',True)*1e9))
        latency = _number(entry['latency_ns'],'latency_ns')
        error = _number(entry.get('error_rate',0),'error_rate')
        if rate < 1 or error > 1:
            raise ValueError('Invalid ns3 link rate or error probability')
        properties = (rate, latency, error)
        if edge in edges:
            if edges[edge] != properties:
                raise ValueError('Parallel ns3 links must have identical rate, latency and error rate')
        edges[edge] = properties
        neighbors[a].add(b);neighbors[b].add(a)
        links.append((a,b,rate,latency,error))
    # Servers are endpoints, not transit switches. Check every NPU pair using
    # only switches as intermediate vertices before the backend starts.
    if not _npus_connected(count, switches, edges):
        raise ValueError('ns3 topology cannot connect all NPU endpoints through switches')
    fault_events, fault_record = [], []
    if options.get('faults') is not None:
        fault_events, fault_record = _expand_faults(options['faults'], edges, count, switches)
    topology = directory / 'topology.txt'
    lines=[f'{node_count} {len(switches)} {len(links)}',' '.join(map(str,switches))]
    lines += [f'{a} {b} {rate}bps {delay:.12g}ns {error:.12g}' for a,b,rate,delay,error in links]
    topology.write_text('\n'.join(lines)+'\n')
    payload=options.get('packet_payload_size',DEFAULT_PACKET_PAYLOAD_SIZE)
    if type(payload) is not int or not 64 <= payload <= 65500:
        raise ValueError('ns3.packet_payload_size must be an integer between 64 and 65500')
    replacements={'TOPOLOGY_FILE':str(topology),'PACKET_PAYLOAD_SIZE':str(payload)}
    for key,name in [('FLOW_FILE','flow.txt'),('TRACE_FILE','trace.txt'),('TRACE_OUTPUT_FILE','mix.tr'),
                     ('FCT_OUTPUT_FILE','fct.txt'),('PFC_OUTPUT_FILE','pfc.txt'),('QLEN_MON_FILE','qlen.txt'),
                     ('BW_MON_FILE','port_bandwidth.csv'),('RATE_MON_FILE','qp_rate.csv'),
                     ('NETWORK_MONITOR_SUMMARY_FILE','network_stats.json')]:
        replacements[key]=str(output/name)
    for key in ('FLOW_FILE','TRACE_FILE'):
        Path(replacements[key]).write_text('0\n')
    # A degraded link still needs ECN thresholds for its reduced speed.
    rates=sorted({row[2] for row in links} | {row[4] for row in fault_events if row[1] == 'rate'})
    if fault_events:
        fault_file = directory / 'faults.txt'
        # Bit rates stay integers; the probability keeps full float precision.
        fault_file.write_text(''.join(
            f'{t} {kind} {a} {b} {value if kind != "loss" else repr(float(value))}\n'
            for t,kind,a,b,value in fault_events))
        replacements['FAULT_FILE'] = str(fault_file)
        replacements['FAULT_LOG_FILE'] = str(output / 'faults.csv')
    if rates:
        for key,base in [('KMAX_MAP',3200),('KMIN_MAP',800),('PMAX_MAP',0.2)]:
            pairs=[]
            for rate in rates:
                value=max(1,int(round(base*rate/400e9))) if key!='PMAX_MAP' else base
                pairs += [str(rate),str(value)]
            replacements[key]=str(len(rates))+' '+' '.join(pairs)
    template=Path(astra_sim)/'extern/network_backend/ns-3/scratch/config/config.txt'
    settings={}
    for line in template.read_text().splitlines():
        parts=line.split(maxsplit=1)
        if parts:settings[parts[0]]=parts[1] if len(parts)>1 else ''
    settings['ENABLE_TRACE']='0'
    settings['CC_MODE']=str(DEFAULT_CC_MODE)
    # Frontend-owned monitor keys do not require changes to the ns-3 template.
    # Unlike packet tracing, periodic counter output is small enough for normal runs.
    settings.update(ENABLE_NETWORK_MONITOR='1', BW_MON_INTERVAL_NS='1000000',
                    QP_MON_INTERVAL_NS='10000')
    # Lost packets and downed links drop in-flight data. The RDMA sender only
    # recovers from a receiver NACK, which never comes for a lost last packet,
    # so a faulted run also enables the QP's local ACK timeout. The defaults are
    # NCCL's (NCCL_IB_TIMEOUT=20, NCCL_IB_RETRY_CNT=7 since NCCL 2.23): a timeout
    # of 4.096 us * 2^20 = 4.29 s, and a failed run after 7 fruitless retries.
    if fault_events:
        settings['IB_TIMEOUT'] = '20'
        settings['IB_RETRY_CNT'] = '7'
    overrides=options.get('config',{})
    if not isinstance(overrides,dict) or set(overrides)-set(settings):
        raise ValueError('ns3.config must contain supported template keys')
    if set(overrides)&{'TOPOLOGY_FILE','FLOW_FILE','TRACE_FILE','TRACE_OUTPUT_FILE','FCT_OUTPUT_FILE','PFC_OUTPUT_FILE','QLEN_MON_FILE',
                       'BW_MON_FILE','RATE_MON_FILE','NETWORK_MONITOR_SUMMARY_FILE'}:
        raise ValueError('ns3 output and topology paths are generated per run')
    if 'PACKET_PAYLOAD_SIZE' in overrides:
        raise ValueError('Use ns3.packet_payload_size to set the packet payload')
    for key,value in overrides.items():
        if key == 'CC_MODE' and (type(value) is not int or value not in SUPPORTED_CC_MODES):
            raise ValueError('ns3.config.CC_MODE must be one of '
                             + ', '.join(f'{mode} ({name})' for mode, name in SUPPORTED_CC_MODES.items()))
        if key == 'ENABLE_NETWORK_MONITOR' and (type(value) not in (bool, int) or value not in (0, 1)):
            raise ValueError('ns3.config.ENABLE_NETWORK_MONITOR must be 0 or 1')
        if key in {'BW_MON_INTERVAL_NS', 'QP_MON_INTERVAL_NS'} and (
                type(value) is not int or not 1 <= value <= (2**63 - 1) // 2):
            raise ValueError(f'ns3.config.{key} must be a positive integer in ns')
        if key == 'IB_TIMEOUT' and (type(value) is not int or not 1 <= value <= 31):
            raise ValueError('ns3.config.IB_TIMEOUT must be an integer from 1 to 31 '
                             '(local ACK timeout 4.096 us * 2^value)')
        if key == 'IB_RETRY_CNT' and (type(value) is not int or not 0 <= value <= 7):
            raise ValueError('ns3.config.IB_RETRY_CNT must be an integer from 0 to 7')
        if isinstance(value,(list,dict)) or '\n' in str(value) or '\r' in str(value):
            raise ValueError(f'Invalid ns3 config value for {key}')
        settings[key]=str(int(value) if isinstance(value, bool) else value)
    settings.update({key:value for key,value in replacements.items()
                     if key not in {'KMAX_MAP','KMIN_MAP','PMAX_MAP'} or key not in overrides})
    if settings["ENABLE_TRACE"] == "1":
        node_ids = " ".join(str(node) for node in range(node_count))
        Path(settings["TRACE_FILE"]).write_text(f"{node_count}\n{node_ids}\n")
    config=directory/'config.txt'
    config.write_text(''.join(f'{key} {value}\n' for key,value in settings.items()))
    (directory/'network_manifest.json').write_text(json.dumps(dict(
        backend='ns3',logical_dims=dimensions,npu_endpoints=count,switches=switches,
        links=[dict(src=a,dst=b,bandwidth_bps=rate,latency_ns=delay,error_rate=error)
               for a,b,rate,delay,error in links],packet_payload_size=payload,
        l2_chunk_size=settings.get('L2_CHUNK_SIZE'),
        cc_mode=int(settings['CC_MODE']),cc_algorithm=SUPPORTED_CC_MODES[int(settings['CC_MODE'])],
        common_bandwidth_unit='GiB/s',explicit_bandwidth_unit='Gbit/s',latency_unit='ns',
        host_dispatch_latency_ns=host_delay,faults=fault_record),indent=2)+'\n')
    return str(config),str(logical)
