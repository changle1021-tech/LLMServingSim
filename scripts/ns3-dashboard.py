#!/usr/bin/env python3
"""Build one offline interactive HTML report from ns-3 results and configs.

Examples:
    python3 scripts/ns3-dashboard.py results/moe_ns3
    python3 scripts/ns3-dashboard.py results/moe_ns3/ns3/output --output report.html
    python3 scripts/ns3-dashboard.py configs/cluster/example.json --output config.html

NumPy optionally accelerates large binary traces; a standard-library fallback is available. ECharts 5.6.0 and Dagre 1.1.5 are
downloaded once, hash-verified and embedded in the report; use --echarts-js and
--dagre-js for an offline build.
Binary packet traces are processed in bounded chunks, with bounded summaries
and an optional cache. Raw result files are never modified.
"""

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import csv
import gzip
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import queue
import tempfile
import threading
import time
import urllib.request

ECHARTS_VERSION = '5.6.0'
ECHARTS_URL = 'https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js'
ECHARTS_SHA256 = 'bf4a223524e40b77c304bec67e1222cf551f14880cf42c69dc046558e11c07b1'
DAGRE_VERSION = '1.1.5'
DAGRE_URL = 'https://cdn.jsdelivr.net/npm/@dagrejs/dagre@1.1.5/dist/dagre.min.js'
DAGRE_SHA256 = '072c8b304372ca2ea7e30e4811f071ddec36557e2f13758650c98a723acca420'
DAGRE_LICENSE = '''/*! Dagre MIT License
Copyright (c) 2012-2014 Chris Pettitt

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/\n'''
TRACE_CACHE_VERSION = 4
MAX_TIME_WINDOWS = 100000



def _human_count(value):
    value = float(value)
    for suffix in ('', 'K', 'M', 'G', 'T'):
        if abs(value) < 1000 or suffix == 'T':
            return '{:.0f}'.format(value) if not suffix else '{:.2f}{}'.format(value, suffix)
        value /= 1000.0


def _human_bytes(value):
    value = float(value)
    for suffix in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if abs(value) < 1024 or suffix == 'TiB':
            return '{:.0f} {}'.format(value, suffix) if suffix == 'B' else '{:.1f} {}'.format(value, suffix)
        value /= 1024.0


def _human_seconds(seconds):
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return '{}h{:02d}m{:02d}s'.format(hours, minutes, secs)
    if minutes:
        return '{}m{:02d}s'.format(minutes, secs)
    return '{}s'.format(secs)


class _Progress:
    """One overall progress bar on stderr covering every build stage.

    A terminal gets a single redrawn line. A pipe or log file gets a plain
    line at each 5% step, or once a minute, so captured logs stay short.
    Stage weights are input sizes, so the bar follows the bytes to be read.
    """

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.live = hasattr(self.stream, 'isatty') and self.stream.isatty()
        encoding = (getattr(self.stream, 'encoding', None) or '').lower()
        self.glyphs = ('\u2588', '\u2591') if encoding.startswith('utf') else ('#', '-')
        self.weights, self.fractions = {}, {}
        self.label, self.detail = '', ''
        self.started = time.monotonic()
        self.last_draw = self.last_log = 0.0
        self.last_step = -1
        self.drawn = False
        self.closed = False

    def plan(self, weights):
        self.weights = {key: float(max(weight, 0)) for key, weight in weights.items()}
        self.fractions = {key: 0.0 for key in self.weights}
        self.started = time.monotonic()
        self.closed = False

    def skip(self, key):
        self.weights.pop(key, None)
        self.fractions.pop(key, None)

    def percent(self):
        total = sum(self.weights.values())
        if total <= 0:
            return 0.0
        return 100.0 * sum(weight * self.fractions[key] for key, weight in self.weights.items()) / total

    def update(self, key, fraction, label, detail='', force=False):
        if key in self.fractions:
            self.fractions[key] = min(1.0, max(0.0, fraction))
        self.label, self.detail = label, detail
        self._emit(force)

    def complete(self, key, label=None):
        if key in self.fractions:
            self.fractions[key] = 1.0
        if label is not None:
            self.label, self.detail = label, ''
        self._emit(True)

    def _text(self):
        percent = self.percent()
        elapsed = time.monotonic() - self.started
        eta = ''
        if percent >= 1.0 and elapsed >= 5.0 and percent < 100.0:
            eta = '  ETA {}'.format(_human_seconds(elapsed * (100.0 - percent) / percent))
        tail = '{:5.1f}%  {}{}  elapsed {}{}'.format(
            percent, self.label, ('  ' + self.detail) if self.detail else '',
            _human_seconds(elapsed), eta)
        return percent, tail

    def _emit(self, force=False):
        now = time.monotonic()
        percent, tail = self._text()
        if self.live:
            if not force and now - self.last_draw < 0.2:
                return
            self.last_draw = now
            columns = shutil.get_terminal_size((100, 20)).columns
            width = max(10, min(30, columns - len(tail) - 4))
            filled = int(round(width * percent / 100.0))
            line = '[{}{}] {}'.format(self.glyphs[0] * filled, self.glyphs[1] * (width - filled), tail)
            self.stream.write('\r\033[K' + line[:max(20, columns - 1)])
            self.stream.flush()
            self.drawn = True
            return
        step = int(percent // 5)
        if force or step != self.last_step or now - self.last_log >= 60.0:
            if not force and step == self.last_step and now - self.last_log < 60.0:
                return
            self.last_step, self.last_log = step, now
            print('[progress] ' + tail, file=self.stream)
            self.stream.flush()

    def message(self, text):
        """Print one log line without leaving a half-drawn bar behind."""
        if self.live and self.drawn:
            self.stream.write('\r\033[K')
        print(text, file=self.stream)
        self.stream.flush()
        if self.live and self.drawn:
            self._emit(True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.live and self.drawn:
            self.stream.write('\n')
            self.stream.flush()
        self.drawn = False


_BAR = _Progress()


def _log(text):
    _BAR.message(text)


def _stage_progress(key, label):
    """Callback taking (done, total) bytes or events for one weighted stage."""
    def callback(done, total, unit='bytes'):
        fraction = (done / total) if total else 1.0
        if unit == 'bytes':
            detail = '{} / {}'.format(_human_bytes(done), _human_bytes(total))
        else:
            detail = '{} / {} {}'.format(_human_count(done), _human_count(total), unit)
        _BAR.update(key, fraction, label, detail)
    return callback


def _counted_lines(stream, total, callback, every=50000):
    """Yield lines unchanged while reporting approximate bytes read."""
    seen = 0
    for number, line in enumerate(stream, 1):
        seen += len(line)
        if number % every == 0:
            callback(min(seen, total), total)
        yield line
    callback(total, total)


def _file_size(path):
    try:
        return Path(path).stat().st_size if path is not None and Path(path).is_file() else 0
    except OSError:
        return 0


def _dash_path(value):
    return Path(value).expanduser().resolve() if value is not None else None


def _dash_existing(path):
    return path if path is not None and path.is_file() else None


def _dash_json(path, warnings):
    if path is None or not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value, dict):
            raise ValueError('expected an object')
        return value
    except (OSError, ValueError) as error:
        warnings.append('{}: {}'.format(path.name, error))
        return {}


def _dash_resolve_reference(value, run_dir, log_path):
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return _dash_existing(candidate)
    roots = [Path.cwd(), run_dir, log_path.parent]
    roots.extend(run_dir.parents)
    for root in roots:
        found = _dash_existing((root / candidate).resolve())
        if found:
            return found
    return None


def discover_input(path, cluster_config=None, serving_csv=None, compare_csv=None):
    source = _dash_path(path)
    config_only = source.is_file() and source.suffix.lower() == '.json'
    if source.is_file() and source.suffix.lower() == '.json':
        run_dir = source.parent
        ns3_dir = run_dir / 'ns3'
        cluster = source
    elif source.is_dir():
        cluster = None
        if source.name == 'output' or any((source / name).is_file() for name in
                                         ('port_bandwidth.csv', 'qp_rate.csv', 'fct.txt', 'mix.tr')):
            output_dir = source
            ns3_dir = source.parent
            run_dir = ns3_dir.parent if ns3_dir.name == 'ns3' else source
        elif source.name == 'ns3' or (source / 'network_manifest.json').is_file():
            ns3_dir, run_dir = source, source.parent
        else:
            run_dir, ns3_dir = source, source / 'ns3'
    else:
        raise ValueError('Input must be an existing run directory or cluster JSON file: {}'.format(source))
    output_dir = locals().get('output_dir', ns3_dir / 'output')
    if cluster_config is not None:
        cluster = _dash_path(cluster_config)
        if not cluster.is_file():
            raise ValueError('Cluster config does not exist: {}'.format(cluster))
    if cluster is None:
        for log_path in [run_dir.parent / (run_dir.name + '.log'), run_dir / 'sim.log', run_dir / 'run.log']:
            if not log_path.is_file():
                continue
            try:
                with log_path.open(encoding='utf-8', errors='replace') as stream:
                    prefix = stream.read(262144)
            except OSError:
                continue
            matches = re.findall(r'Cluster config\s*:\s*([^\r\n]+)', prefix)
            matches += re.findall(r'--cluster-config(?:=|\s+)(?:"([^"]+)"|\x27([^\x27]+)\x27|([^\s]+))', prefix)
            for match in matches:
                value = next((part for part in match if part), '') if isinstance(match, tuple) else match
                value = re.sub(r'\x1b\[[0-9;]*m', '', value).strip()
                found = _dash_resolve_reference(value, run_dir, log_path)
                if found:
                    cluster = found
                    break
            if cluster:
                break
        if cluster is None:
            cluster = _dash_existing(run_dir.parent / (run_dir.name + '.json'))
    serving = (_dash_path(serving_csv) if serving_csv is not None else
               None if config_only else _dash_existing(run_dir.parent / (run_dir.name + '.csv')))
    compare = _dash_path(compare_csv) if compare_csv is not None else None
    for label, candidate in [('Serving CSV', serving), ('Comparison CSV', compare)]:
        if candidate is not None and not candidate.is_file():
            raise ValueError('{} does not exist: {}'.format(label, candidate))
    return {'run_dir': run_dir, 'ns3_dir': ns3_dir, 'output_dir': output_dir,
            'cluster': cluster, 'serving': serving, 'compare': compare}


def _dash_generated_yaml(path, warnings):
    result = {}
    if not path.is_file():
        return result
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.split('#', 1)[0].strip()
            if not line or ':' not in line:
                continue
            key, value = line.split(':', 1)
            value = value.strip()
            if value.startswith('[') and value.endswith(']'):
                parts = [part.strip() for part in value[1:-1].split(',') if part.strip()]
                parsed = []
                for part in parts:
                    try:
                        parsed.append(ast.literal_eval(part))
                    except (ValueError, SyntaxError):
                        parsed.append(part)
                result[key.strip()] = parsed
            else:
                try:
                    result[key.strip()] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    result[key.strip()] = value
    except OSError as error:
        warnings.append('{}: {}'.format(path.name, error))
    return result


def _dash_topology(path, warnings):
    if not path.is_file():
        return {}
    try:
        with path.open(encoding='utf-8') as stream:
            first = stream.readline().split()
            if len(first) != 3:
                raise ValueError('invalid topology header')
            node_count, switch_count, link_count = map(int, first)
            switches = list(map(int, stream.readline().split()))
            if len(switches) != switch_count:
                raise ValueError('switch count does not match header')
            links = []
            for line in stream:
                parts = line.split()
                if not parts:
                    continue
                if len(parts) not in (5, 6):
                    raise ValueError('invalid topology link')
                src, dst = map(int, parts[:2])
                bw = float(parts[2][:-3]) if parts[2].endswith('bps') else float(parts[2])
                latency = float(parts[3][:-2]) if parts[3].endswith('ns') else float(parts[3])
                error = float(parts[4])
                if not (0 <= src < node_count and 0 <= dst < node_count and src != dst and
                        math.isfinite(bw) and bw > 0 and math.isfinite(latency) and latency >= 0 and
                        math.isfinite(error) and 0 <= error <= 1):
                    raise ValueError('invalid topology link values')
                item = {'src': src, 'dst': dst, 'bandwidth_bps': int(bw),
                        'latency_ns': latency, 'error_rate': error}
                if len(parts) == 6:
                    item['link_class'] = parts[5].lower()
                links.append(item)
            if len(links) != link_count:
                raise ValueError('link count does not match header')
        return {'npu_endpoints': node_count - switch_count, 'switches': switches,
                'links': links, 'latency_unit': 'ns', 'explicit_bandwidth_unit': 'Gbit/s'}
    except (OSError, ValueError, OverflowError) as error:
        warnings.append('{}: {}'.format(path.name, error))
        return {}


def _dash_manifest_from_cluster(cluster, warnings):
    if not cluster:
        return {}
    count = 0
    try:
        for node in cluster.get('nodes', []):
            for instance in node.get('instances', []):
                raw_count = instance.get('num_npus')
                if raw_count is None:
                    raw_tp = instance.get('tp_size')
                    if raw_tp is None:
                        raise ValueError('instance is missing num_npus and tp_size')
                    raw_count = int(raw_tp) * int(instance.get('pp_size', 1))
                count += int(raw_count) * (2 if instance.get('pd_type') == 'prefill' else 1)
        if count <= 0:
            raise ValueError('no NPU endpoints in cluster')
        options = cluster.get('ns3', {})
        switches = options.get('switches', [])
        links = []
        explicit = options.get('links')
        if explicit is None:
            bw = cluster.get('link_bw')
            latency = cluster.get('link_latency')
            if isinstance(bw, list):
                bw = bw[0] if bw and len(set(bw)) == 1 else None
            if isinstance(latency, list):
                latency = latency[0] if latency and len(set(latency)) == 1 else None
            if bw is None or latency is None or switches:
                warnings.append('Physical links are unresolved: provide a generated network_manifest.json or explicit ns3.links.')
            else:
                rate = float(bw) * 8 * 1024 ** 3
                links = [{'src': a, 'dst': b, 'bandwidth_bps': round(rate),
                          'latency_ns': float(latency), 'error_rate': 0}
                         for a in range(count) for b in range(a + 1, count)]
                warnings.append('Physical topology materialized using the ns-3 uniform fully connected default.')
        else:
            links = []
            for row in explicit:
                item = {'src': int(row['src']), 'dst': int(row['dst']),
                        'bandwidth_bps': round(float(row['bandwidth_gbps']) * 1e9),
                        'latency_ns': float(row['latency_ns']), 'error_rate': float(row.get('error_rate', 0))}
                if row.get('link_class'):
                    item['link_class'] = str(row['link_class']).lower()
                links.append(item)
        return {'npu_endpoints': count, 'switches': switches, 'links': links,
                'packet_payload_size': options.get('packet_payload_size', 1000),
                'common_bandwidth_unit': 'GiB/s', 'explicit_bandwidth_unit': 'Gbit/s',
                'latency_unit': 'ns', 'host_dispatch_latency_ns': options.get('host_dispatch_latency_ns', 0)}
    except (TypeError, KeyError, ValueError, OverflowError) as error:
        warnings.append('Cluster topology could not be resolved: {}'.format(error))
        return {}


def load_configs(paths, compare_configs=()):
    warnings = []
    run_dir, ns3_dir = paths['run_dir'], paths['ns3_dir']
    cluster = _dash_json(paths.get('cluster'), warnings)
    manifest = _dash_json(ns3_dir / 'network_manifest.json', warnings)
    if not manifest:
        manifest = _dash_topology(ns3_dir / 'topology.txt', warnings)
    if not manifest:
        manifest = _dash_manifest_from_cluster(cluster, warnings)
    settings = {}
    config_path = ns3_dir / 'config.txt'
    if config_path.is_file():
        try:
            for line in config_path.read_text(encoding='utf-8').splitlines():
                parts = line.split('#', 1)[0].split(None, 1)
                if parts:
                    settings[parts[0]] = parts[1].strip() if len(parts) > 1 else ''
        except OSError as error:
            warnings.append('config.txt: {}'.format(error))
    elif isinstance(cluster.get('ns3'), dict):
        settings = {str(key): str(int(value)) if isinstance(value, bool) else str(value)
                    for key, value in cluster['ns3'].get('config', {}).items()}
        warnings.append('Generated ns-3 config.txt is absent; only explicit cluster overrides are available.')
    experiments = []
    candidates = ([paths['cluster']] if paths.get('cluster') else []) + [Path(p) for p in compare_configs]
    seen = set()
    for path in candidates:
        if str(path.resolve()) in seen:
            continue
        seen.add(str(path.resolve()))
        data = cluster if paths.get('cluster') == path else _dash_json(path, warnings)
        if data:
            experiments.append({'name': path.stem, 'link_bw': data.get('link_bw'),
                                'link_latency': data.get('link_latency'),
                                'intra_node': data.get('intra_node'), 'ns3': data.get('ns3'),
                                'collective_links': data.get('collective_links'),
                                'num_nodes': data.get('num_nodes')})
    for node in cluster.get('nodes', []):
        for instance in node.get('instances', []):
            memory = instance.get('npu_mem', {})
            if any(key not in memory for key in ('mem_size', 'mem_bw', 'mem_latency')):
                warnings.append('Some GPU memory parameters are inherited and are not resolved by this report; missing values remain unknown.')
                break
        else:
            continue
        break
    routes = {}
    routes_path = paths['output_dir'] / 'routes.txt'
    if routes_path.is_file():
        try:
            for line in routes_path.read_text(encoding='utf-8').splitlines():
                text = line.strip()
                if not text or text.startswith('#') or text.startswith('switch'):
                    continue
                parts = text.split()
                if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
                    routes['{}:{}'.format(parts[0], parts[1])] = parts[2].lower()
        except OSError as error:
            warnings.append('routes.txt: {}'.format(error))
    return {'manifest': manifest, 'cluster': cluster, 'routes': routes,
            'system': _dash_json(run_dir / 'system' / 'system.json', warnings),
            'memory': _dash_json(run_dir / 'memory' / 'memory_expansion.json', warnings),
            'logical': _dash_json(ns3_dir / 'logical_topology.json', warnings),
            'network': _dash_generated_yaml(run_dir / 'network' / 'network.yml', warnings),
            'settings': settings, 'experiments': experiments, 'warnings': warnings}


def _window_ms_ns(value):
    """Parse milliseconds without changing the requested nanosecond width."""
    try:
        milliseconds = Decimal(value)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError('--window-ms must be a positive finite number')
    if not milliseconds.is_finite() or milliseconds <= 0:
        raise argparse.ArgumentTypeError('--window-ms must be a positive finite number')
    if milliseconds > Decimal(2 ** 63 - 1) / 1000000:
        raise argparse.ArgumentTypeError('--window-ms exceeds the supported time range')
    nanoseconds = milliseconds * 1000000
    if nanoseconds < 1 or nanoseconds != nanoseconds.to_integral_value():
        raise argparse.ArgumentTypeError('--window-ms must resolve to whole nanoseconds (at least 0.000001 ms)')
    return int(nanoseconds)


def _window_count(duration_ns, bin_ns):
    count = max(1, (int(duration_ns) + bin_ns - 1) // bin_ns)
    if count > MAX_TIME_WINDOWS:
        raise ValueError('Requested --window-ms produces {:,} windows; increase it to stay within {:,} windows'.format(count, MAX_TIME_WINDOWS))
    return count


def _dash_bin(time_ns, duration_ns, bins, bin_ns=None):
    if bin_ns is None:
        bin_ns = max(1, (int(duration_ns) + bins - 1) // bins)
    return min(bins - 1, max(0, int(time_ns) // bin_ns))


def _dash_dict_rows(path, required, progress=None):
    if path is None or not Path(path).is_file():
        return
    try:
        csv.field_size_limit(16 * 1024 * 1024)
    except OverflowError:
        pass
    with Path(path).open(newline='', encoding='utf-8') as stream:
        source = _counted_lines(stream, _file_size(path), progress) if progress else stream
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not set(required).issubset(reader.fieldnames):
            raise ValueError('{}: expected columns {}'.format(path, ', '.join(required)))
        for row in reader:
            yield row


def detect_duration(output_dir, progress=None):
    maximum = 0
    path = Path(output_dir) / 'port_bandwidth.csv'
    if path.is_file():
        for row in _dash_dict_rows(path, ('time_ns',), progress):
            try:
                value = int(row['time_ns'])
                if value >= 0:
                    maximum = max(maximum, value)
            except (TypeError, ValueError, OverflowError):
                pass
    if maximum == 0:
        path = Path(output_dir) / 'fct.txt'
        if path.is_file():
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    cells = line.split()
                    try:
                        if len(cells) == 8:
                            start, duration = int(cells[5]), int(cells[6])
                            if start >= 0 and duration >= 0:
                                maximum = max(maximum, start + duration)
                    except (ValueError, OverflowError):
                        pass
    return max(1, maximum)


def read_ports(path, duration_ns, bins, npu_count=None, bin_ns=None,
               max_cells=2000000, progress=None, manifest=None):
    result = {'ports': [], 'rows': 0, 'invalid': 0, 'warnings': []}
    ports = {}
    cells = 0
    window_ns = bin_ns or max(1, (duration_ns + bins - 1) // bins)
    link_class_exact = {}
    link_class_pair = {}
    if isinstance(manifest, dict):
        for edge in manifest.get('links') or []:
            lc = edge.get('link_class')
            if not lc:
                continue
            lc = str(lc).lower()
            a, b = int(edge['src']), int(edge['dst'])
            bw = int(edge.get('bandwidth_bps', 0))
            for u, v in ((a, b), (b, a)):
                link_class_exact[(u, v, bw)] = lc
                link_class_pair.setdefault((u, v), lc)
    fields = ('time_ns', 'node_id', 'port_id', 'peer_node_id', 'link_bandwidth_bps',
              'interval_ns', 'tx_bytes', 'rx_bytes', 'tx_gbps', 'rx_gbps')
    for row in _dash_dict_rows(path, fields, progress):
        try:
            if None in row or any(row[key] is None for key in fields):
                raise ValueError('partial row')
            values = [int(row[key]) for key in fields[:8]]
            time_ns, node, port, peer, cap, interval, tx, rx = values
            tx_rate, rx_rate = float(row['tx_gbps']), float(row['rx_gbps'])
            if (min(time_ns, node, port, interval, tx, rx) < 0 or cap <= 0 or
                    not math.isfinite(tx_rate) or not math.isfinite(rx_rate) or min(tx_rate, rx_rate) < 0):
                raise ValueError('invalid value')
            key = node, port
            previous = ports.get(key)
            if previous is not None and (previous['peer'], previous['capacity_bps']) != (peer, cap):
                raise ValueError('port metadata changed')
            baseline = time_ns == 0 and interval == 0 and tx == rx == tx_rate == rx_rate == 0
            if not baseline and interval <= 0:
                raise ValueError('invalid interval')
            if previous is None:
                lc = link_class_exact.get((node, peer, cap)) or link_class_pair.get((node, peer))
                if npu_count is None:
                    group = lc or 'unknown'
                elif node >= npu_count:
                    group = 'transit'  # Exclude switch-side forwarding from fabric summaries.
                elif lc:
                    group = lc         # Separate GPU-side links by explicit link_class (nvlink/supernode/rdma).
                elif 0 <= peer < npu_count:
                    group = 'direct'
                else:
                    group = 'fabric'   # Count the GPU side of the GPU/switch boundary once.
                previous = ports[key] = {'node': node, 'port': port, 'peer': peer,
                                          'capacity_bps': cap, 'group': group, 'link_class': lc,
                                          'total_tx': 0, 'total_rx': 0, '_points': {}, '_last_time': -1}
            if time_ns <= previous['_last_time']:
                raise ValueError('duplicate or backwards timestamp')
            previous['_last_time'] = time_ns
            result['rows'] += 1
            if baseline:
                continue
            index = _dash_bin(max(0, time_ns - 1), duration_ns, bins, bin_ns)
            point = previous['_points'].get(index)
            if point is None:
                cells += 1
                point = previous['_points'][index] = [index, 0, 0, 0, 0.0, 0.0, None, None, min(window_ns, duration_ns - index * window_ns)]
            point[1] += tx
            point[2] += rx
            point[3] += interval
            point[4] = max(point[4], tx_rate)
            point[5] = max(point[5], rx_rate)
            previous['total_tx'] += tx
            previous['total_rx'] += rx
        except (KeyError, TypeError, ValueError, OverflowError):
            result['invalid'] += 1
        if cells > max_cells:
            raise ValueError('Port aggregation exceeds {} port/time cells; increase --window-ms or restrict the input.'.format(max_cells))
    for key in sorted(ports):
        port = ports[key]
        port['points'] = [point for _, point in sorted(port.pop('_points').items())]
        port.pop('_last_time', None)
        result['ports'].append(port)
    if result['invalid']:
        result['warnings'].append('{} malformed, duplicate, out-of-order or inconsistent port rows skipped.'.format(result['invalid']))
    return result


def read_flows(path, duration_ns, bins, max_samples=None, max_groups=None,
               bin_ns=None, max_size_cells=None, progress=None):
    result = {'groups': [], 'sample': [], 'count': 0, 'invalid': 0, 'sampled': False,
              'log_base': 1.2, 'size_mode': 'exact'}
    if path is None or not Path(path).is_file():
        return result
    groups = {}
    size_cells = 0
    rng = random.Random(0)
    log_base = math.log(1.2)
    def histogram(group, label, value):
        if value > 0:
            index = int(math.floor(math.log(value) / log_base))
            values = group[label]
            values[index] = values.get(index, 0) + 1
    with Path(path).open(encoding='utf-8') as stream:
        for line in (_counted_lines(stream, _file_size(path), progress) if progress else stream):
            cells = line.split()
            try:
                if len(cells) != 8:
                    raise ValueError('unexpected field count')
                sip, dip = int(cells[0], 16), int(cells[1], 16)
                sport, dport, size, start, fct, ideal = map(int, cells[2:])
                if min(sip, dip, sport, dport, size, start, fct, ideal) < 0:
                    raise ValueError('negative value')
                src, dst = (sip >> 8) & 0xffff, (dip >> 8) & 0xffff
                b = _dash_bin(start, duration_ns, bins, bin_ns)
            except (ValueError, OverflowError):
                result['invalid'] += 1
                continue
            key = src, dst, b
            if key not in groups:
                if max_groups is not None and len(groups) >= max_groups:
                    raise ValueError('Flow aggregation exceeds {} groups; increase --window-ms or select a smaller input.'.format(max_groups))
                groups[key] = {'src': src, 'dst': dst, 'bin': b, 'count': 0, 'bytes': 0,
                               'fct': {}, 'ideal': {}, 'size': {}, 'slow': {}}
            group = groups[key]
            group['count'] += 1
            group['bytes'] += size
            histogram(group, 'fct', fct)
            histogram(group, 'ideal', ideal)
            if fct > 0 and ideal > 0:
                histogram(group, 'slow', fct / ideal)
            item = group['size'].get(size)
            if item is None:
                size_cells += 1
                if max_size_cells is not None and size_cells > max_size_cells:
                    raise ValueError('Exact message-size aggregation exceeds {} size/time/src/dst cells; increase --window-ms.'.format(max_size_cells))
                item = group['size'][size] = [0, 0]
            item[0] += 1
            item[1] += size
            result['count'] += 1
            sample = [src, dst, sport, dport, size, start, fct, ideal]
            if max_samples is None or len(result['sample']) < max_samples:
                result['sample'].append(sample)
            elif max_samples:
                index = rng.randrange(result['count'])
                if index < max_samples:
                    result['sample'][index] = sample
    for key in sorted(groups):
        group = groups[key]
        for name in ('fct', 'ideal', 'slow'):
            group[name] = [[index, count] for index, count in sorted(group[name].items())]
        group['size'] = [[size, item[0], item[1]] for size, item in sorted(group['size'].items())]
        result['groups'].append(group)
    result['sampled'] = result['count'] > len(result['sample'])
    return result


def read_qps(path, duration_ns, bins, max_cells=2000000, bin_ns=None, progress=None):
    result = {'pairs': [], 'events': 0, 'invalid': 0, 'active_end': 0, 'warnings': []}
    fields = ('time_ns', 'src_node_id', 'dst_node_id', 'src_port', 'dst_port', 'size_bytes', 'rate_bps')
    active = {}
    pairs = {}
    timestamp = None
    touched = set()
    def point_for(data, index):
        return data['_points'].setdefault(index, [index, data['_rate'], data['_count'], data['_rate'], data['_count']])
    def flush():
        if timestamp is None:
            return
        b = _dash_bin(timestamp, duration_ns, bins, bin_ns)
        for pair in touched:
            data = pairs[pair]
            last = data['_bin']
            if last is not None and b > last:
                previous = data['_points'][last]
                for index in range(last + 1, b + 1):
                    data['_points'][index] = [index, previous[1], previous[2], previous[1], previous[2]]
            point = point_for(data, b)
            point[1] = data['_rate']
            point[2] = data['_count']
            point[3] = max(point[3], data['_rate'])
            point[4] = max(point[4], data['_count'])
            data['_bin'] = b
    for row in _dash_dict_rows(path, fields, progress):
        try:
            if None in row or any(row[key] is None for key in fields):
                raise ValueError('partial row')
            time_ns, src, dst, sport, dport, size, rate = [int(row[key]) for key in fields]
            if min(time_ns, src, dst, sport, dport, size, rate) < 0:
                raise ValueError('negative value')
        except (KeyError, TypeError, ValueError, OverflowError):
            result['invalid'] += 1
            continue
        if timestamp is not None and time_ns < timestamp:
            raise ValueError('{}: QP event timestamps moved backwards; input cannot reconstruct send-limit state.'.format(path))
        if timestamp is not None and time_ns != timestamp:
            flush()
            touched.clear()
        timestamp = time_ns
        pair = src, dst
        if pair not in pairs:
            if (len(pairs) + 1) * bins > max_cells:
                raise ValueError('QP aggregation exceeds {} pair/time cells; increase --window-ms or restrict the input.'.format(max_cells))
            pairs[pair] = {'src': src, 'dst': dst, '_rate': 0, '_count': 0, '_bin': None, '_points': {}}
            for b in range(_dash_bin(time_ns, duration_ns, bins, bin_ns) + 1):
                pairs[pair]['_points'][b] = [b, 0, 0, 0, 0]
        data = pairs[pair]
        key = src, dst, sport, dport, size
        previous = active.get(key, 0)
        data['_rate'] += rate - previous
        data['_count'] += int(rate > 0) - int(previous > 0)
        if rate:
            if len(active) >= 1000000 and key not in active:
                raise ValueError('More than 1,000,000 active QPs; restrict the input before generating a dashboard.')
            active[key] = rate
        else:
            active.pop(key, None)
        touched.add(pair)
        result['events'] += 1
    flush()
    for key in sorted(pairs):
        data = pairs[key]
        if data['_bin'] is not None:
            final = data['_points'][data['_bin']]
            for b in range(data['_bin'] + 1, bins):
                data['_points'][b] = [b, final[1], final[2], final[1], final[2]]
        result['pairs'].append({'src': data['src'], 'dst': data['dst'],
                                'points': [point for _, point in sorted(data['_points'].items())]})
    result['active_end'] = len(active)
    if result['invalid']:
        result['warnings'].append('{} malformed QP rows skipped; reconstructed state may be incomplete.'.format(result['invalid']))
    return result


def read_serving(path, max_samples=None):
    result = {'rows': [], 'count': 0, 'invalid': 0, 'sampled': False,
              'name': Path(path).stem if path is not None else '', 'max_end_ns': 0}
    fields = ('request id', 'instance id', 'arrival', 'latency', 'TTFT', 'TPOT')
    length_fields = ('input', 'output')
    rng = random.Random(0)
    for row in _dash_dict_rows(path, fields):
        try:
            if None in row or any(row[key] is None for key in fields):
                raise ValueError('partial row')
            request, instance = row['request id'], row['instance id']
            numbers = [float(row[key]) for key in fields[2:]]
            if any(not math.isfinite(value) or value < 0 for value in numbers):
                raise ValueError('invalid metric')
            lengths = []
            for key in length_fields:
                try:
                    value = int(row.get(key, ''))
                    lengths.append(value if value >= 0 else None)
                except (TypeError, ValueError, OverflowError):
                    lengths.append(None)
            parsed = [request, instance] + numbers + lengths
        except (KeyError, TypeError, ValueError, OverflowError):
            result['invalid'] += 1
            continue
        result['count'] += 1
        result['max_end_ns'] = max(result['max_end_ns'], numbers[0] + numbers[1])
        if max_samples is None or len(result['rows']) < max_samples:
            result['rows'].append(parsed)
        elif max_samples:
            index = rng.randrange(result['count'])
            if index < max_samples:
                result['rows'][index] = parsed
    result['sampled'] = result['count'] > len(result['rows'])
    result['rows'].sort(key=lambda row: row[2])
    return result


TRACE_PORT_COUNT = struct.Struct('<I')
TRACE_PORT = struct.Struct('<HBQ')
TRACE_WINDOW = struct.Struct('<I')
TRACE_RECORD = struct.Struct('<QHBBIIIHBBBB2x24s')
TRACE_DATA = struct.Struct('<HHIQHH')
TRACE_ACK = struct.Struct('<HHHHI4xQ')
TRACE_PFC = struct.Struct('<IIB')
TRACE_CNP = struct.Struct('<HBBHH')
TRACE_TCP = struct.Struct('<HH')
TRACE_EVENT_NAMES = {0: 'recv', 1: 'enqueue', 2: 'dequeue', 3: 'drop'}
TRACE_PROTOCOL_NAMES = {6: 'TCP', 17: 'UDP', 252: 'ACK', 253: 'NACK',
                        254: 'PFC', 255: 'CNP'}


def _trace_address(value):
    return '.'.join(str((value >> shift) & 255) for shift in (24, 16, 8, 0))


def _trace_payload(protocol, payload):
    if protocol == 17:
        sport, dport, seq, stamp, pg, size = TRACE_DATA.unpack_from(payload)
        return dict(sport=sport, dport=dport, seq=seq, stamp=stamp,
                    priority_group=pg, payload_bytes=size)
    if protocol in (252, 253):
        sport, dport, flags, pg, seq, stamp = TRACE_ACK.unpack_from(payload)
        return dict(sport=sport, dport=dport, seq=seq, stamp=stamp,
                    priority_group=pg, flags=flags)
    if protocol == 254:
        pause_time, queue_bytes, queue = TRACE_PFC.unpack_from(payload)
        return dict(pause_time=pause_time, queue_bytes=queue_bytes,
                    queue_index=queue)
    if protocol == 255:
        flow_id, queue, ecn, feedback, total = TRACE_CNP.unpack_from(payload)
        return dict(flow_id=flow_id, queue_index=queue, ecn=ecn,
                    feedback=feedback, total=total)
    if protocol == 6:
        sport, dport = TRACE_TCP.unpack_from(payload)
        return dict(sport=sport, dport=dport)
    return {}


def _trace_event_object(record, details=None):
    (timestamp, node, port, queue, queue_bytes, sip, dip, packet_bytes,
     protocol, event, ecn, node_type, payload) = record
    details = _trace_payload(protocol, payload) if details is None else details
    result = dict(time_ns=timestamp, node=node, port=port, queue=queue,
                  event=TRACE_EVENT_NAMES[event], queue_bytes=queue_bytes,
                  protocol=TRACE_PROTOCOL_NAMES.get(protocol, '0x%02x' % protocol),
                  src=(sip >> 8) & 65535, dst=(dip >> 8) & 65535,
                  src_ip=_trace_address(sip), dst_ip=_trace_address(dip),
                  packet_bytes=packet_bytes, ecn=ecn, node_type=node_type,
                  details=details)
    for key in ('sport', 'dport', 'seq', 'stamp'):
        if key in details:
            result[key] = details[key]
    return result


def _read_trace_python(path, duration_ns, bins, max_events=None, max_samples=1000,
                       index_stride=65536, progress=None, bin_ns=None, occupancy=None):
    """Stream this project's native x86-64 trace without expanding it to text.

    Queue values are event-time snapshots, not time-weighted occupancy. Header
    matches group observed packet events; they do not certify a unique route.
    The sparse index addresses the unchanged source file, not a copied trace.
    """
    if type(bins) is not int or not 1 <= bins <= MAX_TIME_WINDOWS:
        raise ValueError('Trace window count is out of bounds; increase --window-ms')
    if bin_ns is not None and (type(bin_ns) is not int or bin_ns < 1):
        raise ValueError('Trace window duration must be a positive integer number of nanoseconds')
    if max_events is not None and (type(max_events) is not int or max_events < 0):
        raise ValueError('Trace max_events must be a nonnegative integer')
    if type(max_samples) is not int or not 0 <= max_samples <= 100000:
        raise ValueError('Trace max_samples must be between 0 and 100000')
    if type(index_stride) is not int or index_stride < 1:
        raise ValueError('Trace index_stride must be a positive integer')
    if duration_ns is None:
        duration_ns = 1
    if isinstance(duration_ns, bool) or not isinstance(duration_ns, (int, float)):
        raise ValueError('Trace duration must be finite and nonnegative')
    if not math.isfinite(duration_ns) or duration_ns < 0:
        raise ValueError('Trace duration must be finite and nonnegative')
    duration_ns = max(1, int(duration_ns))
    result = dict(status='missing', file_bytes=0, header_bytes=0,
                  record_size=TRACE_RECORD.size, total_records=0, processed=0,
                  bin_ns=bin_ns or max(1, (duration_ns + bins - 1) // bins),
                  duration_ns=duration_ns, ports=[], queues=[], events=[],
                  drops=[], protocols=[], sample=[], packets=[], index=[],
                  source_fingerprint=None, warnings=[])
    if path is None:
        return result
    path = Path(path)
    if not path.exists():
        return result
    initial = path.stat()
    result['file_bytes'] = initial.st_size
    if not initial.st_size:
        result['status'] = 'empty'
        result['source_fingerprint'] = hashlib.sha256(b'').hexdigest()
        result['warnings'].append('Trace file is empty; no packet events were recorded.')
        return result
    if initial.st_size < TRACE_PORT_COUNT.size:
        raise ValueError('%s: missing or truncated trace header' % path)

    queues = {}
    event_bins = {}
    protocol_counts = Counter()
    drop_counts = Counter()
    sample = []
    packets = {}
    packet_seen = {}
    rng = random.Random(0)
    index = []
    max_queue_bins = 2000000
    queue_bin_count = 0
    max_index_entries = 100000
    stride = index_stride
    max_packets = 6
    max_packet_events = 128
    previous_time = -1
    processed = 0
    next_progress = 10000000

    with path.open('rb', buffering=4 * 1024 * 1024) as source:
        raw_count = source.read(TRACE_PORT_COUNT.size)
        if len(raw_count) != TRACE_PORT_COUNT.size:
            raise ValueError('%s: trace changed while reading the header' % path)
        port_count, = TRACE_PORT_COUNT.unpack(raw_count)
        source_digest = hashlib.sha256(raw_count)
        if port_count > 1000000:
            raise ValueError('%s: implausible trace port count %d' % (path, port_count))
        header_bytes = TRACE_PORT_COUNT.size + port_count * TRACE_PORT.size + TRACE_WINDOW.size
        if header_bytes > initial.st_size:
            raise ValueError('%s: truncated trace port header' % path)
        seen_ports = set()
        for _ in range(port_count):
            raw = source.read(TRACE_PORT.size)
            if len(raw) != TRACE_PORT.size:
                raise ValueError('%s: trace changed while reading the header' % path)
            source_digest.update(raw)
            node, port, rate = TRACE_PORT.unpack(raw)
            if rate <= 0 or (node, port) in seen_ports:
                raise ValueError('%s: invalid or duplicate trace port metadata' % path)
            seen_ports.add((node, port))
            result['ports'].append(dict(node=node, port=port, capacity_bps=rate))
        raw_window = source.read(TRACE_WINDOW.size)
        if len(raw_window) != TRACE_WINDOW.size:
            raise ValueError('%s: truncated trace window header' % path)
        source_digest.update(raw_window)
        result['header_bytes'] = header_bytes
        total, trailing = divmod(initial.st_size - header_bytes, TRACE_RECORD.size)
        result['total_records'] = total
        if trailing:
            result['warnings'].append(
                'Ignored %d trailing bytes from an incomplete record; all trace statistics are partial.' % trailing)
        if total:
            source.seek(header_bytes)
            first_record = source.read(TRACE_RECORD.size)
            if len(first_record) != TRACE_RECORD.size:
                raise ValueError('%s: trace changed while fingerprinting the first record' % path)
            source_digest.update(first_record)
            source.seek(header_bytes + (total - 1) * TRACE_RECORD.size)
            last_record = source.read(TRACE_RECORD.size)
            if len(last_record) != TRACE_RECORD.size:
                raise ValueError('%s: trace changed while finding the last timestamp' % path)
            source_digest.update(last_record)
            last_time, = struct.unpack_from('<Q', last_record)
            duration_ns = max(duration_ns, last_time, 1)
            result['duration_ns'] = duration_ns
            if bin_ns is not None:
                bins = _window_count(duration_ns, bin_ns)
            result['bin_ns'] = bin_ns or max(1, (duration_ns + bins - 1) // bins)
        # This bounded fingerprint catches accidental source substitution. It
        # is deliberately not a digest of every byte in a multi-gigabyte file.
        result['source_fingerprint'] = source_digest.hexdigest()
        source.seek(header_bytes)
        limit = total if max_events is None else min(total, max_events)
        result['status'] = ('partial' if trailing or limit < total else
                            'complete' if total else 'empty')
        if limit < total:
            result['warnings'].append(
                'Explicit event limit: processed only the first %d of %d records.' % (limit, total))
        while processed < limit:
            count = min(65536, limit - processed)
            raw = source.read(count * TRACE_RECORD.size)
            if len(raw) != count * TRACE_RECORD.size:
                raise ValueError('%s: trace changed while reading packet records' % path)
            for record in TRACE_RECORD.iter_unpack(raw):
                (timestamp, node, port, queue, queue_bytes, sip, dip, size,
                 protocol, event, ecn, node_type, payload) = record
                if timestamp < previous_time:
                    raise ValueError('%s: timestamps moved backwards at record %d' %
                                     (path, processed + 1))
                if event not in TRACE_EVENT_NAMES or node_type not in (0, 1) or ecn > 3:
                    raise ValueError('%s: invalid trace record fields at record %d' %
                                     (path, processed + 1))
                previous_time = timestamp
                if occupancy is not None:
                    occupancy.observe_record(record)
                if processed % stride == 0:
                    index.append([timestamp, header_bytes + processed * TRACE_RECORD.size])
                    if len(index) > max_index_entries:
                        index = index[::2]
                        stride *= 2
                bucket = min(bins - 1, timestamp // result['bin_ns'])
                counts = event_bins.get(bucket)
                if counts is None:
                    counts = event_bins[bucket] = [bucket, 0, 0, 0, 0, 0, 0, 0]
                counts[event + 1] += 1
                if event == 0:
                    counts[5] += int(ecn == 3)
                    counts[6] += int(protocol == 254)
                    counts[7] += int(protocol == 255)
                protocol_counts[protocol] += 1
                if event == 3:
                    drop_counts[(node, port)] += 1
                # MacRx reports qidx=0, which is not an observed queue snapshot.
                if node_type == 1 and event in (1, 2, 3):
                    queue_key = (node, port, queue)
                    if queue_key not in queues:
                        if len(queues) >= 65536:
                            raise ValueError('%s: more than 65536 queue identities; filter the trace first' % path)
                        queues[queue_key] = {}
                    queue_bins = queues[queue_key]
                    point = queue_bins.get(bucket)
                    if point is None:
                        queue_bin_count += 1
                        if queue_bin_count > max_queue_bins:
                            raise ValueError('%s: too many queue/time cells; increase --window-ms' % path)
                        queue_bins[bucket] = [bucket, queue_bytes, 1]
                    else:
                        point[1] = max(point[1], queue_bytes)
                        point[2] += 1
                details = None
                if protocol == 17:
                    # The first 16 bytes encode ports, sequence and timestamp.
                    # Keep their packed identity without allocating a dict for
                    # every UDP observation in multi-gigabyte traces.
                    packet_key = (sip, dip, payload[:16])
                    if packet_key not in packets and len(packets) < max_packets:
                        details = _trace_payload(protocol, payload)
                        identity_fields = (sip, dip, details['sport'], details['dport'],
                                           details['seq'], details['stamp'])
                        key_text = ':'.join(str(value) for value in identity_fields)
                        packets[packet_key] = dict(
                            key=key_text,
                            label='UDP %d→%d #%d; observed events' %
                                  ((sip >> 8) & 65535, (dip >> 8) & 65535, details['seq']),
                            events=[], truncated=False, ambiguous=False)
                        packet_seen[packet_key] = set()
                    if packet_key in packets:
                        packet = packets[packet_key]
                        if len(packet['events']) < max_packet_events:
                            event_object = _trace_event_object(record, details)
                            packet['events'].append(event_object)
                            fingerprint = (node, port, queue, event)
                            if fingerprint in packet_seen[packet_key]:
                                packet['ambiguous'] = True
                            packet_seen[packet_key].add(fingerprint)
                        else:
                            packet['truncated'] = True
                # Allocate detail dictionaries only for retained sample records.
                if processed < max_samples:
                    sample.append(_trace_event_object(record, details))
                elif max_samples:
                    selected = rng.randrange(processed + 1)
                    if selected < max_samples:
                        sample[selected] = _trace_event_object(record, details)
                processed += 1
            if progress is not None and processed >= next_progress:
                progress(processed, limit)
                next_progress = processed + 10000000
        final_fd = os.fstat(source.fileno())
    final_path = path.stat()
    identity = lambda stat: (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    if identity(initial) != identity(final_fd) or identity(initial) != identity(final_path):
        raise ValueError('%s: trace changed during parsing; rerun after the simulation completes' % path)
    if progress is not None:
        progress(processed, limit)
    result['processed'] = processed
    result['index'] = index
    result['index_stride'] = stride
    result['source_mtime_ns'] = initial.st_mtime_ns
    result['queues'] = [dict(node=node, port=port, queue=queue,
                             points=[points[b] for b in sorted(points)])
                        for (node, port, queue), points in sorted(queues.items())]
    result['events'] = [event_bins[b] for b in sorted(event_bins)]
    result['drops'] = [dict(node=node, port=port, count=count)
                       for (node, port), count in sorted(drop_counts.items())]
    result['protocols'] = [[TRACE_PROTOCOL_NAMES.get(protocol, '0x%02x' % protocol), count]
                           for protocol, count in sorted(protocol_counts.items())]
    result['sample'] = sorted(sample, key=lambda row: row['time_ns'])
    result['packets'] = list(packets.values())
    if packets:
        result['warnings'].append(
            'Packet timelines group observed UDP headers, not certified routes; retransmissions or reused identifiers can remain ambiguous.')
    return result


class FlowOccupancy:
    """Union completed flow lifetimes on ports observed in a packet trace.

    UDP identifies the forward flow, ACK/NACK identifies its reverse path.
    Only dequeue (TX) and receive (RX) establish directional participation.
    The metric deliberately includes inter-packet gaps, not byte serialization.
    NumPy is optional; the scalar backend is intended for smaller inputs.
    """

    def __init__(self, fct_path, ports, duration_ns, bin_ns,
                 max_memory_bytes=536870912, sample_every=1):
        from pathlib import Path
        try:
            import numpy as np
        except ImportError:
            np = None
        self._np = np
        self.duration_ns, self.bin_ns = int(duration_ns), int(bin_ns)
        if not 0 < self.duration_ns <= (1 << 63) - 1 or not 0 < self.bin_ns <= (1 << 63) - 1:
            raise ValueError('Flow occupancy needs a positive signed-64-bit duration and positive bin size')
        self.max_memory_bytes = int(max_memory_bytes)
        if self.max_memory_bytes <= 0:
            raise ValueError('Flow occupancy memory limit must be positive')
        self.sample_every = int(sample_every)
        if self.sample_every < 1:
            raise ValueError('Flow occupancy sampling stride must be at least 1')
        self._seen = 0
        self._queue = None
        self._error = None
        self._ports = []
        self._port_lookup = {}
        for port in ports:
            node, interface = int(port['node']), int(port['port'])
            if not 0 <= node <= 65535 or not 0 <= interface <= 255:
                raise ValueError('Flow occupancy port identity exceeds the native trace field width')
            key = node, interface
            if key in self._port_lookup:
                raise ValueError('Duplicate flow occupancy port identity')
            self._port_lookup[key] = len(self._ports)
            self._ports.append(key)
        self._words = (len(self._ports) + 63) // 64
        self._observed = set()
        self._covered_nodes = set()
        self._warnings = []
        self.matched_events = self.unmatched_events = 0
        self._unknown_udp = self._outside_udp = self._unmatched_ack = 0
        self.flow_count = 0
        self._status = 'complete'
        self._rows = self._membership = None
        self._path = Path(fct_path) if fct_path is not None else None
        self._identity = None
        self._memory_estimate = 0
        if self._path is None or not self._path.is_file():
            self._status = 'missing'
            self._warnings.append('Completed-flow file missing; flow-active occupancy is unknown.')
            return
        before = self._path.stat()
        self._identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        invalid = 0
        count = 0
        # Count first, then allocate exactly once: no Python object per large-run flow.
        with self._path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                if self._parse_row(line) is None:
                    invalid += 1
                else:
                    count += 1
        if invalid:
            self._warnings.append('Skipped %d malformed completed-flow rows.' % invalid)
        self.flow_count = count
        # Includes sort/union workspace and a bounded trace chunk; scalar tuples
        # and bigint membership use a conservative per-row allowance.
        estimate = count * ((104 + 16 * self._words) if np is not None else
                            (384 + 24 * self._words)) + 16777216
        self._memory_estimate = estimate
        if estimate > self.max_memory_bytes:
            self._unavailable('Flow lifetime index exceeds the occupancy memory limit.')
            return
        if np is not None:
            dtype = np.dtype([('key', '<u8'), ('start', '<u8'), ('end', '<u8')])
            self._rows = np.empty(count, dtype=dtype)
        else:
            self._rows = []
        position = 0
        with self._path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                row = self._parse_row(line)
                if row is None:
                    continue
                if position >= count:
                    self._unavailable('Completed-flow file changed during occupancy indexing.')
                    return
                if np is not None:
                    self._rows[position] = row
                else:
                    self._rows.append(row)
                position += 1
        after = self._path.stat()
        if (position != count or self._identity !=
                (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            self._unavailable('Completed-flow file changed during occupancy indexing.')
            return
        if not count:
            self._warnings.append('No valid completed-flow lifetimes were recorded.')
        if np is not None:
            self._rows.sort(order=('key', 'start', 'end'), kind='quicksort')
            self._lookup = self._rows[['key', 'start']]
            rows = self._rows
            # Plain uint64 columns search several times faster than the structured view.
            self._rkey = np.ascontiguousarray(rows['key'])
            self._rstart = np.ascontiguousarray(rows['start'])
            self._rend = np.ascontiguousarray(rows['end'])
            self._reused_tuples = bool(np.any(self._rkey[1:] == self._rkey[:-1]))
            overlap = ((rows['key'][1:] == rows['key'][:-1]) &
                       (rows['start'][1:] < rows['end'][:-1]))
            duplicate = ((rows['key'][1:] == rows['key'][:-1]) &
                         (rows['start'][1:] == rows['start'][:-1]))
            if np.any(overlap | duplicate):
                self._unavailable('Overlapping or duplicate lifetimes reuse a flow tuple; packet association is ambiguous.')
                return
            self._membership = np.zeros((count, 2, self._words), dtype=np.uint64)
            ordered_ports = sorted((node << 8 | port, i)
                                   for (node, port), i in self._port_lookup.items())
            self._port_keys = np.array([key for key, _ in ordered_ports], dtype=np.uint32)
            self._port_indices = np.array([i for _, i in ordered_ports], dtype=np.int64)
            # Direct (node, port) -> port index table: one gather replaces a search per record.
            self._port_table = np.full(1 << 24, -1, dtype=np.int32)
            self._port_table[self._port_keys] = self._port_indices
        else:
            self._rows.sort()
            for previous, current in zip(self._rows, self._rows[1:]):
                if previous[0] == current[0] and (current[1] < previous[2] or current[1] == previous[1]):
                    self._unavailable('Overlapping or duplicate lifetimes reuse a flow tuple; packet association is ambiguous.')
                    return
            self._membership = [[0, 0] for _ in self._rows]

    @staticmethod
    def _parse_row(line):
        cells = line.split()
        if len(cells) != 8:
            return None
        try:
            sip, dip = int(cells[0], 16), int(cells[1], 16)
            sport, dport, size, start, fct, ideal = map(int, cells[2:])
            if (not 0 <= sip <= 0xffffffff or not 0 <= dip <= 0xffffffff or
                    not 0 <= sport <= 65535 or not 0 <= dport <= 65535 or
                    min(size, start, fct, ideal) < 0 or
                    max(size, start, fct, ideal, start + fct) > 0xffffffffffffffff):
                return None
            key = (((sip >> 8) & 65535) << 48 | ((dip >> 8) & 65535) << 32 |
                   sport << 16 | dport)
            return key, start, start + fct
        except (ValueError, OverflowError):
            return None

    def _unavailable(self, warning):
        self._status = 'unavailable'
        self._warnings.append(warning)
        self._membership = None

    def mark_covered_nodes(self, nodes):
        """Certify trace configuration covered these nodes, including idle ports."""
        self._covered_nodes.update(int(node) for node in nodes)

    def observe(self, records):
        """Consume a read-only native NumPy record chunk without retaining it.

        With NumPy the chunk is copied to a bounded queue and matched on a worker thread, so
        record parsing and flow matching overlap (NumPy releases the GIL in its bulk operations).
        Chunks are handled strictly in order, so results equal the serial computation.
        """
        np = self._np
        if np is None:
            for record in records:
                self.observe_record(record)
            return
        if self._error is not None:
            raise self._error
        if not len(records) or self._status != 'complete' or not len(self._port_keys):
            return
        if self._queue is None:
            self._queue = queue.Queue(maxsize=8)
            threading.Thread(target=self._work, daemon=True).start()
        self._queue.put(records.copy())

    def _work(self):
        while True:
            chunk = self._queue.get()
            try:
                if self._error is None:
                    self._observe_chunk(chunk)
            except BaseException as error:
                self._error = error
            finally:
                self._queue.task_done()

    def _drain(self):
        if self._queue is not None:
            self._queue.join()
        if self._error is not None:
            raise self._error

    def _observe_chunk(self, records):
        np = self._np
        port_index = self._port_table[(records['node'].astype(np.uint32) << 8) |
                                      records['port'].astype(np.uint32)]
        valid_port = port_index >= 0
        present = np.bincount(port_index[valid_port], minlength=len(self._ports))
        self._observed.update(int(i) for i in np.flatnonzero(present))
        protocol, event = records['protocol'], records['event']
        eligible = (valid_port & ((event == 0) | (event == 2)) &
                    ((protocol == 17) | (protocol == 252) | (protocol == 253)))
        picked = np.flatnonzero(eligible)
        if not len(picked):
            return
        if self.sample_every > 1:
            # Deterministic stride over eligible events, independent of chunk boundaries.
            first_taken = (-self._seen) % self.sample_every
            self._seen += len(picked)
            picked = picked[first_taken::self.sample_every]
        count = len(picked)
        if not count:
            return
        protocol, event = protocol[picked], event[picked]
        ports = port_index[picked].astype(np.int64)
        if not self.flow_count:
            udp = int(np.count_nonzero(protocol == 17))
            self._unknown_udp += udp
            self._unmatched_ack += count - udp
            self.unmatched_events += count
            return
        times = records['time'][picked]
        src = ((records['src_ip'][picked].astype(np.uint64) >> 8) & 65535)
        dst = ((records['dst_ip'][picked].astype(np.uint64) >> 8) & 65535)
        sport = records['sport'][picked].astype(np.uint64)
        dport = records['dport'][picked].astype(np.uint64)
        reverse = protocol != 17
        keys = np.where(reverse,
                        (dst << 48) | (src << 32) | (dport << 16) | sport,
                        (src << 48) | (dst << 32) | (sport << 16) | dport)
        direction = (event == 0).astype(np.int64)
        rkey, rstart, rend = self._rkey, self._rstart, self._rend
        if not self._reused_tuples:
            # A chunk holds only a few distinct flows, so resolve each distinct tuple once and
            # fold the per-event work into (flow, port, direction) groups.
            distinct, inverse = np.unique(keys, return_inverse=True)
            inverse = inverse.reshape(-1)
            rows = np.searchsorted(rkey, distinct, side='right') - 1
            rows_clipped = np.maximum(rows, 0)
            known = (rows >= 0) & (rkey[rows_clipped] == distinct)
            inside = known[inverse] & (times >= rstart[rows_clipped][inverse]) & (times <= rend[rows_clipped][inverse])
            matches = int(np.count_nonzero(inside))
            self.matched_events += matches
            self.unmatched_events += count - matches
            if matches:
                span = 2 * len(self._ports)
                if len(distinct) * span <= 4000000:
                    group = inverse[inside] * span + ports[inside] * 2 + direction[inside]
                    present = np.flatnonzero(np.bincount(group, minlength=len(distinct) * span))
                    flow, rest = present // span, present % span
                    port, side = rest // 2, rest % 2
                    np.bitwise_or.at(self._membership, (rows[flow], side, port // 64),
                                     np.left_shift(np.uint64(1), (port % 64).astype(np.uint64)))
                else:
                    bits = np.left_shift(np.uint64(1), (ports[inside] % 64).astype(np.uint64))
                    np.bitwise_or.at(self._membership,
                                     (rows[inverse[inside]], direction[inside], ports[inside] // 64), bits)
            if matches != count:
                miss = ~inside
                udp = protocol[miss] == 17
                known_miss = known[inverse][miss]
                self._unknown_udp += int(np.count_nonzero(udp & ~known_miss))
                self._outside_udp += int(np.count_nonzero(udp & known_miss))
                self._unmatched_ack += int(np.count_nonzero(~udp))
            return
        # Tuples reused by consecutive lifetimes need the per-event lifetime search.
        indices = np.searchsorted(rkey, keys, side='right') - 1
        clipped = np.maximum(indices, 0)
        while True:
            step = ((indices > 0) & (rstart[clipped] > times) &
                    (rkey[np.maximum(clipped - 1, 0)] == keys))
            if not np.any(step):
                break
            indices[step] -= 1
            clipped = np.maximum(indices, 0)
        matched = ((indices >= 0) & (rkey[clipped] == keys) &
                   (rstart[clipped] <= times) & (rend[clipped] >= times))
        matches = int(np.count_nonzero(matched))
        self.matched_events += matches
        self.unmatched_events += count - matches
        if matches:
            bits = np.left_shift(np.uint64(1), (ports[matched] % 64).astype(np.uint64))
            np.bitwise_or.at(self._membership, (indices[matched], direction[matched], ports[matched] // 64), bits)
        if matches != count:
            misses = ~matched
            missing_keys = keys[misses]
            first = np.searchsorted(rkey, missing_keys)
            known = ((first < self.flow_count) &
                     (rkey[np.minimum(first, self.flow_count - 1)] == missing_keys))
            udp = protocol[misses] == 17
            self._unknown_udp += int(np.count_nonzero(udp & ~known))
            self._outside_udp += int(np.count_nonzero(udp & known))
            self._unmatched_ack += int(np.count_nonzero(~udp))

    def observe_record(self, record):
        """Scalar hook accepting TRACE_RECORD tuples or named NumPy records."""
        import bisect
        import struct
        if self._status != 'complete':
            return
        time, node, port = int(record[0]), int(record[1]), int(record[2])
        port_index = self._port_lookup.get((node, port))
        if port_index is None:
            return
        self._observed.add(port_index)
        protocol, event = int(record[8]), int(record[9])
        if event not in (0, 2) or protocol not in (17, 252, 253):
            return
        if len(record) == 13:
            sport, dport = struct.unpack_from('<HH', record[12])
        else:
            sport, dport = int(record[12]), int(record[13])
        src, dst = (int(record[5]) >> 8) & 65535, (int(record[6]) >> 8) & 65535
        if protocol != 17:
            src, dst, sport, dport = dst, src, dport, sport
        key = src << 48 | dst << 32 | sport << 16 | dport
        if self._np is not None:
            # Scalar trace parsing must remain usable even when NumPy is installed.
            np = self._np
            query = np.zeros(1, dtype=self._lookup.dtype)
            query['key'], query['start'] = key, time
            index = int(np.searchsorted(self._lookup, query, side='right')[0]) - 1
            valid = index >= 0 and int(self._rows['key'][index]) == key and int(self._rows['end'][index]) >= time
            first = int(np.searchsorted(self._rows['key'], key))
            known = first < self.flow_count and int(self._rows['key'][first]) == key
        else:
            index = bisect.bisect_right(self._rows, (key, time, 0xffffffffffffffff)) - 1
            valid = index >= 0 and self._rows[index][0] == key and self._rows[index][2] >= time
            first = bisect.bisect_left(self._rows, (key, 0, 0))
            known = first < self.flow_count and self._rows[first][0] == key
        if valid:
            self.matched_events += 1
            direction = int(event == 0)
            if self._np is not None:
                self._membership[index, direction, port_index // 64] |= self._np.uint64(1 << (port_index % 64))
            else:
                self._membership[index][direction] |= 1 << port_index
        else:
            self.unmatched_events += 1
            if protocol != 17:
                self._unmatched_ack += 1
            elif known:
                self._outside_udp += 1
            else:
                self._unknown_udp += 1

    def _union_bins(self, port_index, direction, horizon, bins):
        np = self._np
        if np is not None:
            selected = (self._membership[:, direction, port_index // 64] &
                        np.uint64(1 << (port_index % 64))) != 0
            starts = self._rows['start'][selected]
            ends = np.minimum(self._rows['end'][selected], np.uint64(horizon))
            keep = ends > starts
            starts, ends = starts[keep].astype(np.int64), ends[keep].astype(np.int64)
            result = np.zeros(bins, dtype=np.int64)
            if not len(starts):
                return result
            order = np.argsort(starts)
            starts, ends = starts[order], ends[order]
            running = np.maximum.accumulate(ends)
            groups = np.r_[0, np.flatnonzero(starts[1:] > running[:-1]) + 1]
            starts, ends = starts[groups], running[np.r_[groups[1:] - 1, len(running) - 1]]
            first, last = starts // self.bin_ns, (ends - 1) // self.bin_ns
            same = first == last
            np.add.at(result, first[same], ends[same] - starts[same])
            first, last, starts, ends = first[~same], last[~same], starts[~same], ends[~same]
            np.add.at(result, first, (first + 1) * self.bin_ns - starts)
            np.add.at(result, last, ends - last * self.bin_ns)
            delta = np.zeros(bins + 1, dtype=np.int64)
            np.add.at(delta, first + 1, self.bin_ns)
            np.add.at(delta, last, -self.bin_ns)
            result += np.cumsum(delta[:-1])
            return result
        intervals = sorted((start, min(end, horizon)) for i, (_, start, end) in enumerate(self._rows)
                           if self._membership[i][direction] & (1 << port_index) and start < min(end, horizon))
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        result = [0] * bins
        for start, end in merged:
            while start < end:
                bucket = start // self.bin_ns
                edge = min(end, (bucket + 1) * self.bin_ns)
                result[bucket] += edge - start
                start = edge
        return result

    def finish(self, duration_ns=None, complete=True):
        """Return exact per-window lifetime unions; incomplete inputs stay unknown."""
        self._drain()
        horizon = self.duration_ns if duration_ns is None else int(duration_ns)
        if not 0 < horizon <= (1 << 63) - 1:
            raise ValueError('Flow occupancy horizon must be a positive signed-64-bit integer')
        warnings = list(self._warnings)
        status = self._status
        if self._identity is not None:
            try:
                after = self._path.stat()
                identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            except OSError:
                identity = None
            if identity != self._identity:
                status = 'unavailable'
                warnings.append('Completed-flow file changed after occupancy indexing.')
        if self._unknown_udp:
            status = 'unavailable'
            warnings.append('%d UDP TX/RX events have no completed-flow tuple; occupancy coverage is incomplete.' % self._unknown_udp)
        if self._outside_udp:
            warnings.append('%d UDP TX/RX events fall outside known completed-flow lifetimes and were excluded.' % self._outside_udp)
        if self._unmatched_ack:
            warnings.append('%d ACK/NACK TX/RX events have no matching active lifetime and were excluded.' % self._unmatched_ack)
        if self.sample_every > 1:
            warnings.append('Approximate: only every %d-th eligible packet event was examined, so a flow seen on a port '
                            'only by skipped events is missing from that port occupancy.' % self.sample_every)
        if not complete and status == 'complete':
            status = 'partial'
            warnings.append('Packet trace coverage is partial; flow-active occupancy is not certified.')
        result = dict(status=status, method='flow_active_union', ports=[],
                      matched_events=self.matched_events, unmatched_events=self.unmatched_events,
                      flow_count=self.flow_count, warnings=warnings,
                      unknown_udp_events=self._unknown_udp, outside_lifetime_udp_events=self._outside_udp,
                      unmatched_ack_events=self._unmatched_ack)
        if status != 'complete':
            return result
        bins = (horizon + self.bin_ns - 1) // self.bin_ns
        observed = self._observed | {i for i, (node, _) in enumerate(self._ports) if node in self._covered_nodes}
        cells = len(observed) * bins
        if (cells > 2000000 or self._memory_estimate + cells * 192 + bins * 32 > self.max_memory_bytes):
            result['status'] = 'unavailable'
            warnings.append('Flow occupancy port/window output exceeds the memory limit; increase the window size.')
            return result
        if len(observed) < len(self._ports):
            warnings.append('%d ports were not observed or explicitly covered by tracing; their occupancy is unknown.' %
                            (len(self._ports) - len(observed)))
        for i in sorted(observed):
            tx = self._union_bins(i, 0, horizon, bins)
            rx = self._union_bins(i, 1, horizon, bins)
            node, port = self._ports[i]
            result['ports'].append(dict(node=node, port=port, points=[
                [bucket, int(tx[bucket]), int(rx[bucket]), min(self.bin_ns, horizon - bucket * self.bin_ns)]
                for bucket in range(bins)]))
        return result


def _read_trace_numpy(path, duration_ns, bins, max_events=None, max_samples=1000,
                      index_stride=65536, progress=None, bin_ns=None, occupancy=None):
    """Read native records in bounded NumPy chunks; NumPy is an optional import.

    The occupancy observer consumes each read-only chunk before its buffer is
    released. It must copy any data it needs to retain beyond observe().
    """
    import numpy as np

    # Reuse the reference header parser, validation and bounded fingerprint.
    # Check identity across that separate open as well as across the full scan.
    identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    source_path = None if path is None else Path(path)
    initial = source_path.stat() if source_path is not None and source_path.exists() else None
    if max_events is not None and (type(max_events) is not int or max_events < 0):
        raise ValueError('Trace max_events must be a nonnegative integer')
    if type(max_samples) is not int or not 0 <= max_samples <= 100000:
        raise ValueError('Trace max_samples must be between 0 and 100000')
    result = _read_trace_python(path, duration_ns, bins, max_events=0,
                                max_samples=0, index_stride=index_stride, bin_ns=bin_ns)
    result['sampling_method'] = 'uniform'
    if initial is None or result['file_bytes'] == 0:
        if initial is not None and identity(initial) != identity(source_path.stat()):
            raise ValueError('%s: trace changed during parsing; rerun after the simulation completes' % path)
        return result
    if identity(initial) != identity(source_path.stat()):
        raise ValueError('%s: trace changed during parsing; rerun after the simulation completes' % path)
    total = result['total_records']
    limit = total if max_events is None else min(total, max_events)
    trailing = (result['file_bytes'] - result['header_bytes']) % TRACE_RECORD.size
    result['warnings'] = [warning for warning in result['warnings']
                          if not warning.startswith('Explicit event limit:')]
    result['status'] = ('partial' if trailing or limit < total else
                        'complete' if total else 'empty')
    if limit < total:
        result['warnings'].append(
            'Explicit event limit: processed only the first %d of %d records.' % (limit, total))
    if bin_ns is not None and total:
        bins = _window_count(result['duration_ns'], bin_ns)
    dtype = np.dtype({
        'names': ['time', 'node', 'port', 'queue', 'queue_bytes', 'src_ip', 'dst_ip',
                  'packet_bytes', 'protocol', 'event', 'ecn', 'node_type',
                  'sport', 'dport', 'seq', 'stamp'],
        'formats': ['<u8', '<u2', 'u1', 'u1', '<u4', '<u4', '<u4', '<u2',
                    'u1', 'u1', 'u1', 'u1', '<u2', '<u2', '<u4', '<u8'],
        'offsets': [0, 8, 10, 11, 12, 16, 20, 24, 26, 27, 28, 29, 32, 34, 36, 40],
        'itemsize': 56})
    event_counts = np.zeros((bins, 7), dtype=np.uint64)
    protocol_counts = np.zeros(256, dtype=np.uint64)
    drop_counts = Counter()
    queues = {}
    queue_identities = set()
    queue_cells = 0
    packets, packet_seen = {}, {}
    sample = []
    sample_indices = sorted(random.Random(0).sample(range(limit), min(limit, max_samples)))
    sample_cursor = 0
    index, stride = [], index_stride
    processed, previous_time, next_progress = 0, -1, 10000000
    chunk_records = 262144
    packet_fields = ('src_ip', 'dst_ip', 'sport', 'dport', 'seq', 'stamp')

    def unpack_at(raw, offset):
        return TRACE_RECORD.unpack_from(raw, int(offset) * TRACE_RECORD.size)

    def changed():
        raise ValueError('%s: trace changed during parsing; rerun after the simulation completes' % path)

    with source_path.open('rb', buffering=4 * 1024 * 1024) as source:
        if identity(initial) != identity(os.fstat(source.fileno())):
            changed()
        source.seek(result['header_bytes'])
        while processed < limit:
            count = min(chunk_records, limit - processed)
            raw = source.read(count * TRACE_RECORD.size)
            if len(raw) != count * TRACE_RECORD.size:
                raise ValueError('%s: trace changed while reading packet records' % path)
            records = np.frombuffer(raw, dtype=dtype)
            times = records['time']
            backwards = np.flatnonzero(times[1:] < times[:-1])
            bad_time = (0 if int(times[0]) < previous_time else
                        int(backwards[0]) + 1 if backwards.size else count)
            bad_fields = np.flatnonzero((records['event'] > 3) |
                                        (records['node_type'] > 1) | (records['ecn'] > 3))
            bad_field = int(bad_fields[0]) if bad_fields.size else count
            if bad_time < count and bad_time <= bad_field:
                raise ValueError('%s: timestamps moved backwards at record %d' %
                                 (path, processed + bad_time + 1))
            if bad_field < count:
                raise ValueError('%s: invalid trace record fields at record %d' %
                                 (path, processed + bad_field + 1))
            previous_time = int(times[-1])
            position = ((processed + stride - 1) // stride) * stride
            while position < processed + count:
                available = (processed + count - 1 - position) // stride + 1
                take = min(available, 100001 - len(index))
                positions = np.arange(position, position + take * stride, stride, dtype=np.int64)
                for offset, timestamp in zip(positions, times[positions - processed]):
                    index.append([int(timestamp), result['header_bytes'] + int(offset) * 56])
                position += take * stride
                if len(index) > 100000:
                    index = index[::2]
                    last_processed = position - stride
                    stride *= 2
                    position = ((last_processed + stride) // stride) * stride
            buckets = np.minimum(times // result['bin_ns'], bins - 1).astype(np.int64)
            event = records['event']
            protocol = records['protocol']
            flat = buckets * 4 + event
            event_counts[:, :4] += np.bincount(flat, minlength=bins * 4).reshape(bins, 4).astype(np.uint64)
            recv = event == 0
            for column, mask in ((4, recv & (records['ecn'] == 3)),
                                 (5, recv & (protocol == 254)),
                                 (6, recv & (protocol == 255))):
                event_counts[:, column] += np.bincount(buckets[mask], minlength=bins).astype(np.uint64)
            protocol_counts += np.bincount(protocol, minlength=256).astype(np.uint64)
            drop_mask = event == 3
            drop_ports = ((records['node'][drop_mask].astype(np.uint32) << 8) |
                          records['port'][drop_mask])
            values, counts = np.unique(drop_ports, return_counts=True)
            for value, observed in zip(values, counts):
                drop_counts[(int(value) >> 8, int(value) & 255)] += int(observed)
            queue_mask = (records['node_type'] == 1) & (event != 0)
            if np.any(queue_mask):
                selected = records[queue_mask]
                queue_ids = ((selected['node'].astype(np.uint64) << 16) |
                             (selected['port'].astype(np.uint64) << 8) | selected['queue'])
                cells = queue_ids * np.uint64(bins) + buckets[queue_mask].astype(np.uint64)
                order = np.argsort(cells, kind='stable')
                ordered = cells[order]
                starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
                unique_cells = ordered[starts]
                maxima = np.maximum.reduceat(selected['queue_bytes'][order], starts)
                observations = np.diff(np.r_[starts, len(ordered)]).astype(np.uint64)
                for cell, maximum, observations_count in zip(unique_cells, maxima, observations):
                    queue_id, bucket = divmod(int(cell), bins)
                    if queue_id not in queue_identities:
                        queue_identities.add(queue_id)
                        if len(queue_identities) > 65536:
                            raise ValueError('%s: more than 65536 queue identities; filter the trace first' % path)
                    points = queues.setdefault(queue_id, {})
                    point = points.get(bucket)
                    if point is None:
                        queue_cells += 1
                        if queue_cells > 2000000:
                            raise ValueError('%s: too many queue/time cells; increase --window-ms' % path)
                        points[bucket] = [bucket, int(maximum), int(observations_count)]
                    else:
                        point[1] = max(point[1], int(maximum))
                        point[2] += int(observations_count)
            # At most six vector comparisons discover/retain packet identities.
            udp = protocol == 17
            remaining = udp.copy()
            packet_masks = {}
            for key in packets:
                mask = udp.copy()
                for field, value in zip(packet_fields, key):
                    mask &= records[field] == value
                packet_masks[key] = mask
                remaining &= ~mask
            while len(packets) < 6 and np.any(remaining):
                first = int(np.flatnonzero(remaining)[0])
                key = tuple(int(records[field][first]) for field in packet_fields)
                sip, dip, sport, dport, seq, stamp = key
                packets[key] = dict(
                    key=':'.join(str(value) for value in key),
                    label='UDP %d→%d #%d; observed events' %
                          ((sip >> 8) & 65535, (dip >> 8) & 65535, seq),
                    events=[], truncated=False, ambiguous=False)
                packet_seen[key] = set()
                mask = udp.copy()
                for field, value in zip(packet_fields, key):
                    mask &= records[field] == value
                packet_masks[key] = mask
                remaining &= ~mask
            for key, mask in packet_masks.items():
                packet = packets[key]
                room = 128 - len(packet['events'])
                observed = int(np.count_nonzero(mask))
                if observed > room:
                    packet['truncated'] = True
                if not room:
                    continue
                for offset in np.flatnonzero(mask)[:room]:
                    record = unpack_at(raw, offset)
                    packet['events'].append(_trace_event_object(record))
                    fingerprint = (record[1], record[2], record[3], record[9])
                    if fingerprint in packet_seen[key]:
                        packet['ambiguous'] = True
                    packet_seen[key].add(fingerprint)
            while sample_cursor < len(sample_indices) and sample_indices[sample_cursor] < processed + count:
                sample.append(_trace_event_object(unpack_at(raw, sample_indices[sample_cursor] - processed)))
                sample_cursor += 1
            if occupancy is not None:
                occupancy.observe(records)
            processed += count
            if progress is not None and processed >= next_progress:
                progress(processed, limit)
                next_progress = processed + 10000000
        if identity(initial) != identity(os.fstat(source.fileno())):
            changed()
    if identity(initial) != identity(source_path.stat()):
        changed()
    if progress is not None:
        progress(processed, limit)
    result['processed'] = processed
    result['index'], result['index_stride'] = index, stride
    result['source_mtime_ns'] = initial.st_mtime_ns
    result['events'] = [[int(bucket)] + [int(value) for value in event_counts[bucket]]
                        for bucket in np.flatnonzero(np.any(event_counts, axis=1))]
    result['queues'] = [dict(node=queue_id >> 16, port=(queue_id >> 8) & 255,
                             queue=queue_id & 255,
                             points=[points[bucket] for bucket in sorted(points)])
                        for queue_id, points in sorted(queues.items())]
    result['drops'] = [dict(node=node, port=port, count=count)
                       for (node, port), count in sorted(drop_counts.items())]
    result['protocols'] = [[TRACE_PROTOCOL_NAMES.get(int(protocol), '0x%02x' % protocol),
                            int(protocol_counts[protocol])]
                           for protocol in np.flatnonzero(protocol_counts)]
    result['sample'] = sorted(sample, key=lambda row: row['time_ns'])
    result['packets'] = list(packets.values())
    if packets:
        result['warnings'].append(
            'Packet timelines group observed UDP headers, not certified routes; retransmissions or reused identifiers can remain ambiguous.')
    return result


def read_trace(path, duration_ns, bins, max_events=None, max_samples=1000,
               index_stride=65536, progress=None, bin_ns=None, occupancy=None,
               engine='auto'):
    """Select bounded optional NumPy acceleration or the portable reference reader."""
    if engine not in ('auto', 'python', 'numpy'):
        raise ValueError('Unknown trace engine: {}'.format(engine))
    use_numpy = False
    if engine != 'python':
        try:
            import numpy
            use_numpy = True
        except ImportError:
            if engine == 'numpy':
                raise ValueError('The numpy trace engine requires NumPy; install it or use --trace-engine auto')
    reader = _read_trace_numpy if use_numpy else _read_trace_python
    result = reader(path, duration_ns, bins, max_events, max_samples,
                    index_stride, progress, bin_ns, occupancy)
    result['engine'] = 'numpy' if use_numpy else 'python'
    return result


def _trace_coverage(path):
    """Read the explicit node list; header ports alone do not prove idle coverage."""
    if path is None or not Path(path).is_file():
        return []
    try:
        fields = [int(value) for value in Path(path).read_text().split()]
        if fields and fields[0] == len(fields) - 1 and all(0 <= n <= 65535 for n in fields[1:]):
            return sorted(set(fields[1:]))
    except (ValueError, OSError):
        pass
    return []


def attach_flow_occupancy(ports, occupancy, duration_ns, bin_ns):
    """Merge lifetime unions separately from sampled byte/rate intervals."""
    ports['utilization_source'] = occupancy.get('method', 'flow_active_union')
    ports['utilization_status'] = occupancy.get('status', 'missing')
    ports['warnings'].extend(occupancy.get('warnings', []))
    records = {(p['node'], p['port']): p for p in ports['ports']}
    for active in occupancy.get('ports', []):
        port = records.get((active['node'], active['port']))
        if port is None:
            continue
        points = {r[0]: r for r in port['points']}
        for index, tx, rx, total in active['points']:
            point = points.setdefault(index, [index, 0, 0, 0, 0.0, 0.0, None, None, total])
            point[6:9] = [tx, rx, total]
        port['points'] = [points[b] for b in sorted(points)]


DASHBOARD_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ · Network Observatory</title>
<style>
:root{color-scheme:dark;--bg:#111217;--panel:#181b1f;--raised:#20242a;--border:#30353e;--text:#e2e5eb;--muted:#9ba5b4;--green:#73bf69;--blue:#5794f2;--orange:#ff9830;--red:#f2495c;--purple:#b877d9;--cyan:#56d0df;--control-bg:#181c22;--control-border:#414955;--rail-bg:#191c21;--rail-text:#a8b4c4;--hover-bg:#2b313b;--toolbar-bg:rgba(17,18,23,.97);--primary-bg:#24569c;--primary-border:#3775c9;--primary-text:#e2e5eb;--soft-text:#bdc6d4;--row-border:#2b3039;--th-bg:#22262d;--th-text:#c7d1df;--foot-border:#272c34;--notice-bg:#252119;--notice-text:#e2cba5;--port-border:#4c6175;--port-bg:rgba(19,26,34,.94);--port-text:#deebfa;--port-hover-bg:#20394a;--strong-text:#fff;--c-text:#bdc6d4;--c-tip-bg:#21262f;--c-tip-border:#434c5a;--c-tip-text:#e5eaf2;--c-legend:#aeb8c8;--c-slider:#343b48;--c-axis-text:#99a5b7;--c-axis-line:#414955;--c-split:#282e38;--c-cat-text:#aab5c4;--c-heat:#192734,#286382,#56b6b2,#e6d061,#ed8547;--c-emphasis:#d8e2f0;--c-pie-label:#c0c9d6;--c-diag:#8896a9;--c-label-bg:rgba(24,27,31,.88);--c-edge:#64748a;--c-node-label:#d8e0ed;--topo-nvlink:#2ecc71;--topo-supernode:#a78bfa;--topo-rdma:#4f8cff;--topo-other:#94a3b8;--topo-select:#fbbf24;--topo-node-bg:rgba(255,255,255,.03);--topo-gpu-bg:#22262e;--topo-sw-bg:#181b1f}
@media (prefers-color-scheme: light){:root{color-scheme:light;--bg:#f3f5f8;--panel:#ffffff;--raised:#eef1f5;--border:#d3d9e1;--text:#1f2933;--muted:#5b6776;--green:#2b8a3e;--blue:#1c6dd0;--orange:#d9730d;--red:#d6293e;--purple:#8e44ad;--cyan:#0b7285;--control-bg:#ffffff;--control-border:#b4bcc8;--rail-bg:#e8ecf1;--rail-text:#4a5666;--hover-bg:#d9e0e8;--toolbar-bg:rgba(243,245,248,.97);--primary-bg:#2b6fd1;--primary-border:#1f58a8;--primary-text:#ffffff;--soft-text:#3a4553;--row-border:#e3e7ed;--th-bg:#eef1f5;--th-text:#3a4553;--foot-border:#e3e7ed;--notice-bg:#fff6e0;--notice-text:#7a5200;--port-border:#8aa0b8;--port-bg:rgba(255,255,255,.95);--port-text:#27415c;--port-hover-bg:#dbeafe;--strong-text:#000;--c-text:#3a4553;--c-tip-bg:#ffffff;--c-tip-border:#c3cad4;--c-tip-text:#1f2933;--c-legend:#4a5666;--c-slider:#c3cad4;--c-axis-text:#5b6776;--c-axis-line:#aab3bf;--c-split:#e3e7ed;--c-cat-text:#4a5666;--c-heat:#eaf1f8,#9ec9e2,#4fb3ae,#e9c349,#e8743b;--c-emphasis:#1f2933;--c-pie-label:#3a4553;--c-diag:#7a8696;--c-label-bg:rgba(255,255,255,.9);--c-edge:#8a97a8;--c-node-label:#1f2933;--topo-nvlink:#22a055;--topo-supernode:#8b5cf6;--topo-rdma:#2563eb;--topo-other:#64748b;--topo-select:#d97706;--topo-node-bg:rgba(15,23,42,.03);--topo-gpu-bg:#f4f7fb;--topo-sw-bg:#ffffff}}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:155px}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Microsoft YaHei","Noto Sans CJK SC",sans-serif}button,input,select{font:inherit}button,select,input{color:var(--text);background:var(--control-bg);border:1px solid var(--control-border);border-radius:4px;padding:6px 9px}button{cursor:pointer}button:hover{border-color:var(--blue)}button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--cyan);outline-offset:3px}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}label{display:inline-flex;align-items:center;gap:7px;color:var(--muted);font-size:12px}h1,h2,h3,p{margin:0}h1{font-size:24px;font-weight:600;letter-spacing:-.5px}h2{font-size:17px;font-weight:550}h3{font-size:13px;font-weight:550}small,.muted{color:var(--muted)}.rail{width:64px;position:fixed;inset:0 auto 0 0;background:var(--rail-bg);border-right:1px solid var(--border);display:flex;align-items:center;flex-direction:column;gap:20px;padding:17px 7px;z-index:10}.brand{font-size:26px;color:var(--orange);font-weight:700}.brand svg{display:block;width:36px;height:auto}.rail a{display:flex;width:42px;height:42px;align-items:center;justify-content:center;color:var(--rail-text);border-radius:7px;font-size:18px}.rail a:hover{background:var(--hover-bg);color:var(--text);text-decoration:none}.rail .rail-bottom{margin-top:auto}.shell{margin-left:64px;max-width:2200px}.topbar{padding:15px 25px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:15px}.breadcrumb{font-size:12px;color:var(--muted);letter-spacing:.3px}.offline{color:var(--green);font-size:12px;white-space:nowrap}.page-head{padding:20px 25px 16px;display:flex;align-items:end;justify-content:space-between;gap:15px}.eyebrow{font-size:10px;letter-spacing:2px;color:var(--cyan);margin-bottom:6px}.subtitle{color:var(--muted);font-size:12px;margin-top:5px}.toolbar{position:sticky;top:0;z-index:8;background:var(--toolbar-bg);border-block:1px solid var(--border);padding:12px 25px;display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;backdrop-filter:blur(12px)}.toolbar label{max-width:100%;flex-wrap:wrap}.toolbar input[type=number]{width:120px}.toolbar input[type=range]{width:125px;padding:0;accent-color:var(--blue)}.primary{background:var(--primary-bg);border-color:var(--primary-border);color:var(--primary-text)}.badge{font-size:10px;padding:3px 7px;border:1px solid var(--border);border-radius:4px;color:var(--muted);white-space:nowrap}.badge.green{color:var(--green)}.badge.orange{color:var(--orange)}main{padding:18px 25px 30px}.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px;margin-bottom:25px}.kpi{background:var(--panel);border:1px solid var(--border);border-radius:5px;padding:15px 17px;min-width:0}.kpi .label{font-size:11px;color:var(--muted)}.kpi .value{font-size:27px;font-weight:550;font-variant-numeric:tabular-nums;margin-top:5px;color:var(--green)}.kpi:nth-child(2n) .value{color:var(--blue)}.kpi .unit{font-size:11px;color:var(--muted);margin-top:3px}.section[hidden],#kpis[hidden]{display:none!important}.rail a.active{background:var(--hover-bg);color:var(--text)}.section{margin:0 0 28px}.section-head{display:flex;align-items:center;justify-content:space-between;margin:0 0 12px;gap:12px}.section-title{display:flex;align-items:center;gap:10px}.section-num{color:var(--cyan);font:12px ui-monospace,monospace}.section-hint{font-size:11px;color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:12px}.panel{grid-column:span 6;background:var(--panel);border:1px solid var(--border);border-radius:5px;min-width:0;overflow:hidden}.scatter-panel{display:flex;flex-direction:column}.scatter-panel>.chart{margin-top:auto;flex-shrink:0;height:324px}@media(min-width:1700px){.scatter-panel>.chart{height:354px}}@media(max-width:720px){.scatter-panel>.chart{height:319px}}.panel.wide{grid-column:span 12}.panel.third{grid-column:span 4}.panel-head{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:12px 15px 5px}.chart{height:300px;width:100%}.chart.tall{height:370px}.panel-foot{padding:9px 15px;border-top:1px solid var(--foot-border);font-size:11px;color:var(--muted)}.panel-controls{display:flex;flex-wrap:wrap;gap:10px;padding:8px 15px}.empty{min-height:250px;display:flex;align-items:center;justify-content:center;padding:35px;color:var(--muted);text-align:center;flex-direction:column;gap:10px}.empty strong{font-weight:450;color:var(--soft-text)}.empty code{font-size:11px;overflow-wrap:anywhere}.table-wrap{overflow:auto;max-height:360px}table{width:100%;border-collapse:collapse;font-size:11px;text-align:left}th,td{padding:9px 12px;border-bottom:1px solid var(--row-border);vertical-align:top;overflow-wrap:anywhere}th{position:sticky;top:0;background:var(--th-bg);color:var(--th-text);font-weight:500}td.num{font-variant-numeric:tabular-nums;text-align:right}.table-tools{padding:10px 15px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.table-tools span{font-size:11px;color:var(--muted)}.notes{font-size:12px;color:var(--muted);padding:14px 16px}.notes ul{margin:0;padding-left:18px}.notes li+li{margin-top:7px}.source-ok{color:var(--green)}.source-missing{color:var(--orange)}.details{padding:14px 16px;color:var(--muted);font-size:12px}.details summary{cursor:pointer;color:var(--text)}.settings{white-space:pre-wrap;font:11px/1.7 ui-monospace,monospace;max-height:260px;overflow:auto;margin-top:12px}.footer{border-top:1px solid var(--border);padding:20px 25px;color:var(--muted);font-size:11px;display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap}.trace-status{color:var(--orange);font-size:12px;padding:0 15px 10px}.notice{border-left:3px solid var(--orange);background:var(--notice-bg);padding:11px 14px;color:var(--notice-text);font-size:12px;margin-bottom:18px;overflow-wrap:anywhere}#bootError{display:none}.screen-reader{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)}@media(min-width:1700px){.chart{height:330px}}@media(max-width:1100px){.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}.panel.third{grid-column:span 6}.toolbar{position:relative}html{scroll-padding-top:20px}}@media(max-width:720px){.rail{width:44px;padding-inline:2px}.rail a{width:36px}.shell{margin-left:44px}.topbar,.page-head,.toolbar,main,.footer{padding-inline:12px}.page-head{align-items:start;flex-direction:column}.kpis{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.panel,.panel.third{grid-column:span 12}.section-head{align-items:start}.section-hint{max-width:45%;text-align:right}.toolbar{gap:10px}.chart{height:295px}.kpi .value{font-size:23px}}@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
.series-legend{padding:8px 18px 0;display:flex;flex-direction:column;gap:7px}.legend-tools{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:11px}.legend-tools button{padding:3px 8px;font-size:11px}.legend-items{display:flex;flex-wrap:wrap;gap:4px 10px}.legend-items button{display:inline-flex;align-items:center;gap:6px;max-width:100%;font-size:11px;line-height:1.5;padding:2px 6px;border-color:transparent;background:transparent;text-align:left;white-space:normal;overflow-wrap:anywhere}.legend-items button[aria-pressed="false"]{opacity:.4}.legend-swatch{display:inline-block;width:15px;height:4px;flex-shrink:0;border-radius:2px}.legend-groups{display:flex;flex-direction:column;gap:6px;max-height:220px;overflow:auto;padding-right:2px}.legend-group{border:1px solid var(--foot-border);border-radius:4px;padding:5px 8px;background:var(--raised)}.legend-group-head{display:flex;align-items:center;gap:8px;margin-bottom:4px;font-size:11px;font-weight:600;color:var(--soft-text)}.legend-group-head button{padding:1px 6px;font-size:10px;font-weight:400}.series-legend+.chart{margin-top:3px}
.topo-title-group{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.topo-stats{font-size:11px;color:var(--muted)}.topo-tools{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.topo-legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:2px 15px 6px;font-size:11px;color:var(--muted)}.topo-legend-item{display:inline-flex;align-items:center;gap:5px}.topo-swatch{display:inline-block;width:12px;height:3px;border-radius:2px}.topo-btn{padding:2px 8px;font-size:11px;line-height:1.5;border-radius:4px}.topology-stage{position:relative;padding:4px 15px 10px}.topology-canvas{overflow:auto;border:1px solid var(--foot-border);border-radius:6px;background:var(--raised);text-align:center}.topology-canvas svg{display:block;margin:0 auto;height:auto;max-width:none}.topo-edge-group{cursor:pointer}.topo-edge-hit{stroke:transparent;stroke-width:14px;fill:none}.topo-edge-vis{transition:stroke-width .12s ease,opacity .12s ease;pointer-events:none}.topo-edge-group:hover .topo-edge-vis{stroke-width:3.6px!important;opacity:1!important}.topo-node-group{cursor:pointer}.topo-hover-bar{margin-top:8px;min-height:18px;font-size:11px;color:var(--muted);line-height:1.45;overflow-wrap:anywhere}.topo-tooltip{position:absolute;z-index:12;pointer-events:none;max-width:340px;padding:8px 10px;border-radius:6px;background:var(--c-tip-bg);border:1px solid var(--c-tip-border);color:var(--c-tip-text);font-size:11px;line-height:1.55;box-shadow:0 6px 20px rgba(0,0,0,.22);white-space:pre-line}
.flow-filters{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px 16px;padding:12px 15px}.flow-filter{display:flex;flex-direction:column;align-items:stretch;gap:6px;min-width:0;color:var(--muted);font-size:12px}.flow-filter input,.flow-filter select{width:100%;min-width:0}.flow-range{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:8px;align-items:center}.flow-filter-actions{grid-column:1/-1;display:flex;justify-content:flex-end}@media(max-width:1100px){.flow-filters{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:720px){.flow-filters{grid-template-columns:minmax(0,1fr)}}
.section-tools{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:flex-end}th.sortable{cursor:pointer;user-select:none;white-space:nowrap}th.sortable:hover{color:var(--strong-text)}.req-filters{grid-template-columns:repeat(3,minmax(0,1fr))}@media(max-width:1100px){.req-filters{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:720px){.req-filters{grid-template-columns:minmax(0,1fr)}}
.row-picker{margin:0;padding:8px 15px;border-bottom:1px solid var(--foot-border)}.row-picker summary{cursor:pointer;color:var(--text);font-size:12px;user-select:none}.row-picker-body{margin-top:8px}.row-picker-actions{display:flex;gap:8px;margin-bottom:8px}.row-picker-actions button{padding:3px 10px;font-size:12px}.row-picker-list{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:4px 12px;max-height:170px;overflow:auto}.row-picker-groups{display:flex;flex-direction:column;gap:8px;max-height:240px;overflow:auto}.row-picker-group{border:1px solid var(--foot-border);border-radius:4px;padding:6px 8px;background:var(--raised)}.row-picker-group-head{display:flex;align-items:center;gap:8px;margin-bottom:5px;font-size:11px;font-weight:600;color:var(--soft-text)}.row-picker-group-head button{padding:1px 6px;font-size:10px;font-weight:400}.row-picker-group .row-picker-list{max-height:none;overflow:visible}.row-option{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--text);white-space:nowrap}.row-option input{padding:0}
</style></head><body>
<nav class="rail" aria-label="页面导航"><div class="brand" aria-label="Network Observatory"><svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="30" height="28" viewBox="0 0 30 28"> <image width="30" height="28" href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAB4AAAAcCAYAAAB2+A+pAAAF8UlEQVR42q2Xf4hcVxXHP+fc+9782E2zRretwRix+oc2JZSoYIutfyhUqW0qJJaCpai0VIWIUZG0NhON0qZiG/NXoVSDErSpIFEoFMGAhVQxrUl0wTY1bSW/mtb8mtmZ99699/jH7OzsZDebCB44vLnvvcvnfs+559w3wiJmoGytr4jBVkfs5XxZeSSdrm9XkXsAtcQ+bXVvtscmJvDZX/DuGnIn5A4yD5lj9rd3RuZeg3QLN/3tsL8otIVP5N/VKPc5lYYznqLGA5COYM6QCyaECGYgMPJMhir63r8xD2xP45hiCdBW9JhhE2JSB27jON9X4TCQADcysQqQ3ChoIbCPAOgI9FHG4lTjDqOxc5rmldDbI8JfEQSRK9HGdSQ9aVgYgZ4FythXXc3xMkIZhuMQoGAUbJ/E02l8TtWeFOGzTY3bgRSNXwIlZhnwcST2BJmel5uU5kDD6AIG4zIyIA8V30aGcIMgTQSH6a2k+v1V2fsDZi8AGcYNID2gCyAyG9B+GONF4OVgHKAoh2B7Gsc+Sqz7ICk9BtYGcjL9dj2r3wz2CGIlsAakh9irGP9KcGykBhZTXs5cZ0LtDST9vfZ1vVaWdsreE92lxdZ3FfVDwE8xG0PloZDCVz1+VzT2vtUujl81PvbFLsk3zvve/O07gC+wuQDizK6e3tS8uunsO8DEWK2xttFOT+H4fSTdrcg2EVmm6j/Cqd4G9wnCVetJQqezYNnPDf0APrseMwyQfiH5PI+rQZsINYzVmumjlvgKKW2u1O7MRW7Sc8XPZAcFOy5S9I0zkaLxMsb0iPSUIPSZgJE4QU0LALEf1D5IkLtN+LyIvB/BzUwuSOyB7pekRY9LmN1LxhoubfcSRDAxEFoIZ6lVS7PVTtwtKtxoJqtSsO851/u5tAj8n02sVf9Vwo6SOKwZr5bRTuRouwgmNV+cpEVHmJO7xVS3UDpXXIOmHSRtEh0EgeAgOCPoCVQ28uTRox6R21VEUBJGypUS6NRyeYU0fqfQbl+uit3/QNau0PEM+ShJriAJRO17cEYlr2PUh73aZlu7IHightHoZCb/S/jWAUjyRHVEdQSFyvU9qBFUKCwNwL/D0klEX4sxvmE+HUuVnsmb2hkrOucN5HJDzbUIZ+UdRM2IM8BKB2CofCKkTr9zbe5+AYoNWHe7a8hLilude91MyXNR6nfQuuAUWtSW5ylk1xG1NoTNwMssUbgO51a+LWCerfX3ptJuFZV1lLJGhRxBAXHIA93p+p+g98ZlbaxT5XsUuYtKdRTqoXLTVLpP9u4NfcVBr1enW0XkRoEmhhoU/bzb+2pN+eaJbzF2iS8V4e2r30nSB6ncKsIAOIB6o3Rn6OnuwRyPSwdIEoBg2L8FdkqSV1DbCVJX5J7J8YZYSx7hw9MnWU8a5NxAWEfGssmVVGkjSdYSNKNyQ2jfA0GP0G0cHNaxIWlLfYsiy8B+DL3/xFS/3Xl5AqhjAonCjH8mS9tiyF7MNXQ4XxecLKHiY5jbQOU+tDDUGaU7TdDtLD/wI9lNnD07rEXOMYzlNJLUNyncDzKOSeq/I0oEkgRLckainieIEHUJUSeonBvm0w2hhYPKlVT+edrxLjl48M15Z5n9hAbnGttQ7sPwGB1MHsf4DMj1RBHioCHMXIP2u9LcsilmlULhzUp/PJbxy/7FA8/NLcvhF8geKrCXMCuAkMx2UZt+nMhvidh8qBs2hwG0nAt1RunflEIf8r3qjxf2giF4L5FGb3eEb6TEb7TMNtFu5iDrSSok7aQkPyTqCwQNQ7ULQEsfqbKTMbCZpeO7mJqq5h0S88qihaPLGA26lGMtzG2wQEaS/W91z3560ia/RnJbqDQfgRYOSm+UvkvhDsVgD7vp8lmmpqqFOp+/YBVG/wg8ay3yZNqWIKfFJE9Rfz3pPlClbnulJpVhiL1R+EjlKyo9TSm/oNKH3f795xZrtXKpvzC9jRMrslJWlQWHGqfHTjFuzxD1U1TqrXCVhOwYPflzrORZV/nnefeh1wcls5j9F0ZwNBsBcL5vAAAAAElFTkSuQmCC"/> </svg></div><a href="#overview" title="网络概览">⌂</a><a href="#ports" title="端口与 QP">⇄</a><a href="#flows" title="通信流">▦</a><a href="#serving" title="Serving 请求">◷</a><a href="#packets" title="包事件">⌁</a><a href="#configuration" title="配置">⚙</a><a href="#sources" class="rail-bottom" title="数据来源">ⓘ</a></nav>
<div class="shell"><header class="topbar"><div class="breadcrumb">LLMServingSim / ns-3 / Network Observatory</div></header>
<div class="page-head"><div><h1 id="runName">__TITLE__</h1></div></div>
<div class="toolbar" aria-label="分析筛选"><label>时间范围（ms） <input id="timeLo" type="number" min="0" step="any" value="0" aria-label="起始时间（ms）">—<input id="timeHi" type="number" min="0" step="any" aria-label="结束时间（ms）"></label><label>每窗时长（ms） <input id="windowSize" type="number" min="0" step="any" list="windowSizeList" aria-label="每窗时长（ms）" title="可输入任意值，会取整为最细窗口的整数倍；点击应用后生效"><datalist id="windowSizeList"></datalist></label><label>链路类型 <select id="linkClassFilter"><option value="all">全部链路</option></select></label><label>物理端口 <select id="portFilter"><option value="all">全部端口</option></select></label><label>方向 <select id="direction"><option value="tx">TX</option><option value="rx">RX</option></select></label><button id="applyFilters" class="primary">应用</button><span id="applyStatus" class="muted" role="status" aria-live="polite"></span><button id="resetFilters">重置</button></div>
<main><div class="notice" id="bootError" role="alert"></div><div class="kpis" id="kpis"></div>
<section class="section" id="overview"><div class="section-head"><div class="section-title"><span class="section-num">01</span><h2>网络概览</h2></div></div><div class="grid">
<article class="panel wide"><div class="panel-head"><div class="topo-title-group"><h3>物理网络拓扑</h3><span class="topo-stats" id="topologyStats"></span></div><div class="topo-tools" id="topologyTools"></div></div><div class="topo-legend" id="topologyLegend"></div><div class="topology-stage" id="topologyStage"><div class="topology-canvas" id="topology"></div><div class="topo-hover-bar" id="topologyHover">悬停链路、GPU 或交换机查看端口与流量详情，点击链路可按端口筛选</div><div class="topo-tooltip" id="topologyTooltip" hidden></div></div></article>
<article class="panel wide"><div class="panel-head"><h3>按链路类型汇总</h3><span class="badge">NVLink / Supernode / RDMA</span></div><div class="table-wrap" id="linkClassSummary"></div><div class="panel-foot">端口流量按 GPU 侧端口去重汇总（不重复计入交换机转发侧）；流与 FCT 按 routes.txt 路由层级归类</div></article>
<article class="panel wide"><div class="panel-head"><h3>交换机类型与端口汇总</h3><span class="badge">Switch Roles</span></div><div class="table-wrap" id="switchSummary"></div></article>
<article class="panel"><div class="panel-head"><h3>按链路类型聚合吞吐</h3><span class="badge">Gbps</span></div><div class="chart" id="groupRate"></div></article>
<article class="panel"><div class="panel-head"><h3>按链路类型平均带宽利用率</h3><span class="badge">%</span></div><div class="chart" id="groupBwUtil"></div></article>
<article class="panel"><div class="panel-head"><h3>按链路类型活跃流占用</h3><span class="badge">%</span></div><div class="chart" id="groupUtil"></div></article>
<article class="panel"><div class="panel-head"><h3>按链路类型流量占比</h3><span class="badge">GB</span></div><div class="chart" id="trafficSplit"></div></article>
<article class="panel wide"><div class="panel-head"><h3>端口 × 时间利用率</h3><label>显示粒度 <select id="portHeatMode"><option value="port" selected>逐端口明细（按链路类型分组）</option><option value="type">按链路类型汇总</option></select></label></div><details class="row-picker" id="portRowsBox"><summary>显示的端口（<span id="portRowsCount">—</span>）</summary><div class="row-picker-body"><div class="row-picker-actions"><button type="button" id="portRowsAll">全选</button><button type="button" id="portRowsNone">清空</button></div><div class="row-picker-list" id="portRowsList"></div></div></details><div class="chart tall" id="portHeat"></div></article>
</div></section>
<section class="section" id="ports" hidden><div class="section-head"><div class="section-title"><span class="section-num">02</span><h2>端口与 QP</h2></div><div class="section-tools"><label>端口显示 <select id="portAggMode"><option value="port" selected>逐端口明细（按链路类型分组）</option><option value="type">按链路类型汇总</option></select></label><label id="portAggStatLabel" hidden>汇总口径 <select id="portAggStat"><option value="sum">类型合计</option><option value="avg">单口均值</option></select></label></div></div><div class="grid">
<article class="panel"><div class="panel-head"><h3>端口吞吐</h3><span class="badge" id="portRateBadge">Gbps · 逐端口</span></div><div class="chart" id="portRate"></div></article>
<article class="panel"><div class="panel-head"><h3>端口利用率</h3><span class="badge">%</span></div><div class="chart" id="portUtil"></div></article>
<article class="panel"><div class="panel-head"><h3>分组累计字节</h3><span class="badge">GB</span></div><div class="chart" id="groupCum"></div></article>
<article class="panel"><div class="panel-head"><h3>逐端口累计字节</h3><span class="badge" id="portCumBadge">GB · 逐端口</span></div><div class="chart" id="portCum"></div></article>
<article class="panel wide"><div class="panel-head"><h3>QP 配置发送速率</h3><span class="badge">Gbps</span></div><div class="panel-controls"><label>显示 <select id="qpAggMode"><option value="pair" selected>逐 GPU 对（按链路分组）</option><option value="type">按链路类型汇总</option></select></label><label>统计 <select id="qpStatistic"><option value="peak">分窗内峰值</option><option value="end">窗口末状态</option></select></label></div><div class="chart" id="qpRate"></div></article>
<article class="panel wide"><div class="panel-head"><h3>活动 QP 数量</h3></div><div class="chart" id="qpActive"></div></article>
</div></section>
<section class="section" id="flows" hidden><div class="section-head"><div class="section-title"><span class="section-num">03</span><h2>通信流与 FCT</h2></div><span class="muted" id="flowSampleNote"></span></div><div class="grid">
<article class="panel"><div class="panel-head"><h3>GPU 间通信矩阵</h3></div><div class="panel-controls"><label>指标 <select id="matrixMetric"><option value="bytes">消息数据量（GB）</option><option value="count">完成流数量</option></select></label></div><div class="chart" id="pairMatrix"></div></article>
<article class="panel"><div class="panel-head"><h3>GPU 间通信随时间演化</h3></div><div class="panel-controls"><button id="playFrames" aria-pressed="false">▶ 播放</button><label>帧宽（ms） <input id="frameMs" type="number" min="0.001" step="any" placeholder="自动"></label><input id="frameSlider" type="range" min="0" value="0" aria-label="通信矩阵时间帧"><span id="frameLabel" class="muted"></span></div><div class="chart" id="pairFrames"></div></article>
<article class="panel"><div class="panel-head"><h3>流完成时间（FCT）累积分布</h3></div><div class="chart" id="fctCdf"></div></article>
<article class="panel"><div class="panel-head"><h3>按链路类型 FCT 累积分布</h3><span class="badge">μs</span></div><div class="chart" id="fctByLinkClass"></div></article>
<article class="panel"><div class="panel-head"><h3>实际 FCT 与独立运行基准对比</h3></div><div class="chart" id="fctScatter"></div></article>
<article class="panel scatter-panel"><div class="panel-head"><h3>慢化比 × 消息大小</h3></div><div class="chart" id="slowSize"></div></article>
<article class="panel scatter-panel"><div class="panel-head"><h3>慢化比 × 开始时间</h3></div><div class="chart" id="slowTime"></div></article>
<article class="panel wide"><div class="panel-head"><h3>消息大小分布</h3></div><div class="panel-controls"><label>统计指标 <select id="sizeMetric" aria-label="消息大小分布的统计指标"><option value="count">流数量</option><option value="bytes">数据量</option></select></label></div><div class="chart" id="sizeDist"></div></article>
<article class="panel wide"><div class="panel-head"><h3>通信流明细</h3></div><div class="flow-filters"><label class="flow-filter">源节点<select id="flowSrcFilter" aria-label="源节点"><option value="all">全部节点</option></select></label><label class="flow-filter">目标节点<select id="flowDstFilter" aria-label="目标节点"><option value="all">全部节点</option></select></label><label class="flow-filter">源端口<input id="flowSport" type="number" min="0" step="1" placeholder="任意"></label><label class="flow-filter">目标端口<input id="flowDport" type="number" min="0" step="1" placeholder="任意"></label><div class="flow-filter"><span>消息大小（B）</span><div class="flow-range" role="group" aria-label="消息大小范围（字节）"><input id="flowSizeMin" type="number" min="0" step="1" placeholder="最小值" aria-label="消息大小最小值（字节）"><span>—</span><input id="flowSizeMax" type="number" min="0" step="1" placeholder="最大值" aria-label="消息大小最大值（字节）"></div></div><div class="flow-filter"><span>FCT（μs）</span><div class="flow-range" role="group" aria-label="FCT 范围（微秒）"><input id="flowFctMin" type="number" min="0" step="any" placeholder="最小值" aria-label="FCT 最小值（微秒）"><span>—</span><input id="flowFctMax" type="number" min="0" step="any" placeholder="最大值" aria-label="FCT 最大值（微秒）"></div></div><div class="flow-filter"><span>开始时间（ms）</span><div class="flow-range" role="group" aria-label="开始时间范围（毫秒）"><input id="flowStartMin" type="number" min="0" step="any" placeholder="最小值" aria-label="开始时间最小值（毫秒）"><span>—</span><input id="flowStartMax" type="number" min="0" step="any" placeholder="最大值" aria-label="开始时间最大值（毫秒）"></div></div><div class="flow-filter"><span>慢化比</span><div class="flow-range" role="group" aria-label="慢化比范围"><input id="flowSlowMin" type="number" min="0" step="any" placeholder="最小值" aria-label="慢化比最小值"><span>—</span><input id="flowSlowMax" type="number" min="0" step="any" placeholder="最大值" aria-label="慢化比最大值"></div></div><div class="flow-filter-actions"><button id="flowClearFilters">清除筛选</button></div></div><div class="table-tools"><span id="flowTableInfo"></span><div class="flow-pagination"><button id="flowPrev">上一页</button><span id="flowPageInfo"></span><button id="flowNext">下一页</button></div></div><div class="table-wrap" id="flowTable"></div></article>
</div></section>
<section class="section" id="serving" hidden><div class="section-head"><div class="section-title"><span class="section-num">04</span><h2>Serving 请求</h2></div><div class="section-tools"><label>实例 <select id="servInst" aria-label="Serving 实例筛选"><option value="all">全部实例</option></select></label></div></div><div class="grid">
<article class="panel wide"><div class="panel-head"><h3>延迟分位数</h3><span class="badge">ms</span></div><div class="table-wrap" id="servStats"></div><div class="panel-foot" id="servStatsNote"></div></article>
<article class="panel wide"><div class="panel-head"><h3>TTFT / TPOT 随到达时间变化</h3></div><div class="chart" id="requestTimeline"></div></article>
<article class="panel"><div class="panel-head"><h3>延迟 CDF</h3><span class="badge">ms</span></div><div class="chart" id="servCdf"></div></article>
<article class="panel"><div class="panel-head"><h3>在途请求数</h3><span class="badge">个</span></div><div class="chart" id="servConc"></div><div class="panel-foot">请求从到达到完成之间视为在途；按当前每窗时长统计，包含在所选范围之前到达、仍未完成的请求</div></article>
<article class="panel wide"><div class="panel-head"><h3>Prefill 速率 / 输出 token 速率</h3><span class="badge">token/s</span></div><div class="panel-controls"><label>统计窗口 <select id="servRateWindow" aria-label="速率统计窗口"><option value="100">100 ms</option><option value="500">500 ms</option><option value="1000" selected>1 s</option><option value="2000">2 s</option><option value="5000">5 s</option></select></label></div><div class="chart" id="servThru"></div></article>
<article class="panel wide"><div class="panel-head"><h3>请求明细</h3></div><div class="flow-filters req-filters"><label class="flow-filter">请求 ID<input id="reqId" type="text" placeholder="输入请求 ID 的一部分" aria-label="请求 ID 包含"></label><div class="flow-filter"><span>输入长度（tokens）</span><div class="flow-range" role="group" aria-label="输入长度（tokens）范围"><input id="reqInMin" type="number" min="0" step="any" placeholder="最小值" aria-label="输入长度（tokens）最小值"><span>—</span><input id="reqInMax" type="number" min="0" step="any" placeholder="最大值" aria-label="输入长度（tokens）最大值"></div></div><div class="flow-filter"><span>输出长度（tokens）</span><div class="flow-range" role="group" aria-label="输出长度（tokens）范围"><input id="reqOutMin" type="number" min="0" step="any" placeholder="最小值" aria-label="输出长度（tokens）最小值"><span>—</span><input id="reqOutMax" type="number" min="0" step="any" placeholder="最大值" aria-label="输出长度（tokens）最大值"></div></div><div class="flow-filter"><span>TTFT（ms）</span><div class="flow-range" role="group" aria-label="TTFT（ms）范围"><input id="reqTtftMin" type="number" min="0" step="any" placeholder="最小值" aria-label="TTFT（ms）最小值"><span>—</span><input id="reqTtftMax" type="number" min="0" step="any" placeholder="最大值" aria-label="TTFT（ms）最大值"></div></div><div class="flow-filter"><span>TPOT（ms / token）</span><div class="flow-range" role="group" aria-label="TPOT（ms / token）范围"><input id="reqTpotMin" type="number" min="0" step="any" placeholder="最小值" aria-label="TPOT（ms / token）最小值"><span>—</span><input id="reqTpotMax" type="number" min="0" step="any" placeholder="最大值" aria-label="TPOT（ms / token）最大值"></div></div><div class="flow-filter"><span>端到端延迟（ms）</span><div class="flow-range" role="group" aria-label="端到端延迟（ms）范围"><input id="reqLatMin" type="number" min="0" step="any" placeholder="最小值" aria-label="端到端延迟（ms）最小值"><span>—</span><input id="reqLatMax" type="number" min="0" step="any" placeholder="最大值" aria-label="端到端延迟（ms）最大值"></div></div><div class="flow-filter-actions"><button id="reqClear">清除筛选</button></div></div><div class="table-tools"><span id="reqInfo"></span><div class="flow-pagination"><button id="reqPrev">上一页</button><span id="reqPageInfo"></span><button id="reqNext">下一页</button></div></div><div class="table-wrap" id="reqTable"></div></article>
</div></section>
<section class="section" id="packets" hidden><div class="section-head"><div class="section-title"><span class="section-num">05</span><h2>包事件 · mix.tr</h2></div></div><div class="grid">
<article class="panel"><div class="panel-head"><h3>交换机队列 × 时间热力图</h3></div><div class="panel-foot" style="border-top:0;padding-top:0">颜色表示该队列在每个时间窗内观测到的最大排队数据量（KiB）；暖色表示积压更多</div><details class="row-picker" id="queueRowsBox"><summary>显示的队列（<span id="queueRowsCount">—</span>）</summary><div class="row-picker-body"><div class="row-picker-actions"><button type="button" id="queueRowsAll">全选</button><button type="button" id="queueRowsNone">清空</button></div><div class="row-picker-list" id="queueRowsList"></div></div></details><div class="chart" id="queueHeat"></div></article>
<article class="panel"><div class="panel-head"><h3>队列长度变化</h3><span class="badge">KiB</span></div><div class="chart" id="queueLines"></div></article>
<article class="panel"><div class="panel-head"><h3>拥塞信号时间线</h3></div><div class="chart" id="congestion"></div></article>
<article class="panel"><div class="panel-head"><h3>丢弃事件端口分布</h3></div><div class="chart" id="dropRank"></div></article>
<article class="panel wide"><div class="panel-head"><h3>协议事件分布</h3></div><div class="chart" id="protocols"></div></article>


</div></section>
<section class="section" id="configuration" hidden><div class="section-head"><div class="section-title"><span class="section-num">06</span><h2>配置与架构</h2></div></div><div class="grid">
<article class="panel wide"><div class="panel-head"><div class="topo-title-group"><h3>物理网络拓扑</h3><span class="topo-stats" id="topologyConfigStats"></span></div><div class="topo-tools" id="topologyConfigTools"></div></div><div class="topo-legend" id="topologyConfigLegend"></div><div class="topology-stage" id="topologyConfigStage"><div class="topology-canvas" id="topologyConfig"></div><div class="topo-hover-bar" id="topologyConfigHover">悬停链路、GPU 或交换机查看端口与流量详情，点击链路可按端口筛选</div><div class="topo-tooltip" id="topologyConfigTooltip" hidden></div></div></article>
<article class="panel"><div class="panel-head"><h3>物理链路带宽</h3><span class="badge">Gbit/s</span></div><div class="chart" id="linkCapacity"></div></article>
<article class="panel"><div class="panel-head"><h3>物理链路传播时延</h3><span class="badge">ns</span></div><div class="chart" id="linkLatency"></div></article>
<article class="panel"><div class="panel-head"><h3>GPU 间候选路径矩阵</h3></div><div class="panel-controls"><label>指标 <select id="pathMetric"><option value="hops">最少跳数</option><option value="latency">最少跳路径传播时延 ns</option><option value="bandwidth">该路径瓶颈 Gbit/s</option></select></label></div><div class="chart" id="pathMatrix"></div></article>

<article class="panel"><div class="panel-head"><h3>TP / PP / DP / EP 分组</h3></div><div class="chart" id="parallel"></div></article>

<article class="panel"><div class="panel-head"><h3>内存层级带宽与容量</h3></div><div class="chart" id="memory"></div></article>








</div></section>
<section class="section" id="sources" hidden><div class="section-head"><div class="section-title"><span class="section-num">07</span><h2>数据来源与统计口径</h2></div></div><div class="grid"><article class="panel"><div class="panel-head"><h3>输入文件</h3></div><div class="table-wrap" id="sourceTable"></div></article><article class="panel"><div class="panel-head"><h3>解析状态与口径</h3></div><div class="notes" id="notes"></div></article></div></section>
</main></div>
<script id="dashboardData" type="application/json">__DATA__</script>
<script id="flowDetailsData" type="application/json">__FLOW_DETAILS__</script>
<script id="servingData" type="application/json">__SERVING_DATA__</script>
<script id="portsData" type="application/json">__PORTS_DATA__</script>
<script id="packetsData" type="application/json">__PACKETS_DATA__</script>
<script>__ECHARTS__</script><script>__DAGRE__</script>
<script>
'use strict';
const SOURCE_JSON=document.getElementById('dashboardData').textContent, RAW=JSON.parse(SOURCE_JSON), D={...RAW,meta:{...RAW.meta}}, C=D.config, M=D.meta;
const $=id=>document.getElementById(id), PAL=['#73bf69','#5794f2','#ff9830','#b877d9','#56d0df','#f2495c','#f2cc0c'];
const T={};
const pageData=new Map();
function readPageData(id){
 if(!pageData.has(id)){
  const element=$(id);
  pageData.set(id,JSON.parse(element.textContent));
  element.remove();
 }
 return pageData.get(id);
}
function loadTheme(){
 const css=getComputedStyle(document.documentElement),v=name=>css.getPropertyValue('--'+name).trim();
 Object.assign(T,{bg:v('bg'),panel:v('panel'),raised:v('raised'),border:v('border'),muted:v('muted'),text:v('c-text'),tipBg:v('c-tip-bg'),tipBorder:v('c-tip-border'),tipText:v('c-tip-text'),legend:v('c-legend'),slider:v('c-slider'),axisText:v('c-axis-text'),axisLine:v('c-axis-line'),split:v('c-split'),catText:v('c-cat-text'),heat:v('c-heat').split(',').map(c=>c.trim()),emphasis:v('c-emphasis'),pieLabel:v('c-pie-label'),diag:v('c-diag'),labelBg:v('c-label-bg'),edge:v('c-edge'),nodeLabel:v('c-node-label'),topoNvlink:v('topo-nvlink'),topoSupernode:v('topo-supernode'),topoRdma:v('topo-rdma'),topoOther:v('topo-other'),topoSelect:v('topo-select'),topoNodeBg:v('topo-node-bg'),topoGpuBg:v('topo-gpu-bg'),topoSwBg:v('topo-sw-bg')});
}
loadTheme();
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const numberFormats=new Map();
function num(n,d=2){const value=Number(n);if(!Number.isFinite(value))return '—';const small=value!==0&&Math.abs(value)<.01&&d<=2,key=small?'small':String(d);if(!numberFormats.has(key))numberFormats.set(key,new Intl.NumberFormat('zh-CN',small?{maximumSignificantDigits:3}:{maximumFractionDigits:d}));return numberFormats.get(key).format(value);}
const maxOf=(arr,fn=x=>x,initial=0)=>arr.reduce((m,x)=>Math.max(m,fn(x)),initial);
const sum=(arr,fn=x=>x)=>arr.reduce((s,x)=>s+fn(x),0);
const configNs=M.duration_ns||1, sourceBinNs=M.bin_ns||Math.ceil(configNs/M.bins);
let binNs=sourceBinNs, binMs=binNs/1e6, activeWindowFactor=1;
let state={lo:0,hi:M.bins-1,linkClass:'all',port:'all',src:'all',dst:'all',direction:'tx',frame:0},frameTimer=null,flowPage=0,legendHidden=false;
// Rebuild only time-binned sections from the immutable finest-resolution report.
function coarsenReport(source, factor) {
  if (!Number.isFinite(factor) || !Number.isInteger(factor) || factor < 1) {
    throw new RangeError('The window factor must be a finite positive integer.');
  }
  if (factor === 1) {
    return {ports: source.ports, flows: source.flows, qps: source.qps, trace: source.trace};
  }
  const coarseBin = bin => Math.floor(bin / factor);
  const sortedPoints = bins => [...bins.values()].sort((a, b) => a[0] - b[0]);
  const ports = source.ports && {
    ...source.ports,
    ports: source.ports.ports.map(port => {
      const bins = new Map();
      for (const point of port.points) {
        const bin = coarseBin(point[0]);
        let merged = bins.get(bin);
        if (!merged) bins.set(bin, merged = [bin, 0, 0, 0, 0, 0, 0, 0, 0]);
        for (const index of [1, 2, 3, 8]) merged[index] += point[index] ?? 0;
        for (const index of [6, 7]) merged[index] = merged[index] === null || point[index] == null ? null : merged[index] + point[index];
        merged[4] = Math.max(merged[4], point[4] ?? 0);
        merged[5] = Math.max(merged[5], point[5] ?? 0);
      }
      return {...port, points: sortedPoints(bins)};
    }),
  };
  let flows = source.flows;
  if (flows) {
    const groups = new Map();
    for (const group of flows.groups) {
      const bin = coarseBin(group.bin);
      const key = JSON.stringify([group.src, group.dst, bin]);
      let entry = groups.get(key);
      if (!entry) {
        entry = {
          group: {...group, bin, count: 0, bytes: 0},
          histograms: Object.fromEntries(['fct', 'ideal', 'slow', 'size'].map(name => [name, new Map()])),
        };
        groups.set(key, entry);
      }
      entry.group.count += group.count;
      entry.group.bytes += group.bytes;
      for (const name of ['fct', 'ideal', 'slow', 'size']) {
        for (const row of group[name]) {
          let merged = entry.histograms[name].get(row[0]);
          if (!merged) {
            merged = name === 'size' ? [row[0], 0, 0] : [row[0], 0];
            entry.histograms[name].set(row[0], merged);
          }
          merged[1] += row[1];
          if (name === 'size') merged[2] += row[2];
        }
      }
    }
    flows = {
      ...flows,
      groups: [...groups.values()].map(entry => {
        for (const name of ['fct', 'ideal', 'slow', 'size']) {
          entry.group[name] = sortedPoints(entry.histograms[name]);
        }
        return entry.group;
      }),
    };
  }
  const qps = source.qps && {
    ...source.qps,
    pairs: source.qps.pairs.map(pair => {
      const bins = new Map();
      const lastBin = new Map();
      for (const point of pair.points) {
        const bin = coarseBin(point[0]);
        let merged = bins.get(bin);
        if (!merged) bins.set(bin, merged = [bin, 0, 0, 0, 0]);
        if (!lastBin.has(bin) || point[0] >= lastBin.get(bin)) {
          merged[1] = point[1];
          merged[2] = point[2];
          lastBin.set(bin, point[0]);
        }
        merged[3] = Math.max(merged[3], point[3]);
        merged[4] = Math.max(merged[4], point[4]);
      }
      return {...pair, points: sortedPoints(bins)};
    }),
  };
  let trace = source.trace;
  if (trace) {
    const events = new Map();
    for (const point of trace.events) {
      const bin = coarseBin(point[0]);
      let merged = events.get(bin);
      if (!merged) events.set(bin, merged = [bin, 0, 0, 0, 0, 0, 0, 0]);
      for (let index = 1; index <= 7; index++) merged[index] += point[index] ?? 0;
    }
    trace = {
      ...trace,
      bin_ns: source.meta.bin_ns * factor,
      queues: trace.queues.map(queue => {
        const bins = new Map();
        for (const point of queue.points) {
          const bin = coarseBin(point[0]);
          let merged = bins.get(bin);
          if (!merged) bins.set(bin, merged = [bin, 0, 0]);
          merged[1] = Math.max(merged[1], point[1]);
          merged[2] += point[2];
        }
        return {...queue, points: sortedPoints(bins)};
      }),
      events: sortedPoints(events),
    };
  }
  return {ports, flows, qps, trace};
}

const viewCache=new Map(), viewRequests=new Map();
let viewWorker=null, viewRequestId=0, applySequence=0;
function availableWindowFactors(){
 const factors=new Set([1]);
 for(let power=1;power<=RAW.meta.bins;power*=10){
  for(const multiple of [1,2,5]){
   const factor=power*multiple;
   if(factor<=RAW.meta.bins)factors.add(factor);
  }
 }
 return [...factors].sort((a,b)=>a-b);
}
function getViewWorker(){
 if(viewWorker)return viewWorker;
  const code=coarsenReport.toString()+`\nlet finest;self.onmessage=({data})=>{try{if(data.sourceJson){const report=JSON.parse(data.sourceJson);finest={meta:report.meta,ports:{ports:report.ports.ports},flows:{groups:report.flows.groups}};}self.postMessage({id:data.id,result:coarsenReport(finest,data.factor)});}catch(error){self.postMessage({id:data.id,error:error.message});}};`;
 const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
 const worker=new Worker(url);URL.revokeObjectURL(url);
 worker.initialized=false;
 worker.onmessage=({data})=>{
  const request=viewRequests.get(data.id);if(!request)return;
  viewRequests.delete(data.id);
  if(data.error)request.reject(new Error(data.error));else request.resolve(data.result);
 };
 worker.onerror=event=>{
  for(const request of viewRequests.values())request.reject(new Error(event.message||'后台聚合失败'));
  viewRequests.clear();worker.terminate();if(viewWorker===worker)viewWorker=null;
 };
 viewWorker=worker;return worker;
}
async function viewForFactor(factor){
 if(!Number.isSafeInteger(factor)||factor<1||factor>RAW.meta.bins)throw new Error('请输入有效的窗口时长');
  if(factor===1)return {ports:RAW.ports,flows:RAW.flows};
 if(viewCache.has(factor)){
  const cached=viewCache.get(factor);viewCache.delete(factor);viewCache.set(factor,cached);return cached;
 }
 const worker=getViewWorker(),id=++viewRequestId,message={id,factor};
 if(!worker.initialized){
  message.sourceJson=SOURCE_JSON;
 }
 const result=await new Promise((resolve,reject)=>{
  viewRequests.set(id,{resolve,reject});
  try{worker.postMessage(message);worker.initialized=true;}catch(error){viewRequests.delete(id);reject(error);}
 });
 viewCache.delete(factor);viewCache.set(factor,result);
 while(viewCache.size>3)viewCache.delete(viewCache.keys().next().value);
 return result;
}
function activateView(factor,view){
  for(const key of ['ports','flows'])D[key]={...RAW[key],...view[key]};
 activeWindowFactor=factor;binNs=sourceBinNs*factor;binMs=binNs/1e6;
 M.bin_ns=binNs;M.window_ms=binMs;M.bins=Math.max(1,Math.ceil(configNs/binNs));
 M.base_window_ms=sourceBinNs/1e6;
  $('frameMs').min=binMs;
}
const storedCharts=new Map();
let activeSection='overview';
let paintFrame=null;
function schedulePaint(){
 if(paintFrame!==null)return;
 paintFrame=requestAnimationFrame(()=>{
  paintFrame=null;
  for(const rec of storedCharts.values())if(rec.visible&&rec.dirty)paintChart(rec);
 });
}
function resizeChart(rec){
 if(rec.instance&&(rec.instance.getWidth()!==rec.el.clientWidth||rec.instance.getHeight()!==rec.el.clientHeight))rec.instance.resize();
}
function paintChart(rec){
 try{
  if(rec.optionFactory){rec.option=legendOption(rec.optionFactory(),rec);rec.optionFactory=null;}
  if(!rec.instance)rec.instance=echarts.init(rec.el,null,{renderer:'canvas'});
  else resizeChart(rec);
  rec.instance.off('click');rec.instance.off('datazoom');rec.instance.off('graphroam');rec.instance.setOption(rec.option,true);
  if(rec.click)rec.instance.on('click',rec.click);
  if(rec.onDataZoom)rec.instance.on('datazoom',rec.onDataZoom);
  if(rec.onGraphRoam)rec.instance.on('graphroam',rec.onGraphRoam);
  if(rec.afterPaint)rec.afterPaint();
  rec.dirty=false;rec.paintCount=(rec.paintCount||0)+1;
 }catch(error){empty(rec.el.id,'图表初始化失败',error.message);}
}
function legendOption(option,rec){
 if(!option.legend){rec.legendHost?.remove();rec.legendHost=null;return option;}
 const names=[],colors=[],groups=[];
 const cleanSeries=(option.series||[]).map(series=>{
  const entries=series.type==='pie'?series.data||[]:[series];
  for(const item of entries)if(item.name&&!names.includes(item.name)){
   names.push(item.name);
   colors.push(item.itemStyle?.color||series.lineStyle?.color||PAL[(names.length-1)%PAL.length]);
   groups.push(item.legendGroup||series.legendGroup||'');
  }
  if('legendGroup' in series){const{legendGroup,...rest}=series;return rest;}
  return series;
 });
 rec.legendSelection=rec.legendSelection||new Map();
 for(const name of names)if(!rec.legendSelection.has(name))rec.legendSelection.set(name,rec.legendDefault??!legendHidden);
 rec.legendNames=names;rec.legendColors=colors;rec.legendGroups=groups;
 option={...option,series:cleanSeries,legend:{...option.legend,type:'plain',show:false,data:names,selected:Object.fromEntries(names.map(name=>[name,rec.legendSelection.get(name)]))}};
 syncHtmlLegend(rec);return option;
}
function syncHtmlLegend(rec){
 const names=rec.legendNames||[],groups=rec.legendGroups||[];
 if(!names.length){rec.legendHost?.remove();rec.legendHost=null;return;}
 const key=JSON.stringify([names,rec.legendColors,groups]);
 if(!rec.legendHost||rec.legendKey!==key){
  rec.legendHost?.remove();const host=document.createElement('div');host.className='series-legend';host.dataset.legendFor=rec.el.id;
  const tools=document.createElement('div');tools.className='legend-tools';const label=document.createElement('span');label.textContent='图例';tools.append(label);
  if(rec.el.id!=='memory'&&rec.el.id!=='fctCdf'&&rec.el.id!=='fctScatter')for(const [label,selected]of [['全部显示',true],['全部隐藏',false]]){const button=document.createElement('button');button.type='button';button.textContent=label;button.onclick=()=>setLegendSelection(rec,selected);tools.append(button);}
  rec.legendButtons=new Map();
  const makeButton=(name,i)=>{const button=document.createElement('button');button.type='button';button.title=name;const swatch=document.createElement('span');swatch.className='legend-swatch';swatch.style.background=rec.legendColors[i];const text=document.createElement('span');text.textContent=name;button.append(swatch,text);button.onclick=()=>{rec.legendSelection.set(name,!rec.legendSelection.get(name));refreshLegendSelection(rec);};rec.legendButtons.set(name,button);return button;};
  if(groups.some(Boolean)){
   const container=document.createElement('div');container.className='legend-groups';
   const grouped=new Map();
   names.forEach((name,i)=>{const g=groups[i]||'其他';if(!grouped.has(g))grouped.set(g,[]);grouped.get(g).push([name,i]);});
   for(const [g,members]of grouped){
    const box=document.createElement('div');box.className='legend-group';
    const head=document.createElement('div');head.className='legend-group-head';
    const title=document.createElement('span');title.textContent=`${g} (${members.length})`;head.append(title);
    for(const [txt,fn]of [['仅看此组',()=>{for(const n of names)rec.legendSelection.set(n,false);for(const[n]of members)rec.legendSelection.set(n,true);refreshLegendSelection(rec);}],['显示',()=>{for(const[n]of members)rec.legendSelection.set(n,true);refreshLegendSelection(rec);}],['隐藏',()=>{for(const[n]of members)rec.legendSelection.set(n,false);refreshLegendSelection(rec);}]]){const btn=document.createElement('button');btn.type='button';btn.textContent=txt;btn.onclick=fn;head.append(btn);}
    const items=document.createElement('div');items.className='legend-items';
    for(const [name,i]of members)items.append(makeButton(name,i));
    box.append(head,items);container.append(box);
   }
   host.append(tools,container);
  }else{
   const items=document.createElement('div');items.className='legend-items';
   names.forEach((name,i)=>items.append(makeButton(name,i)));
   host.append(tools,items);
  }
  rec.el.before(host);rec.legendHost=host;rec.legendKey=key;
 }
 for(const name of names)rec.legendButtons.get(name).setAttribute('aria-pressed',String(rec.legendSelection.get(name)));
}
function refreshLegendSelection(rec){
 if(!rec.legendNames?.length)return;
 if(rec.option?.legend)rec.option={...rec.option,legend:{...rec.option.legend,selected:Object.fromEntries((rec.legendNames||[]).map(name=>[name,rec.legendSelection.get(name)]))}};
 syncHtmlLegend(rec);rec.dirty=true;if(rec.visible)schedulePaint();
}
function setLegendSelection(rec,selected){
 rec.legendDefault=selected;for(const name of rec.legendSelection?.keys()||[])rec.legendSelection.set(name,selected);
 refreshLegendSelection(rec);
}
function chart(id,option,click){
 const el=$(id);if(!el)return;el.classList.remove('empty');let rec=storedCharts.get(id);
 if(!rec){el.replaceChildren();rec={el,instance:null,option,click,visible:false,dirty:true};storedCharts.set(id,rec);observer.observe(el);}
 rec.optionFactory=typeof option==='function'?option:null;if(!rec.optionFactory)rec.option=legendOption(option,rec);rec.click=click;rec.dirty=true;
 if(rec.visible)schedulePaint();
}
function empty(id,msg,extra=''){const rec=storedCharts.get(id);if(rec?.instance)rec.instance.dispose();rec?.legendHost?.remove();storedCharts.delete(id);const el=$(id);observer.unobserve(el);el.classList.add('empty');el.innerHTML=`<strong>${esc(msg)}</strong>${extra?`<code>${esc(extra)}</code>`:''}`;}
const observer=new IntersectionObserver(entries=>{
 for(const {target,isIntersecting}of entries){const rec=storedCharts.get(target.id);if(!rec)continue;rec.visible=isIntersecting&&!target.closest('.section')?.hidden;if(rec.visible){resizeChart(rec);if(rec.dirty)schedulePaint();}}
},{rootMargin:'0px'});
let resizeTimer=null;
window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{storedCharts.forEach(rec=>{if(rec.visible)resizeChart(rec);});renderTopology();},100);});
const base=()=>({animation:!matchMedia('(prefers-reduced-motion: reduce)').matches,animationDuration:200,color:PAL,backgroundColor:'transparent',textStyle:{color:T.text,fontFamily:'Microsoft YaHei, Noto Sans CJK SC, system-ui, sans-serif'},tooltip:{trigger:'axis',confine:true,backgroundColor:T.tipBg,borderColor:T.tipBorder,textStyle:{color:T.tipText}},legend:{type:'plain',top:0,textStyle:{color:T.legend},pageTextStyle:{color:T.legend}},grid:{left:65,right:25,top:40,bottom:64,containLabel:false},toolbox:{right:9,feature:{saveAsImage:{title:'保存图片',backgroundColor:T.panel}}},dataZoom:[{type:'inside',filterMode:'none'},{type:'slider',height:16,bottom:10,borderColor:T.slider,textStyle:{color:T.muted}}]});
function axis(name,type='value'){return{type,name,nameTextStyle:{color:T.axisText},axisLabel:{color:T.axisText,hideOverlap:true},axisLine:{lineStyle:{color:T.axisLine}},splitLine:{show:type!=='category',lineStyle:{color:T.split}},nameGap:30};}
function unitOf(label){const parts=String(label||'').trim().split(/\s+/);return parts.length>1?parts[parts.length-1]:'';}
function withUnit(value,unit,d=4){return value==null||!Number.isFinite(Number(value))?'无观测':`${num(value,d)}${unit?' '+unit:''}`;}
function axisTooltip(xUnit,yUnit,countUnit=''){return params=>{const rows=Array.isArray(params)?params:[params];if(!rows.length)return '';return [`${num(rows[0].value[0],6)}${xUnit?' '+xUnit:''}`,...rows.map(p=>`${p.marker||''}${esc(p.seriesName)}：${withUnit(p.value[1],yUnit)}${countUnit&&p.value[2]!=null?`（${num(p.value[2],0)} / ${num(p.value[3],0)} ${countUnit}）`:''}`)].join('<br>');};}
function splitUnit(label){const m=/^(.*\S)\s+(μs|ms|B)$/.exec(String(label));return m?[m[1],m[2]]:[String(label),''];}
function line(id,series,ylabel,opts={}){if(!series.some(s=>s.data.length))return empty(id,'没有符合当前筛选的数据');const legend={...base().legend,type:'plain',top:0,itemWidth:16,itemHeight:9,iconSize:10,textStyle:{...base().legend.textStyle,fontSize:11}};chart(id,{...base(),legend,xAxis:axis(opts.xLabel||'模拟时间（ms）',opts.xLog?'log':'value'),yAxis:{...axis(ylabel,opts.yLog?'log':'value'),...(opts.yMax?{max:opts.yMax}:{} )},grid:{left:65,right:25,top:30,bottom:64,containLabel:false},series:series.map(s=>({type:'line',showSymbol:false,connectNulls:false,...s})),tooltip:{...base().tooltip,formatter:axisTooltip(opts.xUnit??(opts.xLabel?'':'ms'),opts.unit??unitOf(ylabel),opts.countUnit||'')},...opts.option});}
function bars(id,categories,series,xlabel='',horizontal=false,click,unit=xlabel){if(!categories.length||!series.some(s=>s.data.some(v=>v!==null&&Number.isFinite(typeof v==='object'?v.value:v))))return empty(id,'没有可用数据');const cat={...axis('', 'category'),data:categories,axisLabel:{color:T.catText,hideOverlap:true,overflow:'truncate',width:140}};chart(id,{...base(),grid:{left:horizontal?135:65,right:25,top:40,bottom:horizontal?80:65},xAxis:horizontal?{...axis(xlabel),nameLocation:'middle',nameGap:30}:cat,yAxis:horizontal?cat:{...axis(xlabel),nameGap:16},series:series.map(s=>({type:'bar',...s})),dataZoom:[{type:'inside',orient:horizontal?'vertical':'horizontal'},{type:'slider',height:16,bottom:10}],tooltip:{...base().tooltip,axisPointer:{type:'shadow'},formatter:params=>{const rows=Array.isArray(params)?params:[params];if(!rows.length)return '';return [esc(rows[0].name),...rows.map(p=>`${p.marker||''}${esc(p.seriesName)}：${withUnit(p.value!==null&&typeof p.value==='object'?p.value.value:p.value,unit)}`)].join('<br>');}}},click);}
function heat(id,xlabels,ylabels,data,unit,click,maximum,zoom=false,xUnit=''){if(!data.length)return empty(id,'没有可用矩阵数据');const host=$(id),needed=20+ylabels.length*20+(zoom?64:90)+10;if(host)host.style.height=needed>(host.classList.contains('tall')?370:300)?needed+'px':'';const dz=zoom?[{type:'inside',xAxisIndex:0,filterMode:'weakFilter',zoomOnMouseWheel:true,moveOnMouseWheel:false},{type:'slider',xAxisIndex:0,filterMode:'weakFilter',height:16,bottom:4,borderColor:T.slider,textStyle:{color:T.muted}}]:[];const maxYLen=ylabels.length?Math.max(...ylabels.map(s=>String(s).length)):0,leftPad=xUnit?Math.min(310,Math.max(115,Math.round(maxYLen*7.2)+18)):115;chart(id,{...base(),tooltip:{...base().tooltip,trigger:'item',formatter:p=>xUnit?`${esc(ylabels[p.value[1]])}<br>时间：${esc(xlabels[p.value[0]])} ${esc(xUnit)}<br>${num(p.value[2],4)} ${esc(unit)}`:`${esc(ylabels[p.value[1]])} → ${esc(xlabels[p.value[0]])}<br>${num(p.value[2],4)} ${esc(unit)}`},grid:{left:leftPad,right:30,top:20,bottom:zoom?64:90},xAxis:{...axis('', 'category'),data:xlabels,splitArea:{show:false}},yAxis:{...axis('', 'category'),data:ylabels,splitArea:{show:false},axisLabel:{...axis('', 'category').axisLabel,interval:0,hideOverlap:false}},visualMap:{min:0,max:maximum||maxOf(data,p=>p[2])||1,calculable:true,orient:'horizontal',left:'center',bottom:zoom?28:5,inRange:{color:T.heat},textStyle:{color:T.catText},itemWidth:12,itemHeight:120},dataZoom:dz,legend:undefined,series:[{type:'heatmap',data,emphasis:{itemStyle:{borderColor:T.emphasis,borderWidth:1}}}]},click);}
function pie(id,data,unit=''){if(!data.length||!data.some(p=>p.value>0))return empty(id,'没有非零观测');chart(id,{...base(),tooltip:{...base().tooltip,trigger:'item',formatter:p=>`${esc(p.name)}<br>${num(p.value,4)}${unit?' '+esc(unit):''} (${num(p.percent)}%)`},legend:{...base().legend,bottom:8,top:undefined},grid:undefined,dataZoom:[],series:[{type:'pie',radius:['43%','70%'],center:['50%','45%'],avoidLabelOverlap:true,label:{color:T.pieLabel,formatter:'{b}'},data}]});}
function table(id,headers,rows){$(id).innerHTML=rows.length?`<table><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v??'—')}</td>`).join('')}</tr>`).join('')}</tbody></table>`:'<div class="empty">没有可用明细</div>';}
function btime(b){return Math.min((b+1)*binNs,configNs)/1e6;}
function rangeEndNs(){return state.hi>=M.bins-1?configNs+1:(state.hi+1)*binNs;}
function inBin(b){return b>=state.lo&&b<=state.hi;}
const LINK_CLASS_ORDER=['nvlink','supernode','rdma','interconnect','direct','fabric','transit','unknown'];
function linkClassOrder(g){const i=LINK_CLASS_ORDER.indexOf(g);return i>=0?i:LINK_CLASS_ORDER.length;}
function linkClassShort(lc){return lc==='nvlink'?'NVLink':lc==='supernode'?'Supernode':lc==='rdma'?'RDMA':lc==='interconnect'?'Interconnect':lc==='direct'?'直连':lc==='fabric'?'交换网络':lc==='transit'?'交换机侧':lc?String(lc).toUpperCase():'未分类';}
function linkClassColor(lc){return lc==='nvlink'?PAL[0]:lc==='supernode'?PAL[1]:lc==='rdma'?PAL[2]:lc==='interconnect'?PAL[3]:lc==='direct'?PAL[0]:lc==='fabric'?PAL[1]:PAL[4];}
let directPairClass=null;
function pairLinkClass(src,dst){
 const key=`${src}:${dst}`;if(C.routes&&C.routes[key])return C.routes[key];
 if(!directPairClass){directPairClass=new Map();for(const e of C.manifest.links||[]){if(e.link_class){directPairClass.set(`${e.src}:${e.dst}`,e.link_class);directPairClass.set(`${e.dst}:${e.src}`,e.link_class);}}}
 return directPairClass.get(key)||'unknown';
}
function inFlow(g){const ms=mappedEndpointId(g.src),md=mappedEndpointId(g.dst);return inBin(g.bin)&&(state.src==='all'||ms===+state.src)&&(state.dst==='all'||md===+state.dst)&&(state.linkClass==='all'||pairLinkClass(g.src,g.dst)===state.linkClass);}
let flowSelectionCache=null;
function flowSelection(){
 const source=D.flows.sample,key=JSON.stringify([binNs,M.bins,state.lo,state.hi,state.src,state.dst,state.linkClass]);
 if(flowSelectionCache?.source===source&&flowSelectionCache.key===key)return flowSelectionCache;
 const rows=[],valid=[],sized=[];
 for(const row of source){
  const ms=mappedEndpointId(row[0]),md=mappedEndpointId(row[1]);
  if(!inBin(Math.min(M.bins-1,Math.floor(row[5]/binNs)))||(state.src!=='all'&&ms!==+state.src)||(state.dst!=='all'&&md!==+state.dst)||(state.linkClass!=='all'&&pairLinkClass(row[0],row[1])!==state.linkClass))continue;
  rows.push(row);
  if(row[6]>0&&row[7]>0){valid.push(row);if(row[4]>0)sized.push(row);}
 }
 flowSelectionCache={source,key,rows,valid:valid.length===rows.length?rows:valid,sized:sized.length===rows.length?rows:sized};
 return flowSelectionCache;
}
function flowSample(){return flowSelection().rows;}
function isShadowId(id){return getTopologyLayout().shadowRanks.has(Number(id));}
function isShadowPort(p){return isShadowId(p.node)||isShadowId(p.peer);}
function isShadowLink(e){return isShadowId(e.src)||isShadowId(e.dst);}
function visiblePortsAll(){return D.ports.ports.filter(p=>!isShadowPort(p));}
function mappedEndpointId(id){const n=Number(id),layout=getTopologyLayout();if(!layout.shadowRanks.has(n))return n;const pair=layout.shadowPeers.get(n);return pair?pair.dst:null;}
function displayEndpointShort(id){const n=Number(id),layout=getTopologyLayout();if(!layout.shadowRanks.has(n))return String(n);const pair=layout.shadowPeers.get(n);return pair?`${pair.dst} (KV)`:'虚拟接收端';}
function displayEndpointName(id){const n=Number(id),layout=getTopologyLayout();if(!layout.shadowRanks.has(n))return `GPU${n}`;const pair=layout.shadowPeers.get(n);return pair?`GPU${pair.dst} (KV)`:'虚拟接收端';}
function displayNodeLabel(id){const n=Number(id),layout=getTopologyLayout();if(!layout.shadowRanks.has(n))return `节点 ${n}`;const pair=layout.shadowPeers.get(n);return pair?`节点 ${pair.dst} (KV)`:'虚拟接收端';}
function selectedPorts(){return visiblePortsAll().filter(p=>(state.linkClass==='all'||(p.link_class||p.group)===state.linkClass)&&(state.port==='all'||`${p.node}:${p.port}`===state.port));}
function portValue(p){return sum(p.points.filter(r=>inBin(r[0])),r=>r[state.direction==='tx'?1:2]);}
let deviceSwitches=null,switchInfoCache=null;
function switchInfoMap(){
 if(switchInfoCache)return switchInfoCache;
 const layout=getTopologyLayout(),swSet=layout.switchSet,links=(C.manifest.links||[]).filter(e=>!isShadowLink(e));
 switchInfoCache=new Map();
 for(const id of layout.switches){
  const classes=new Set(),bws=new Set();let gpuPeers=0,swPeers=0;
  for(const e of links){
   if(e.src!==id&&e.dst!==id)continue;
   const peer=e.src===id?e.dst:e.src;
   if(swSet.has(peer))swPeers++;else gpuPeers++;
   if(e.link_class)classes.add(e.link_class);
   if(e.bandwidth_bps)bws.add(e.bandwidth_bps/1e9);
  }
  const classList=[...classes].sort((a,b)=>linkClassOrder(a)-linkClassOrder(b));
  const primary=classList.length===1?classList[0]:null;
  const clsPrefix=classList.length?classList.map(linkClassShort).join('/'):'';
  let role='',roleZh='',color=PAL[1];
  if(primary==='supernode'&&gpuPeers>0&&swPeers===0){role='Supernode';roleZh='Supernode 超节点交换机';color=PAL[1];}
  else if(primary==='nvlink'){role=swPeers>0?'NVLink Spine':'NVLink Switch';roleZh='NVLink 交换机';color=PAL[0];}
  else if(gpuPeers>0&&swPeers>0){role=(clsPrefix?clsPrefix+' ':'')+'Leaf';roleZh=`${clsPrefix?clsPrefix+' ':''}Leaf 接入/轨道交换机`;color=primary?linkClassColor(primary):PAL[2];}
  else if(gpuPeers===0&&swPeers>0){role=(clsPrefix?clsPrefix+' ':'')+'Spine';roleZh=`${clsPrefix?clsPrefix+' ':''}Spine 汇聚/核心交换机`;color=PAL[3];}
  else if(gpuPeers>0){role=(clsPrefix?clsPrefix+' ':'')+'Access';roleZh=`${clsPrefix?clsPrefix+' ':''}接入交换机`;color=primary?linkClassColor(primary):PAL[1];}
  else{role=clsPrefix||'Switch';roleZh='交换机';color=PAL[4];}
  switchInfoCache.set(id,{id,role,roleZh,classes:classList,primary,gpuPeers,swPeers,ports:gpuPeers+swPeers,bws:[...bws].sort((a,b)=>a-b),color});
 }
 return switchInfoCache;
}
function switchInfo(id){return switchInfoMap().get(id)||null;}
function isSwitchId(id){if(!deviceSwitches)deviceSwitches=new Set(C.manifest.switches||[]);return deviceSwitches.has(id);}
function deviceName(id){if(!isSwitchId(id))return displayEndpointName(id);const info=switchInfo(id);return info?.role?`SW${id}(${info.role})`:`SW${id}`;}
function portName(p){const tag=p.link_class?` [${linkClassShort(p.link_class)}]`:'';return`${deviceName(p.node)} 端口${p.port} → ${deviceName(p.peer)}${tag}`;}
function portBucketColor(lc,srcSw,dstSw,dstRole){
 if(lc==='nvlink')return PAL[0];
 if(lc==='supernode')return srcSw?PAL[4]:PAL[1];
 if(lc==='rdma'){
  if(!srcSw&&dstSw)return PAL[2];
  if(srcSw&&!dstSw)return PAL[5];
  if(srcSw&&dstSw&&/Spine/i.test(dstRole))return PAL[3];
  return PAL[6];
 }
 return srcSw?PAL[4]:linkClassColor(lc);
}
function portBucket(p){
 const lc=p.link_class||(p.group!=='transit'?p.group:'unknown');
 const lcOrd=linkClassOrder(lc);
 return{key:lc,label:groupName(lc),lc,lcOrd,dirOrd:0,color:linkClassColor(lc)};
}
function comparePorts(a,b){
 const ba=portBucket(a),bb=portBucket(b);
 return ba.lcOrd-bb.lcOrd||ba.dirOrd-bb.dirOrd||ba.label.localeCompare(bb.label)||a.node-b.node||a.port-b.port;
}
function aggregatePortBuckets(ports){
 const dirIdx=state.direction==='tx'?1:2,busyIdx=state.direction==='tx'?6:7,map=new Map();
 for(const p of ports){
  const b=portBucket(p);
  let rec=map.get(b.key);
  if(!rec){rec={...b,ports:[],bins:new Map()};map.set(b.key,rec);}
  rec.ports.push(p);
  for(const r of p.points){
   if(!inBin(r[0]))continue;
   const x=rec.bins.get(r[0])||[0,0,0,0,0,0];
   x[0]+=r[dirIdx];
   x[1]+=r[8]||0;
   const active=r[busyIdx];
   x[2]=x[2]===null||active==null?null:x[2]+active;
   if(r[3]>0){x[3]+=r[3];x[4]+=1;x[5]+=r[3]*p.capacity_bps;}
   rec.bins.set(r[0],x);
  }
 }
 return[...map.values()].sort((a,b)=>a.lcOrd-b.lcOrd||a.dirOrd-b.dirOrd||a.label.localeCompare(b.label));
}
function portRate(r){return r[3]>0?r[state.direction==='tx'?1:2]*8/r[3]:null;}
function cellBusy(r){const dir=state.direction==='tx'?6:7;return r&&r[8]>0&&r[dir]!==null&&r[dir]!==undefined?r[dir]/r[8]*100:null;}
function portBusy(p){const dir=state.direction==='tx'?6:7;let busy=0,total=0;for(const r of p.points){if(!inBin(r[0]))continue;if(r[dir]==null)return null;total+=r[8]||0;busy+=r[dir];}return total>0?busy/total*100:null;}
function groupName(g){return g==='nvlink'?'NVLink':g==='supernode'?'Supernode（超节点）':g==='rdma'?'RDMA':g==='interconnect'?'Interconnect':g==='direct'?'GPU 直连':g==='fabric'?'交换网络':g==='transit'?'交换网络':'未分类';}
function showKpis(groups,ports){const layout=getTopologyLayout(),fh=mergeHist(groups,'fct'),count=sum(groups,g=>g.count);const gpuCount=layout.gpus.length||C.manifest.npu_endpoints||'—',swCount=layout.switches.length;const items=[['GPU 端点 / 交换机',`${gpuCount} / ${swCount}`,''],['物理端口',ports.length,''],['完成流',num(count,0),''],['端口 '+state.direction.toUpperCase(),num(sum(ports,portValue)/1e9),'GB'],['FCT P95 ≈',num(quantileHist(fh,.95)/1e3),'μs'],['包事件',num(D.trace.processed||0,0),D.trace.status==='partial'?'仅已处理部分':'']];$('kpis').innerHTML=items.map(([l,v,u])=>`<div class="kpi"><div class="label">${esc(l)}</div><div class="value">${esc(v)}</div>${u?`<div class="unit">${esc(u)}</div>`:''}</div>`).join('');}
function renderLinkClassSummary(ports,flowGroups){
 const dirIdx=state.direction==='tx'?1:2;
 const byPort=new Map(),byFlow=new Map();
 for(const p of ports){
  if(p.group==='transit')continue;
  const g=p.group;
  let s=byPort.get(g);if(!s)byPort.set(g,s={ports:0,caps:new Set(),bytes:0,capBitNs:0,durNs:0});
  s.ports+=1;s.caps.add(p.capacity_bps/1e9);
  for(const r of p.points){if(!inBin(r[0]))continue;s.bytes+=r[dirIdx];if(r[3]>0){s.capBitNs+=r[3]*p.capacity_bps;s.durNs+=r[3];}}
 }
 for(const fg of flowGroups){
  const g=pairLinkClass(fg.src,fg.dst);
  if(!byFlow.has(g))byFlow.set(g,[]);
  byFlow.get(g).push(fg);
 }
 const keys=[...new Set([...byPort.keys(),...byFlow.keys()])].filter(k=>k!=='unknown'||byPort.has(k)||byFlow.size===1).sort((a,b)=>linkClassOrder(a)-linkClassOrder(b)||a.localeCompare(b));
 const rows=keys.map(g=>{
  const ps=byPort.get(g),fgs=byFlow.get(g)||[];
  const capText=ps?[...ps.caps].sort((a,b)=>a-b).map(v=>num(v,0)+'G').join('/'):'—';
  const avgGbps=ps&&ps.durNs>0?ps.bytes*8/(ps.durNs/ps.ports):null;
  const avgBwUtil=ps&&ps.capBitNs>0?ps.bytes*8e9/ps.capBitNs*100:null;
  const fCount=sum(fgs,x=>x.count),fBytes=sum(fgs,x=>x.bytes),fh=mergeHist(fgs,'fct');
  return[groupName(g),ps?num(ps.ports,0):'—',capText,ps?num(ps.bytes/1e9,3)+' GB':'—',avgGbps!==null?num(avgGbps,2)+' Gbps':'—',avgBwUtil!==null?num(avgBwUtil,2)+'%':'—',fCount?num(fCount,0):'—',fCount?num(fBytes/1e9,3)+' GB':'—',fCount?num(quantileHist(fh,.5)/1e3,2)+' μs':'—',fCount?num(quantileHist(fh,.95)/1e3,2)+' μs':'—',fCount?num(quantileHist(fh,.99)/1e3,2)+' μs':'—'];
 });
 table('linkClassSummary',['链路类型','GPU侧端口数','单口带宽',`端口 ${state.direction.toUpperCase()} 总量`,'平均聚合吞吐','平均带宽利用率','完成流数','流消息总量','FCT P50','FCT P95','FCT P99'],rows);
 const swIds=getTopologyLayout().switches.slice().sort((a,b)=>a-b);
 const swRows=swIds.map(id=>{
  const info=switchInfo(id),swPorts=visiblePortsAll().filter(p=>p.node===id&&(state.linkClass==='all'||(p.link_class||p.group)===state.linkClass));
  const tx=sum(swPorts,p=>sum(p.points.filter(r=>inBin(r[0])),r=>r[1])),rx=sum(swPorts,p=>sum(p.points.filter(r=>inBin(r[0])),r=>r[2]));
  const bwText=info?.bws?.length?info.bws.map(v=>num(v,0)+'G').join('/'):'—';
  const clsText=info?.classes?.length?info.classes.map(linkClassShort).join(' / '):'—';
  return[`SW${id}`,info?.roleZh||'交换机',clsText,info?`${info.ports}（${info.gpuPeers} GPU / ${info.swPeers} 交换机）`:'—',bwText,num(tx/1e9,3)+' GB',num(rx/1e9,3)+' GB'];
 });
 table('switchSummary',['交换机','交换机类型','链路类型','连接端口数','单口带宽','转发 TX 总量','接收 RX 总量'],swRows);
}
 function renderPorts(){
 const ports=selectedPorts().sort(comparePorts),shown=ports,activeBins=Array.from({length:state.hi-state.lo+1},(_,i)=>i+state.lo);
 const dirIdx=state.direction==='tx'?1:2,busyIdx=state.direction==='tx'?6:7;
 const groups=new Map();
 for(const p of ports){if(p.group==='transit')continue;if(!groups.has(p.group))groups.set(p.group,new Map());for(const r of p.points){if(!inBin(r[0]))continue;const agg=groups.get(p.group),x=agg.get(r[0])||[0,0,0,0,0,0];x[0]+=r[dirIdx];x[1]+=r[8]||0;const active=r[busyIdx];x[2]=x[2]===null||active==null?null:x[2]+active;if(r[3]>0){x[3]+=r[3];x[4]+=1;x[5]+=r[3]*p.capacity_bps;}agg.set(r[0],x);}}
 const orderedGroups=[...groups].sort((a,b)=>linkClassOrder(a[0])-linkClassOrder(b[0])||a[0].localeCompare(b[0]));
 const buckets=aggregatePortBuckets(ports);
 const heatAgg=state.port==='all'&&($('portHeatMode')?.value||'port')==='type';
  if(activeSection==='overview'&&heatAgg){
  drawPortHeat(buckets.map(bk=>{const values=new Map();for(const[b,v]of bk.bins)if(v[1]>0&&v[2]!==null)values.set(b,v[2]/v[1]*100);return{key:'bucket:'+bk.key,label:`${bk.label} (${bk.ports.length} 端口)`,group:'',values};}),activeBins);
  }else if(activeSection==='overview'){
  drawPortHeat(shown.map(p=>{const bk=portBucket(p),values=new Map();for(const r of p.points){const c=cellBusy(r);if(inBin(r[0])&&c!==null)values.set(r[0],c);}return{key:portKey(p),label:portName(p),group:bk.label,values};}),activeBins);
 }
  if(activeSection==='overview'){
   line('groupRate',orderedGroups.map(([g,values])=>({name:groupName(g),itemStyle:{color:linkClassColor(g)},lineStyle:{color:linkClassColor(g)},data:activeBins.map(b=>{const v=values.get(b);return[btime(b),v&&v[3]>0&&v[4]>0?v[0]*8/(v[3]/v[4]):null];})})),'聚合吞吐 Gbps',{unit:'Gbps'});
   line('groupBwUtil',orderedGroups.map(([g,values])=>({name:groupName(g),itemStyle:{color:linkClassColor(g)},lineStyle:{color:linkClassColor(g)},data:activeBins.map(b=>{const v=values.get(b);return[btime(b),v&&v[5]>0?v[0]*8e9/v[5]*100:null];})})),'平均带宽利用率 %',{unit:'%'});
   const groupedUtil=orderedGroups.map(([g,values])=>({name:groupName(g),itemStyle:{color:linkClassColor(g)},lineStyle:{color:linkClassColor(g)},data:activeBins.map(b=>{const v=values.get(b);return[btime(b),v&&v[1]>0&&v[2]!==null?v[2]/v[1]*100:null];})}));if(groupedUtil.some(s=>s.data.some(r=>r[1]!==null)))line('groupUtil',groupedUtil,'占用时间占比 %');else empty('groupUtil','活跃流占用暂不可用','需要完整且可匹配的 mix.tr 与 fct.txt');
   pie('trafficSplit',orderedGroups.map(([g,values])=>({name:groupName(g),itemStyle:{color:linkClassColor(g)},value:sum([...values.values()],v=>v[0])/1e9})),'GB');
   return ports;
  }
  const portAgg=state.port==='all'&&($('portAggMode')?.value||'port')==='type',aggStat=$('portAggStat')?.value||'sum';
 if($('portAggStatLabel'))$('portAggStatLabel').hidden=!portAgg;
 if($('portRateBadge'))$('portRateBadge').textContent=portAgg?(aggStat==='sum'?'Gbps · 类型合计':'Gbps · 单口均值'):'Gbps · 逐端口';
 if($('portCumBadge'))$('portCumBadge').textContent=portAgg?(aggStat==='sum'?'GB · 类型合计':'GB · 单口均值'):'GB · 逐端口';
 const rates=portAgg?buckets.map(bk=>{const div=aggStat==='avg'?bk.ports.length:1;return{name:`${bk.label} (${bk.ports.length} 端口)`,itemStyle:{color:bk.color},lineStyle:{color:bk.color},data:activeBins.map(b=>{const v=bk.bins.get(b);return[btime(b),v&&v[3]>0&&v[4]>0?(v[0]/div)*8/(v[3]/v[4]):null];})};}):shown.map(p=>{const bk=portBucket(p),points=new Map(p.points.map(r=>[r[0],r]));return{name:portName(p),legendGroup:bk.label,data:activeBins.map(b=>[btime(b),points.get(b)?.[3]>0?portRate(points.get(b)):null])};});
 line('portRate',rates,portAgg?(aggStat==='sum'?'类型合计 Gbps':'单口均值 Gbps'):'Gbps',{unit:'Gbps'});
 const utilSeries=portAgg?buckets.map(bk=>({name:`${bk.label} (${bk.ports.length} 端口)`,itemStyle:{color:bk.color},lineStyle:{color:bk.color},data:activeBins.map(b=>{const v=bk.bins.get(b);return[btime(b),v&&v[1]>0&&v[2]!==null?v[2]/v[1]*100:null];})})):shown.map(p=>{const bk=portBucket(p),points=new Map(p.points.map(r=>[r[0],r]));return{name:portName(p),legendGroup:bk.label,data:activeBins.map(b=>[btime(b),cellBusy(points.get(b))])};});
 if(utilSeries.some(s=>s.data.some(r=>r[1]!==null)))line('portUtil',utilSeries,'占用时间占比 %');else empty('portUtil','活跃流占用暂不可用','需要完整且可匹配的 mix.tr 与 fct.txt');
 line('groupCum',orderedGroups.map(([g,values])=>{let run=0;return{name:groupName(g),itemStyle:{color:linkClassColor(g)},lineStyle:{color:linkClassColor(g)},data:activeBins.map(b=>[btime(b),(run+=(values.get(b)?.[0]||0))/1e9])};}),'累计字节量 GB');
 const cumSeries=portAgg?buckets.map(bk=>{let run=0;const div=aggStat==='avg'?bk.ports.length:1;return{name:`${bk.label} (${bk.ports.length} 端口)`,itemStyle:{color:bk.color},lineStyle:{color:bk.color},data:activeBins.map(b=>[btime(b),(run+=(bk.bins.get(b)?.[0]||0))/div/1e9])};}):shown.map(p=>{let run=0;const bk=portBucket(p),map=new Map(p.points.map(r=>[r[0],r[dirIdx]]));return{name:portName(p),legendGroup:bk.label,data:activeBins.map(b=>[btime(b),(run+=map.get(b)||0)/1e9])};});
 line('portCum',cumSeries,portAgg?(aggStat==='sum'?'类型合计 GB':'单口均值 GB'):'累计字节量 GB',{unit:'GB'});
 const pairs=D.qps.pairs.filter(p=>{const ms=mappedEndpointId(p.src),md=mappedEndpointId(p.dst);return(state.src==='all'||ms===+state.src)&&(state.dst==='all'||md===+state.dst)&&(state.linkClass==='all'||pairLinkClass(p.src,p.dst)===state.linkClass);}).sort((a,b)=>linkClassOrder(pairLinkClass(a.src,a.dst))-linkClassOrder(pairLinkClass(b.src,b.dst))||(mappedEndpointId(a.src)??a.src)-(mappedEndpointId(b.src)??b.src)||(mappedEndpointId(a.dst)??a.dst)-(mappedEndpointId(b.dst)??b.dst)||a.src-b.src||a.dst-b.dst);
 const stat=$('qpStatistic').value,rIdx=stat==='peak'?3:1,aIdx=stat==='peak'?4:2,qpAgg=state.src==='all'&&state.dst==='all'&&($('qpAggMode')?.value||'pair')==='type';
 if(qpAgg){
  const qpByClass=new Map();
  for(const p of pairs){
   const lc=pairLinkClass(p.src,p.dst);
   let rec=qpByClass.get(lc);if(!rec)qpByClass.set(lc,rec={count:0,bins:new Map()});
   rec.count+=1;
   for(const r of p.points){if(!inBin(r[0]))continue;const x=rec.bins.get(r[0])||[0,0];x[0]+=r[rIdx];x[1]+=r[aIdx];rec.bins.set(r[0],x);}
  }
  const orderedQps=[...qpByClass].sort((a,b)=>linkClassOrder(a[0])-linkClassOrder(b[0])||a[0].localeCompare(b[0]));
  line('qpRate',orderedQps.map(([lc,rec])=>({name:`${groupName(lc)} (${rec.count} 对)`,itemStyle:{color:linkClassColor(lc)},lineStyle:{color:linkClassColor(lc)},step:'end',data:activeBins.filter(b=>rec.bins.has(b)).map(b=>[btime(b),rec.bins.get(b)[0]/1e9])})),(stat==='peak'?'分窗峰值合计':'窗口末合计')+' Gbps',{unit:'Gbps'});
  line('qpActive',orderedQps.map(([lc,rec])=>({name:`${groupName(lc)} (${rec.count} 对)`,itemStyle:{color:linkClassColor(lc)},lineStyle:{color:linkClassColor(lc)},step:'end',data:activeBins.filter(b=>rec.bins.has(b)).map(b=>[btime(b),rec.bins.get(b)[1]])})),(stat==='peak'?'分窗峰值合计':'窗口末合计')+' QP',{unit:'QP'});
 }else{
  line('qpRate',pairs.map(p=>{const lc=pairLinkClass(p.src,p.dst);return{name:`${displayEndpointName(p.src)} → ${displayEndpointName(p.dst)}${lc&&lc!=='unknown'?` [${linkClassShort(lc)}]`:''}`,legendGroup:lc&&lc!=='unknown'?groupName(lc):'',step:'end',data:p.points.filter(r=>inBin(r[0])).map(r=>[btime(r[0]),r[rIdx]/1e9])};}),(stat==='peak'?'分窗峰值':'窗口末状态')+' Gbps',{unit:'Gbps'});
  line('qpActive',pairs.map(p=>{const lc=pairLinkClass(p.src,p.dst);return{name:`${displayEndpointName(p.src)} → ${displayEndpointName(p.dst)}${lc&&lc!=='unknown'?` [${linkClassShort(lc)}]`:''}`,legendGroup:lc&&lc!=='unknown'?groupName(lc):'',step:'end',data:p.points.filter(r=>inBin(r[0])).map(r=>[btime(r[0]),r[aIdx]])};}),(stat==='peak'?'分窗峰值':'窗口末状态')+' QP',{unit:'QP'});
 }
 return ports;
}
function mergeHist(groups,key){const out=new Map();for(const g of groups)for(const r of g[key]||[]){const v=out.get(r[0])||[0,0];v[0]+=r[1];v[1]+=r[2]||0;out.set(r[0],v);}return[...out].sort((a,b)=>a[0]-b[0]);}
function cdfHist(hist,scale=1){let seen=0,total=sum(hist,h=>h[1][0]);return hist.map(([k,v])=>[Math.pow(D.flows.log_base,k+.5)/scale,(seen+=v[0])/total*100,seen,total]);}
function quantileHist(hist,q){const target=sum(hist,h=>h[1][0])*q;let seen=0;for(const[k,v]of hist){seen+=v[0];if(seen>=target)return Math.pow(D.flows.log_base,k+.5);}return NaN;}
function allEndpointIds(){const gpus=getTopologyLayout().gpus;if(gpus.length)return gpus.map(g=>g.id);const ids=new Set();for(const g of D.flows.groups){const s=mappedEndpointId(g.src),d=mappedEndpointId(g.dst);if(s!==null)ids.add(s);if(d!==null)ids.add(d);}for(const g of D.qps.pairs){const s=mappedEndpointId(g.src),d=mappedEndpointId(g.dst);if(s!==null)ids.add(s);if(d!==null)ids.add(d);}return [...ids].sort((a,b)=>a-b);}function endpointIds(){const selected=[state.src,state.dst].filter(x=>x!=='all').map(Number);return [...new Set([...selected,...allEndpointIds()])].sort((a,b)=>a-b);}
function drawPair(id,groups,maxColor){const ids=endpointIds(),matrix=new Map();for(const g of groups){const ms=mappedEndpointId(g.src),md=mappedEndpointId(g.dst);if(ms===null||md===null)continue;const k=`${ms}:${md}`;matrix.set(k,(matrix.get(k)||0)+($('matrixMetric').value==='bytes'?g.bytes/1e9:g.count));}const cells=[];ids.forEach((s,i)=>ids.forEach((d,j)=>cells.push([j,i,matrix.get(`${s}:${d}`)||0])));if(!D.flows.count)return empty(id,'未找到已完成流记录','fct.txt');heat(id,ids.map(String),ids.map(String),cells,$('matrixMetric').value==='bytes'?'GB':'流',undefined,maxColor);}
function renderFrame(){const total=state.hi-state.lo+1,auto=Math.max(1,Math.ceil(total/8)),raw=Number($('frameMs').value),width=Math.min(total,Math.max(1,raw>0?Math.round(raw*1e6/binNs):auto)),frames=Math.max(1,Math.ceil(total/width));state.frame=Math.min(state.frame,frames-1);$('frameSlider').max=frames-1;$('frameSlider').value=state.frame;$('frameMs').placeholder=String(+(auto*binNs/1e6).toPrecision(6));$('frameMs').min=String(binNs/1e6);const lo=state.lo+state.frame*width,hi=Math.min(state.hi,lo+width-1);$('frameLabel').textContent=`${num(lo*binMs)}–${num(btime(hi))} ms · 帧宽 ${num(width*binNs/1e6)} ms`;
 const full=D.flows.groups.filter(inFlow),maxima=new Map();for(const g of full){const ms=mappedEndpointId(g.src),md=mappedEndpointId(g.dst);if(ms===null||md===null)continue;const f=Math.floor((g.bin-state.lo)/width),k=`${f}:${ms}:${md}`;maxima.set(k,(maxima.get(k)||0)+($('matrixMetric').value==='bytes'?g.bytes/1e9:g.count));}drawPair('pairFrames',full.filter(g=>g.bin>=lo&&g.bin<=hi),maxOf([...maxima.values()]));}
function scatter(id,selection,kind,xlabel,ylabel,logX=false,logY=false,diagonal=false){
 const rows=kind==='size'?selection.sized:selection.valid;
 if(!rows.length)return empty(id,'没有有效的成对样本');
 const current=storedCharts.get(id);
 if(current?.flowSelection===selection&&current.flowKind===kind)return;
 const build=()=>{
  // Keep numeric coordinates packed; build the description only for a hovered point.
  const points=new Float64Array(rows.length*3);let minimum=Infinity,maximum=0;
  for(let i=0;i<rows.length;i++){
   const row=rows[i],x=kind==='fct'?row[7]/1e3:kind==='time'?row[5]/1e6:row[4],y=kind==='fct'?row[6]/1e3:row[6]/row[7];
   points[i*3]=x;points[i*3+1]=y;points[i*3+2]=i;
   if(diagonal){minimum=Math.min(minimum,x,y);maximum=Math.max(maximum,x,y);}
  }
  const series=[{type:'scatter',symbolSize:3,large:true,progressive:10000,progressiveThreshold:10000,emphasis:{disabled:true},itemStyle:{opacity:.5},dimensions:[{name:'x',type:'float'},{name:'y',type:'float'},{name:'flowIndex',type:'float'}],encode:{x:0,y:1},data:points}];
  if(diagonal)series.push({type:'line',name:'y = x',showSymbol:false,lineStyle:{type:'dashed',color:T.diag},data:[[minimum,minimum],[maximum,maximum]]});
  return {...base(),animation:false,grid:{...base().grid,top:48,bottom:80,right:45},tooltip:{...base().tooltip,trigger:'item',formatter:p=>{const row=p.seriesType==='scatter'?rows[p.value[2]]:null,head=row?`通信流：${displayNodeLabel(row[0])} → ${displayNodeLabel(row[1])}（源端口 ${row[2]}，目标端口 ${row[3]}）<br>消息大小：${num(row[4],0)} B`:esc(p.seriesName||'流样本');const[xn,xu]=splitUnit(xlabel),[yn,yu]=splitUnit(ylabel),yUnit=yu||(yn==='慢化比'?'倍':'');return`${head}<br>${esc(xn)}：${num(p.value[0],4)}${xu?' '+esc(xu):''}<br>${esc(yn)}：${num(p.value[1],4)}${yUnit?' '+esc(yUnit):''}`;}},xAxis:{...axis(xlabel,logX?'log':'value'),nameLocation:'middle',nameGap:34},yAxis:{...axis(ylabel,logY?'log':'value'),nameGap:16},dataZoom:base().dataZoom.map(zoom=>({...zoom,throttle:100,showDataShadow:false})),series};
 };
 chart(id,build);const rec=storedCharts.get(id);rec.flowSelection=selection;rec.flowKind=kind;
}
function messageSizeLabel(bytes){if(bytes>=2**40)return num(bytes/2**40,2)+' TiB';if(bytes>=2**30)return num(bytes/2**30,2)+' GiB';if(bytes>=2**20)return num(bytes/2**20,2)+' MiB';if(bytes>=1024)return num(bytes/1024,2)+' KiB';return num(bytes,0)+' B';}
function sizeCoordinate(bytes){return Math.log2(bytes+1);}
function sizeBoundary(coordinate){
 // Correct inverse-log rounding by comparing in the same coordinate system.
 let value=Math.min(Number.MAX_SAFE_INTEGER+1,Math.max(0,Math.ceil(2**coordinate-1)));
 while(value>0&&sizeCoordinate(value-1)>=coordinate)value--;
 while(value<=Number.MAX_SAFE_INTEGER&&sizeCoordinate(value)<coordinate)value++;
 return value;
}
function sizeHistogram(entries,low,high,target=24){
 const span=Math.max(high-low,Number.EPSILON),rawStep=span/target,power=10**Math.floor(Math.log10(rawStep)),fraction=rawStep/power,step=power*(fraction<=1?1:fraction<=2?2:fraction<=5?5:10);
 const first=sizeBoundary(low),last=Math.max(first+1,sizeBoundary(high)),edges=[first];
 for(let index=Math.floor(low/step)+1;index*step<high&&edges.length<128;index++){
  const edge=sizeBoundary(index*step);if(edge>edges[edges.length-1]&&edge<last)edges.push(edge);
 }
 edges.push(last);
 const bins=edges.slice(0,-1).map((lower,i)=>({lo:lower,hi:edges[i+1],count:0,bytes:0}));
 let bin=0;for(const[size,values]of entries){if(size<first)continue;if(size>=last)break;while(bin+1<bins.length&&size>=bins[bin].hi)bin++;bins[bin].count+=values[0];bins[bin].bytes+=values[1];}
 return bins;
}
function renderSizeBar(params,api){
 const lower=api.coord([api.value(0),0]),upper=api.coord([api.value(1),api.value(2)]),coord=params.coordSys;
 const shape=echarts.graphic.clipRectByRect({x:lower[0]+.5,y:upper[1],width:Math.max(0,upper[0]-lower[0]-1),height:Math.max(0,lower[1]-upper[1])},{x:coord.x,y:coord.y,width:coord.width,height:coord.height});
 return shape?{type:'rect',shape,style:api.style()}:null;
}
function sizeDistributionOption(rec,low,high){
 const range=rec.sizeDomain;
 if(2**high-2**low<1){const byte=Math.min(sizeBoundary(range[1])-1,Math.max(0,Math.floor(2**((low+high)/2)-1)));low=Math.max(range[0],sizeCoordinate(byte));high=Math.min(range[1],sizeCoordinate(byte+1));}
 const bins=sizeHistogram(rec.sizeEntries,low,high),isBytes=$('sizeMetric').value==='bytes',name=isBytes?'消息数据量':'完成流数量',span=range[1]-range[0];
 rec.sizeRange=[low,high];rec.sizeBins=bins;
 const zoom={xAxisIndex:0,filterMode:'none',start:(low-range[0])/span*100,end:(high-range[0])/span*100,throttle:50,minValueSpan:Math.max(Number.EPSILON*Math.max(1,Math.abs((low+high)/2)),Math.log2(2**((low+high)/2)+1)-(low+high)/2)};
 return{...base(),legend:undefined,animation:false,grid:{left:65,right:25,top:30,bottom:72},xAxis:{...axis('消息大小（对数刻度）'),min:range[0],max:range[1],splitNumber:5,axisLabel:{color:T.axisText,hideOverlap:true,formatter:v=>messageSizeLabel(Math.max(0,Math.round(2**v-1)))}},yAxis:{...axis(isBytes?'GB':'流数量'),min:0,minInterval:isBytes?0:1},tooltip:{...base().tooltip,trigger:'item',formatter:p=>`消息大小：${num(p.value[5],0)}–${num(p.value[6]-1,0)} B<br>完成流数量：${num(p.value[3],0)} 条<br>消息数据量：${messageSizeLabel(p.value[4])}`},dataZoom:[{...zoom,id:'size-inside',type:'inside',zoomOnMouseWheel:true,moveOnMouseWheel:false},{...zoom,id:'size-slider',type:'slider',height:16,bottom:10,showDataShadow:false,labelFormatter:v=>messageSizeLabel(Math.max(0,Math.round(2**v-1))),borderColor:T.slider,textStyle:{color:T.muted}}],series:[{id:'size-histogram',name,type:'custom',renderItem:renderSizeBar,encode:{x:[0,1],y:2,tooltip:[3,4,5,6]},dimensions:['lower','upper','value','count','bytes','lo','hi'],data:bins.map(b=>[sizeCoordinate(b.lo),sizeCoordinate(b.hi),isBytes?b.bytes/1e9:b.count,b.count,b.bytes,b.lo,b.hi])}]};
}
function renderSizeDistributions(groups){
 const entries=mergeHist(groups,'size'),id='sizeDist';
 $('sizeMetric').onchange=()=>{const rec=storedCharts.get(id);if(!rec||!rec.sizeRange)return;rec.option=legendOption(sizeDistributionOption(rec,...rec.sizeRange),rec);rec.dirty=true;if(rec.visible)schedulePaint();};
 if(!entries.length){empty(id,'当前筛选没有完成流');return;}
 const domain=[Math.floor(sizeCoordinate(entries[0][0])),Math.max(Math.floor(sizeCoordinate(entries[0][0]))+1,Math.ceil(sizeCoordinate(entries[entries.length-1][0]+1)))];
 chart(id,{...base(),legend:undefined,series:[]});const rec=storedCharts.get(id);rec.sizeEntries=entries;rec.sizeDomain=domain;
 rec.option=legendOption(sizeDistributionOption(rec,...domain),rec);
 rec.onDataZoom=event=>{
  const message=event.batch?.[0]||event,option=rec.instance.getOption().dataZoom[0],start=Number(message.start??option.start),end=Number(message.end??option.end),span=domain[1]-domain[0];
  if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start)return;
  const low=domain[0]+Math.max(0,start)/100*span,high=domain[0]+Math.min(100,end)/100*span;
  rec.option=legendOption(sizeDistributionOption(rec,low,high),rec);
  // Preserve the active drag/scroll component while replacing its histogram.
  const snapped=rec.sizeRange[0]!==low||rec.sizeRange[1]!==high;rec.instance.setOption({series:rec.option.series,dataZoom:rec.option.dataZoom.map(({id,minValueSpan,start,end})=>({id,minValueSpan,...(snapped?{start,end}:{})}))},{lazyUpdate:true,silent:true});
 };
}
function renderFlows(){const groups=D.flows.groups.filter(inFlow),selection=flowSelection();drawPair('pairMatrix',groups);renderFrame();line('fctCdf',[{name:'实际 FCT',data:cdfHist(mergeHist(groups,'fct'),1e3),z:2,lineStyle:{width:4.5,color:PAL[0]},itemStyle:{color:PAL[0]}},{name:'独立运行基准',data:cdfHist(mergeHist(groups,'ideal'),1e3),z:3,lineStyle:{width:2,type:[7,5],color:PAL[1]},itemStyle:{color:PAL[1]}}],'累计占比 %',{xLabel:'FCT（μs，对数）',xUnit:'μs',xLog:true,yMax:100,countUnit:'条流'});
 const byClass=new Map();for(const g of groups){const lc=pairLinkClass(g.src,g.dst);if(!byClass.has(lc))byClass.set(lc,[]);byClass.get(lc).push(g);}
 const classFctSeries=[...byClass].sort((a,b)=>linkClassOrder(a[0])-linkClassOrder(b[0])||a[0].localeCompare(b[0])).map(([lc,gs])=>({name:groupName(lc),data:cdfHist(mergeHist(gs,'fct'),1e3),lineStyle:{width:2.5,color:linkClassColor(lc)},itemStyle:{color:linkClassColor(lc)}}));
 if(classFctSeries.length)line('fctByLinkClass',classFctSeries,'累计占比 %',{xLabel:'FCT（μs，对数）',xUnit:'μs',xLog:true,yMax:100,countUnit:'条流'});else empty('fctByLinkClass','没有按链路类型可归类的流','需要 routes.txt 或显式 link_class');
 scatter('fctScatter',selection,'fct','独立运行基准 μs','实际 FCT μs',true,true,true);
 scatter('slowTime',selection,'time','开始时间 ms','慢化比',false,true);
 scatter('slowSize',selection,'size','消息大小 B','慢化比',true,true);
  renderSizeDistributions(groups);renderFlowTable();return groups;}
function bound(id){const raw=$(id).value.trim();if(raw==='')return null;const value=Number(raw);return Number.isFinite(value)?value:null;}
let flowRowsCache=null;
function flowRows(){const f={src:bound('flowSrcFilter'),dst:bound('flowDstFilter'),sport:bound('flowSport'),dport:bound('flowDport'),smin:bound('flowSizeMin'),smax:bound('flowSizeMax'),fmin:bound('flowFctMin'),fmax:bound('flowFctMax'),tmin:bound('flowStartMin'),tmax:bound('flowStartMax'),slowmin:bound('flowSlowMin'),slowmax:bound('flowSlowMax')};const source=flowSample(),key=JSON.stringify(f);if(flowRowsCache?.source===source&&flowRowsCache.key===key)return flowRowsCache.rows;const rows=Object.values(f).every(value=>value===null)?source:source.filter(r=>{const ms=mappedEndpointId(r[0]),md=mappedEndpointId(r[1]),slowActive=f.slowmin!==null||f.slowmax!==null,ratio=r[7]>0?r[6]/r[7]:null;return(f.src===null||ms===f.src)&&(f.dst===null||md===f.dst)&&(f.sport===null||r[2]===f.sport)&&(f.dport===null||r[3]===f.dport)&&(f.smin===null||r[4]>=f.smin)&&(f.smax===null||r[4]<=f.smax)&&(f.fmin===null||r[6]/1e3>=f.fmin)&&(f.fmax===null||r[6]/1e3<=f.fmax)&&(f.tmin===null||r[5]/1e6>=f.tmin)&&(f.tmax===null||r[5]/1e6<=f.tmax)&&(!slowActive||(ratio!==null&&(f.slowmin===null||ratio>=f.slowmin)&&(f.slowmax===null||ratio<=f.slowmax)));});flowRowsCache={source,key,rows};return rows;}
function renderFlowTable(){const rows=flowRows(),size=25,total=Math.max(1,Math.ceil(rows.length/size));flowPage=Math.max(0,Math.min(flowPage,total-1));$('flowTableInfo').textContent=`筛选后 ${num(rows.length,0)} 条记录 / 原始 ${num(D.flows.count,0)} 条完成流`;$('flowPageInfo').textContent=`第 ${flowPage+1}/${total} 页`;$('flowPrev').disabled=flowPage===0;$('flowNext').disabled=flowPage>=total-1;table('flowTable',['源节点 → 目标节点','链路类型','源端口 / 目标端口','消息大小（B）','开始时间（ms）','实际 FCT（μs）','独立运行基准（μs）','慢化比'],rows.slice(flowPage*size,(flowPage+1)*size).map(r=>[`${displayEndpointShort(r[0])} → ${displayEndpointShort(r[1])}`,linkClassShort(pairLinkClass(r[0],r[1])),`${r[2]} / ${r[3]}`,num(r[4],0),num(r[5]/1e6,4),num(r[6]/1e3,4),num(r[7]/1e3,4),r[7]>0?num(r[6]/r[7],3):'无正基准']));}
function requestRows(s){return(s?.rows||[]).filter(r=>r[2]>=state.lo*binNs&&r[2]<rangeEndNs());}
let servReady=false,servPage=0,servSort={key:2,dir:1};
const REQ_FILTERS=['reqId','reqInMin','reqInMax','reqOutMin','reqOutMax','reqTtftMin','reqTtftMax','reqTpotMin','reqTpotMax','reqLatMin','reqLatMax'];
const REQ_COLS=[[0,'请求 ID'],[1,'实例'],[2,'到达（ms）'],[4,'TTFT（ms）'],[5,'TPOT（ms / token）'],[3,'端到端延迟（ms）'],[6,'输入（tokens）'],[7,'输出（tokens）']];
function initServing(){
 if(servReady)return;servReady=true;
 const ids=[...new Set((D.serving.rows||[]).map(r=>String(r[1])))].sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
 $('servInst').innerHTML='<option value="all">全部实例</option>'+ids.map(i=>`<option value="${esc(i)}">实例 ${esc(i)}</option>`).join('');
 $('servInst').onchange=()=>{servPage=0;renderServing();};
 $('servRateWindow').onchange=()=>renderServingRates();
 for(const id of REQ_FILTERS)$(id).oninput=()=>{servPage=0;renderRequestTable();};
 $('reqClear').onclick=()=>{for(const id of REQ_FILTERS)$(id).value='';servPage=0;renderRequestTable();};
 $('reqPrev').onclick=()=>{servPage--;renderRequestTable();};$('reqNext').onclick=()=>{servPage++;renderRequestTable();};
}
function servInstRows(){const rows=D.serving?.rows||[],inst=$('servInst').value;return inst==='all'?rows:rows.filter(r=>String(r[1])===inst);}
function servWindowRows(){const lo=state.lo*binNs,hi=rangeEndNs();return servInstRows().filter(r=>r[2]>=lo&&r[2]<hi);}
function percentile(sorted,q){if(!sorted.length)return NaN;const pos=(sorted.length-1)*q,i=Math.floor(pos),f=pos-i;return i+1<sorted.length?sorted[i]*(1-f)+sorted[i+1]*f:sorted[i];}
function servMetrics(rows){return[['TTFT','TTFT（ms）',rows.map(r=>r[4]/1e6)],['TPOT','TPOT（ms / token）',rows.filter(r=>r[7]==null||r[7]>1).map(r=>r[5]/1e6)],['端到端延迟','端到端延迟（ms）',rows.map(r=>r[3]/1e6)]];}
function renderServing(){
 const s=D.serving,ids=['servCdf','servConc','servThru'];
 if(!s?.count){empty('requestTimeline','缺少 Serving 请求结果','--serving-csv /path/to/serving.csv');for(const id of ids)empty(id,'缺少 Serving 请求结果');for(const id of ['servStats','reqTable'])$(id).innerHTML='<div class="empty">缺少 Serving 请求结果</div>';$('servStatsNote').textContent='';return;}
 initServing();const rows=servWindowRows();
 scatterRequests(rows);renderServingStats(rows);renderServingCdf(rows);renderServingRates();renderRequestTable();
}
function renderServingStats(rows){
 const metrics=servMetrics(rows),sorted=metrics.map(([,,v])=>Float64Array.from(v).sort());
 table('servStats',['指标','请求数','均值','P50','P90','P95','P99','最大值'],metrics.map(([,label],i)=>{const a=sorted[i],n=a.length;return n?[label,num(n,0),num(sum(a)/n,4),num(percentile(a,.5),4),num(percentile(a,.9),4),num(percentile(a,.95),4),num(percentile(a,.99),4),num(a[n-1],4)]:[label,'0','—','—','—','—','—','—'];}));
 $('servStatsNote').textContent=`统计范围：到达时间在所选范围内的 ${num(rows.length,0)} 个请求${$('servInst').value==='all'?'':`（实例 ${$('servInst').value}）`}；分位数按线性插值；TPOT 不含输出长度 ≤ 1 的请求${D.serving.sampled?'；请求记录为抽样，统计仅供参考':''}`;
}
function cdfPoints(values){const a=Float64Array.from(values.filter(v=>v>0)).sort(),n=a.length;if(!n)return[];const step=Math.max(1,Math.floor(n/400)),pts=[];for(let i=0;i<n;i+=step)pts.push([a[i],(i+1)/n*100,i+1,n]);if((n-1)%step)pts.push([a[n-1],100,n,n]);return pts;}
function renderServingCdf(rows){line('servCdf',servMetrics(rows).map(([name,,v])=>({name,data:cdfPoints(v)})),'累计占比 %',{xLabel:'延迟（ms，对数）',xUnit:'ms',xLog:true,yMax:100,countUnit:'个请求'});}
function cumulativeAt(events,queries){
 // events are [time, slope change, jump]; queries ascend. The total is piecewise linear plus jumps.
 events.sort((a,b)=>a[0]-b[0]);
 const out=new Float64Array(queries.length);let p=0,time=0,value=0,slope=0;
 for(let i=0;i<queries.length;i++){const q=queries[i];while(p<events.length&&events[p][0]<=q){const e=events[p++];value+=slope*(e[0]-time);time=e[0];slope+=e[1];value+=e[2];}out[i]=value+slope*(q-time);}
 return out;
}
function renderServingRates(){
 const rows=servInstRows(),lo=state.lo*binNs,hi=rangeEndNs(),nb=state.hi-state.lo+1,ev=[];
 for(const r of rows){ev.push([r[2],1]);ev.push([r[2]+r[3],-1]);}
 ev.sort((a,b)=>a[0]-b[0]||b[1]-a[1]);
 let p=0,cur=0;const peak=[],last=[];
 for(let b=state.lo;b<=state.hi;b++){const s0=b*binNs,s1=(b+1)*binNs;while(p<ev.length&&ev[p][0]<s0)cur+=ev[p++][1];let pk=cur;while(p<ev.length&&ev[p][0]<s1){cur+=ev[p++][1];if(cur>pk)pk=cur;}peak.push([btime(b),pk]);last.push([btime(b),cur]);}
 line('servConc',[{name:'窗口内峰值',step:'end',data:peak},{name:'窗口末在途',step:'end',data:last}],'在途请求数',{unit:'个'});
 const win=Math.max(binNs,Number($('servRateWindow').value)*1e6),times=[],starts=[];
 for(let i=0;i<nb;i++){const t=Math.min((state.lo+i+1)*binNs,configNs);times.push(t);starts.push(Math.max(0,t-win));}
 // Rates are trailing averages over the chosen window. Each request's tokens are spread evenly over the
 // interval in which they are produced, so one request finishing does not appear as an instantaneous burst.
 // Prefill: a request's input tokens are credited when its first token is produced.
 // Output: tokens are spread from the first token to completion.
 const prefillEvents=[],tokenEvents=[];
 const spread=(events,tokens,from,to)=>{if(!(tokens>0))return;if(tokens>1&&to>from){const slope=tokens/(to-from);events.push([from,slope,0],[to,-slope,0]);}else events.push([to,0,tokens]);};
 for(const r of rows){const first=r[2]+r[4];if(r[6]>0)prefillEvents.push([first,0,r[6]]);spread(tokenEvents,r[7],first,r[2]+r[3]);}
 const prefillHigh=cumulativeAt(prefillEvents,times),prefillLow=cumulativeAt(prefillEvents,starts),tokensHigh=cumulativeAt(tokenEvents,times),tokensLow=cumulativeAt(tokenEvents,starts);
 const prefillRate=[],tokenRate=[];
 for(let i=0;i<nb;i++){const sec=(times[i]-starts[i])/1e9||binNs/1e9;prefillRate.push([times[i]/1e6,Math.max(0,prefillHigh[i]-prefillLow[i])/sec]);tokenRate.push([times[i]/1e6,Math.max(0,tokensHigh[i]-tokensLow[i])/sec]);}
 chart('servThru',{...base(),grid:{left:65,right:25,top:30,bottom:64,containLabel:false},xAxis:axis('模拟时间（ms）'),yAxis:axis('token/s'),tooltip:{...base().tooltip,formatter:params=>{const rows=Array.isArray(params)?params:[params];if(!rows.length)return '';return [`${num(rows[0].value[0],6)} ms`,...rows.map(p=>`${p.marker||''}${esc(p.seriesName)}：${withUnit(p.value[1],'token/s',2)}`)].join('<br>');}},series:[{name:'Prefill 速率',type:'line',showSymbol:false,step:'end',data:prefillRate},{name:'输出 token 速率',type:'line',showSymbol:false,step:'end',data:tokenRate}]});
}
function reqFilteredRows(){
 const q=$('reqId').value.trim().toLowerCase(),spec=[['reqIn',r=>r[6]],['reqOut',r=>r[7]],['reqTtft',r=>r[4]/1e6],['reqTpot',r=>r[5]/1e6],['reqLat',r=>r[3]/1e6]].map(([id,get])=>({get,min:bound(id+'Min'),max:bound(id+'Max')})).filter(x=>x.min!==null||x.max!==null);
 return servWindowRows().filter(r=>(!q||String(r[0]).toLowerCase().includes(q))&&spec.every(x=>{const v=x.get(r);return v!=null&&(x.min===null||v>=x.min)&&(x.max===null||v<=x.max);}));
}
function renderRequestTable(){
 const all=servWindowRows(),rows=reqFilteredRows(),k=servSort.key,d=servSort.dir,text=k===0||k===1;
 rows.sort((a,b)=>{const x=a[k],y=b[k];if(x==null&&y==null)return 0;if(x==null)return 1;if(y==null)return -1;const c=text?String(x).localeCompare(String(y),undefined,{numeric:true}):x-y;return c*d||(a[2]-b[2]);});
 const size=25,total=Math.max(1,Math.ceil(rows.length/size));servPage=Math.max(0,Math.min(servPage,total-1));
 $('reqInfo').textContent=`筛选后 ${num(rows.length,0)} 条 / 所选时间范围内 ${num(all.length,0)} 条请求`;$('reqPageInfo').textContent=`第 ${servPage+1}/${total} 页`;$('reqPrev').disabled=servPage===0;$('reqNext').disabled=servPage>=total-1;
 const fmt=(v,dv,scale=1)=>v==null?'—':num(v/scale,dv);
 const body=rows.slice(servPage*size,(servPage+1)*size).map(r=>`<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td class="num">${fmt(r[2],4,1e6)}</td><td class="num">${fmt(r[4],4,1e6)}</td><td class="num">${fmt(r[5],4,1e6)}</td><td class="num">${fmt(r[3],4,1e6)}</td><td class="num">${fmt(r[6],0)}</td><td class="num">${fmt(r[7],0)}</td></tr>`).join('');
 $('reqTable').innerHTML=rows.length?`<table><thead><tr>${REQ_COLS.map(([key,label])=>`<th class="sortable" data-key="${key}" aria-sort="${key===k?(d>0?'ascending':'descending'):'none'}">${esc(label)}${key===k?(d>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table>`:'<div class="empty">没有符合筛选的请求</div>';
 for(const th of $('reqTable').querySelectorAll('th[data-key]'))th.onclick=()=>{const key=Number(th.dataset.key);if(servSort.key===key)servSort.dir=-servSort.dir;else{servSort.key=key;servSort.dir=key>=2?-1:1;}servPage=0;renderRequestTable();};
}
function scatterRequests(rows){if(!rows.length)return empty('requestTimeline','当前时间范围没有请求');chart('requestTimeline',{...base(),xAxis:{...axis('请求到达时间（距仿真开始，ms）'),nameLocation:'middle',nameGap:30},yAxis:axis('耗时（ms）'),tooltip:{...base().tooltip,trigger:'item',formatter:p=>`${esc(p.seriesName)} · 请求 ${esc(p.data[2])}<br>请求到达时间：${num(p.data[0])} ms<br>${esc(p.seriesName)}：${num(p.data[1])} ms${p.seriesName==='TPOT'?' / token':''}<br>${p.seriesName==='TTFT'?'输入长度':'输出长度'}：${p.data[3]==null?'未知':num(p.data[3],0)} tokens`},series:[4,5].map((idx,i)=>({name:i?'TPOT':'TTFT',type:'scatter',symbolSize:5,data:rows.map(r=>[r[2]/1e6,r[idx]/1e6,String(r[0]),r[i?7:6]])}))});}
function traceWindow(b){const width=D.trace.bin_ns||binNs,t=b*width;return t>=state.lo*binNs&&t<rangeEndNs();}
let shadowPortKeyCache=null;
function isShadowQueue(q){if(isShadowId(q.node))return true;if(!shadowPortKeyCache)shadowPortKeyCache=new Set(D.ports.ports.filter(isShadowPort).map(p=>`${p.node}:${p.port}`));return shadowPortKeyCache.has(`${q.node}:${q.port}`);}
function tracePort(q){return !isShadowQueue(q)&&(state.port==='all'||`${q.node}:${q.port}`===state.port);}
function queueLengthTooltip(params){const rows=Array.isArray(params)?params:[params];if(!rows.length)return '';return [`时间：${num(rows[0].value[0],6)} ms`,...rows.map(p=>`${p.marker||''}${esc(p.seriesName)}：${p.value[1]==null?'无观测':num(p.value[1],6)+' KiB'}`)].join('<br>');}
function mergePortQueues(queues){const ports=new Map();queues.forEach(q=>{const key=`${q.node}:${q.port}`;let port=ports.get(key);if(!port){port={node:q.node,port:q.port,points:new Map()};ports.set(key,port);}q.points.forEach(([bin,value])=>port.points.set(bin,(port.points.get(bin)||0)+value));});return Array.from(ports.values()).map(port=>({...port,points:Array.from(port.points.entries()).sort((a,b)=>a[0]-b[0])}));}
function makeRowPicker(prefix,onChange){
 const hidden=new Set();let signature='',rows=[];
 const sync=()=>{for(const input of $(prefix+'List').querySelectorAll('input'))input.checked=!hidden.has(input.dataset.row);};
 const makeOption=item=>{const option=document.createElement('label'),input=document.createElement('input');option.className='row-option';input.type='checkbox';input.dataset.row=item.key;input.checked=!hidden.has(item.key);input.onchange=()=>{if(input.checked)hidden.delete(item.key);else hidden.add(item.key);onChange();};option.append(input,document.createTextNode(item.text));return option;};
 return{
  hide(){$(prefix+'Box').hidden=true;},
  // items: [{key, text, group?}] in display order; selections of known keys survive a refresh.
  set(items){
   rows=items;$(prefix+'Box').hidden=false;
   const next=JSON.stringify(items.map(item=>[item.key,item.group||'']));
   if(next!==signature){
    signature=next;
    const host=$(prefix+'List'),hasGroups=items.some(item=>item.group);
    host.className=hasGroups?'row-picker-groups':'row-picker-list';
    if(hasGroups){
     const grouped=new Map();
     for(const item of items){const g=item.group||'其他';if(!grouped.has(g))grouped.set(g,[]);grouped.get(g).push(item);}
     host.replaceChildren(...[...grouped].map(([g,members])=>{
      const box=document.createElement('div');box.className='row-picker-group';
      const head=document.createElement('div');head.className='row-picker-group-head';
      const title=document.createElement('span');title.textContent=`${g} (${members.length})`;head.append(title);
      const onlyBtn=document.createElement('button');onlyBtn.type='button';onlyBtn.textContent='仅选此组';onlyBtn.onclick=()=>{for(const item of rows)hidden.add(item.key);for(const m of members)hidden.delete(m.key);sync();onChange();};
      const selBtn=document.createElement('button');selBtn.type='button';selBtn.textContent='全选';selBtn.onclick=()=>{for(const m of members)hidden.delete(m.key);sync();onChange();};
      const clrBtn=document.createElement('button');clrBtn.type='button';clrBtn.textContent='清空';clrBtn.onclick=()=>{for(const m of members)hidden.add(m.key);sync();onChange();};
      head.append(onlyBtn,selBtn,clrBtn);
      const grid=document.createElement('div');grid.className='row-picker-list';
      grid.append(...members.map(makeOption));
      box.append(head,grid);return box;
     }));
    }else{
     host.replaceChildren(...items.map(makeOption));
    }
   }
   $(prefix+'All').onclick=()=>{hidden.clear();sync();onChange();};
   $(prefix+'None').onclick=()=>{for(const item of rows)hidden.add(item.key);sync();onChange();};
  },
  filter(list,keyOf){const shown=list.filter(x=>!hidden.has(keyOf(x)));$(prefix+'Count').textContent=`${shown.length} / ${list.length}`;return shown;}
 };
}
let queueHeatInput=null,portHeatInput=null;
const queuePicker=makeRowPicker('queueRows',()=>paintQueueHeat()),portPicker=makeRowPicker('portRows',()=>paintPortHeat());
function queueLabel(q){return `${deviceName(q.node)} 端口${q.port}`;}
function drawQueueHeat(queues,bins){
 queueHeatInput={queues,bins};
 queuePicker.set(queues.map(q=>({key:queueLabel(q),text:`${queueLabel(q)}（峰值 ${num(maxOf(q.points,p=>p[1])/1024,1)} KiB）`})));
 paintQueueHeat();
}
function paintQueueHeat(){
 const{queues,bins}=queueHeatInput,shown=queuePicker.filter(queues,queueLabel);
 if(!shown.length)return empty('queueHeat','请至少选择一个队列');
 const bi=new Map(bins.map((v,i)=>[v,i])),hd=[];shown.forEach((q,i)=>q.points.forEach(p=>{if(bi.has(p[0]))hd.push([bi.get(p[0]),i,p[1]/1024]);}));
 heat('queueHeat',bins.map(b=>num(btime(b))),shown.map(queueLabel),hd,'KiB',undefined,undefined,true,'ms');
}
// Rows are ordered by port bucket (or individual sending port); the first row is drawn at the top.
function portKey(p){return `${p.node}.${p.port}`;}
function drawPortHeat(rows,bins){
 portHeatInput={rows,bins};
 portPicker.set(rows.map(r=>({key:r.key,text:r.label,group:r.group||''})));
 paintPortHeat();
}
function paintPortHeat(){
 const{rows,bins}=portHeatInput,visible=portPicker.filter(rows,r=>r.key).slice().reverse();
 if(!visible.length)return empty('portHeat','请至少选择一个端口');
 const data=[];visible.forEach((row,i)=>{for(const[b,val]of row.values)if(inBin(b)&&val!==null)data.push([b-state.lo,i,val]);});
 heat('portHeat',bins.map(b=>num(btime(b))),visible.map(r=>r.label),data,'%',undefined,100,false,'ms');
}
function renderTrace(){const t=D.trace,missing=!(t.processed>0);
 if(missing){for(const id of ['queueHeat','queueLines','congestion','dropRank','protocols'])empty(id,t.status==='empty'?'未记录包事件':t.status==='skipped'?'本次跳过包事件扫描':'缺少 mix.tr 包事件数据','ENABLE_TRACE=1 的新运行可记录事件');queuePicker.hide();return;}
 const queues=t.queues.filter(tracePort).sort((a,b)=>maxOf(b.points,p=>p[1])-maxOf(a.points,p=>p[1])),bins=Array.from({length:M.bins},(_,i)=>i).filter(traceWindow);drawQueueHeat(queues,bins);
 const portQueues=mergePortQueues(t.queues.filter(tracePort)).sort((a,b)=>a.node-b.node||a.port-b.port);const qSeries=portQueues.map(q=>{const values=new Map(q.points.map(p=>[p[0],p[1]]));return{name:queueLabel(q),data:bins.map(b=>[btime(b),values.has(b)?values.get(b)/1024:null])};});if(state.port!=='all')qSeries.forEach(s=>{s.lineWidth=3;s.z=6;});line('queueLines',qSeries,'队列峰值合计 KiB',{option:{tooltip:{...base().tooltip,trigger:'axis',formatter:queueLengthTooltip}}});
 const ev=t.events.filter(p=>traceWindow(p[0]));line('congestion',[[4,'Drop'],[5,'ECN CE 接收'],[6,'PFC 接收'],[7,'CNP 接收']].map(([i,name])=>({name,data:ev.map(p=>[btime(p[0]),p[i]])})),'观测次数',{unit:'次'});const drops=t.drops.filter(tracePort).sort((a,b)=>b.count-a.count);bars('dropRank',drops.map(queueLabel).reverse(),[{name:'Drop',data:drops.map(q=>q.count).reverse()}],'事件数',true,undefined,'次');pie('protocols',t.protocols.map(p=>({name:p[0],value:p[1]})),'次');
}
function placeSwitchRowNonOverlapping(ids,y,links,pos,svgW,minGap){
 if(!ids.length)return;
 const items=ids.map((id,i)=>{
  const nbrXs=[];
  for(const l of links){
   const s=Number(l.src),d=Number(l.dst);
   if(s===id&&pos.has(d))nbrXs.push(pos.get(d).x);
   else if(d===id&&pos.has(s))nbrXs.push(pos.get(s).x);
  }
  const target=nbrXs.length?nbrXs.reduce((a,b)=>a+b,0)/nbrXs.length:((i+1)*svgW)/(ids.length+1);
  return{id,target};
 });
 items.sort((a,b)=>a.target-b.target||a.id-b.id);
 // Pool-adjacent-violators: merge colliding clusters and center each cluster on its mean target.
 const blocks=[];
 for(const it of items){
  blocks.push({items:[it],sumTarget:it.target,center:it.target});
  while(blocks.length>=2){
   const b2=blocks[blocks.length-1],b1=blocks[blocks.length-2];
   const b1Right=b1.center+((b1.items.length-1)*minGap)/2;
   const b2Left=b2.center-((b2.items.length-1)*minGap)/2;
   if(b2Left-b1Right<minGap-1e-6){
    blocks.pop();
    b1.items.push(...b2.items);
    b1.sumTarget+=b2.sumTarget;
    b1.center=b1.sumTarget/b1.items.length;
   }else break;
  }
 }
 const xs=[];
 for(const b of blocks){
  const start=b.center-((b.items.length-1)*minGap)/2;
  for(let k=0;k<b.items.length;k++)xs.push(start+k*minGap);
 }
 const pad=48,maxX=Math.max(pad,svgW-pad);
 if(xs[0]<pad){const shift=pad-xs[0];for(let i=0;i<xs.length;i++)xs[i]+=shift;}
 if(xs[xs.length-1]>maxX){const shift=xs[xs.length-1]-maxX;for(let i=0;i<xs.length;i++)xs[i]-=shift;}
 for(let i=0;i<items.length;i++)pos.set(items[i].id,{x:Math.max(pad,Math.min(maxX,xs[i])),y});
}
function physicalLinkPorts(links,ports){
 const next=new Map(),known=new Map(ports.map(p=>[`${p.node}:${p.port}`,p])),observedNodes=new Set(ports.map(p=>p.node)),used=new Set();
 function endpoint(node,peer,port,capacity){
  const key=`${node}:${port}`,record=known.get(key),valid=Number.isInteger(port)&&port>0&&!used.has(key);
  if(valid&&record&&record.peer===peer&&record.capacity_bps===capacity){used.add(key);return{port,record,observed:true};}
  if(valid&&!observedNodes.has(node)){used.add(key);return{port,record:null,observed:false};}
  return{port:null,record:null,observed:false};
 }
 return links.map((link,index)=>{
  // The native backend installs loopback first, then links in topology-file order.
  const a=next.get(link.src)||1,b=next.get(link.dst)||1;next.set(link.src,a+1);next.set(link.dst,b+1);
  const src=endpoint(link.src,link.dst,link.src_port??a,link.bandwidth_bps),dst=endpoint(link.dst,link.src,link.dst_port??b,link.bandwidth_bps);
  return{...link,linkIndex:index,srcPort:src.port,dstPort:dst.port,srcEndpoint:src,dstEndpoint:dst};
 });
}
function buildShadowPeerMap(allGpus){
 const decode=allGpus.filter(g=>!g.is_shadow&&g.pd_type==='decode');
 const pairs=new Map();
 if(!decode.length)return pairs;
 if(new Set(decode.map(g=>g.instance_idx)).size!==1)return pairs;
 const lanes=new Map(decode.map(g=>[`${g.pp_rank}:${g.tp_rank}`,g]));
 if(lanes.size!==decode.length||decode.length!==decode[0].pp_size*decode[0].tp_size)return pairs;
 for(const g of allGpus){
  if(!g.is_shadow||g.tp_size!==decode[0].tp_size||g.pp_size!==decode[0].pp_size)continue;
  const peer=lanes.get(`${g.pp_rank}:${g.tp_rank}`);
  if(peer)pairs.set(g.id,{src:g.primary_gpu,dst:peer.id});
 }
 return pairs;
}
function buildTopologyLayout(manifest,cluster){
 // Follow WebUI (#runs) topology rules:
 // 1. Exclude Prefill paired shadow KV-sender ranks and their links from the topology view.
 // 2. Group visible GPUs into physical host boxes aligned with their NVSwitch domains.
 // 3. Classify switches into 5 tiers: Spine (top), Leaf, Host+GPU (middle), NVSw, Supernode (bottom).
 // 4. Center switches over connected peers using Pool-Adjacent-Violators non-overlapping placement.
 const switches=[...new Set((manifest.switches||[]).map(Number))].sort((a,b)=>a-b);
 const switchSet=new Set(switches);
 const allLinks=(manifest.links||[]).map(l=>({...l,src:Number(l.src),dst:Number(l.dst),link_class:String(l.link_class||'').toLowerCase()}));
 let physicalCount=0,expandedCount=0;
 for(const node of (cluster?.nodes||[])){
  for(const inst of (node.instances||[])){
   const tp=Math.max(1,Number(inst.tp_size||1)),pp=Math.max(1,Number(inst.pp_size||1));
   const cnt=Math.max(1,Number(inst.num_npus||tp*pp));
   physicalCount+=cnt;
   expandedCount+=cnt*(inst.pd_type==='prefill'?2:1);
  }
 }
 const usesExpandedIds=expandedCount>physicalCount&&(switches.length?Math.min(...switches)>=expandedCount:Number(manifest.npu_endpoints||0)>=expandedCount);
 const rawNodeGroups=[],gpuMeta=new Map(),allGpus=[],shadowRanks=new Set();
 let gpuCursor=0,instGlobalIdx=0;
 for(let ni=0;ni<(cluster?.nodes||[]).length;ni++){
  const node=cluster.nodes[ni],gpus=[];
  for(const inst of (node.instances||[])){
   const tp=Math.max(1,Number(inst.tp_size||1)),pp=Math.max(1,Number(inst.pp_size||1)),ep=Math.max(1,Number(inst.ep_size||1));
   const cnt=Math.max(1,Number(inst.num_npus||tp*pp)),pdType=inst.pd_type||null,primaryStart=gpuCursor;
   for(let local=0;local<cnt;local++){
    const gid=gpuCursor++;
    gpus.push(gid);
    const meta={id:gid,node_idx:ni,instance_idx:instGlobalIdx,tp_size:tp,pp_size:pp,ep_size:ep,tp_rank:local%tp,pp_rank:Math.floor(local/tp)%pp,pd_type:pdType,is_shadow:false,dp_group:inst.dp_group||null,model_name:inst.model_name||'',hardware:inst.hardware||''};
    gpuMeta.set(gid,meta);allGpus.push(meta);
   }
   if(pdType==='prefill'&&usesExpandedIds){
    for(let local=0;local<cnt;local++){
     const gid=gpuCursor++;
     gpus.push(gid);shadowRanks.add(gid);
     const meta={id:gid,node_idx:ni,instance_idx:instGlobalIdx,tp_size:tp,pp_size:pp,ep_size:ep,tp_rank:local%tp,pp_rank:Math.floor(local/tp)%pp,pd_type:'prefill_shadow',is_shadow:true,primary_gpu:primaryStart+local,dp_group:inst.dp_group||null,model_name:inst.model_name||'',hardware:inst.hardware||''};
     gpuMeta.set(gid,meta);allGpus.push(meta);
    }
   }
   instGlobalIdx++;
  }
  rawNodeGroups.push({node_idx:ni,gpus});
 }
 if(gpuCursor===0){
  let nNpus=Number(manifest.npu_endpoints||0);
  const epSet=new Set();
  for(const lk of allLinks){if(!switchSet.has(lk.src))epSet.add(lk.src);if(!switchSet.has(lk.dst))epSet.add(lk.dst);}
  if(!nNpus&&epSet.size)nNpus=Math.max(...epSet)+1;
  const gpus=[...new Set([...Array.from({length:nNpus},(_,i)=>i),...epSet])].sort((a,b)=>a-b);
  for(const gid of gpus){
   const meta={id:gid,node_idx:0,instance_idx:0,tp_size:Math.max(1,gpus.length),pp_size:1,ep_size:1,tp_rank:gid,pp_rank:0,pd_type:null,is_shadow:false,dp_group:null,model_name:'',hardware:''};
   gpuMeta.set(gid,meta);allGpus.push(meta);
  }
  if(gpus.length)rawNodeGroups.push({node_idx:0,gpus});
 }else{
  const extra=[];
  for(const lk of allLinks){
   for(const ep of [lk.src,lk.dst]){
    if(!switchSet.has(ep)&&!gpuMeta.has(ep)){
     const meta={id:ep,node_idx:rawNodeGroups.length,instance_idx:instGlobalIdx,tp_size:1,pp_size:1,ep_size:1,tp_rank:0,pp_rank:0,pd_type:null,is_shadow:false,dp_group:null,model_name:'',hardware:''};
     gpuMeta.set(ep,meta);allGpus.push(meta);extra.push(ep);
    }
   }
  }
  if(extra.length){extra.sort((a,b)=>a-b);rawNodeGroups.push({node_idx:rawNodeGroups.length,gpus:extra});}
 }
 const visible=id=>!shadowRanks.has(Number(id));
 const visibleLinks=allLinks.filter(l=>visible(l.src)&&visible(l.dst));
 const visibleGpus=allGpus.filter(g=>visible(g.id));
 const gpuToNvsw=new Map();
 for(const lk of visibleLinks){
  if(lk.link_class==='nvlink'){
   if(!switchSet.has(lk.src)&&switchSet.has(lk.dst))gpuToNvsw.set(lk.src,lk.dst);
   else if(!switchSet.has(lk.dst)&&switchSet.has(lk.src))gpuToNvsw.set(lk.dst,lk.src);
  }
 }
 const nodeGroups=[];
 let hostIdx=0;
 for(const grp of rawNodeGroups){
  const visGpus=(grp.gpus||[]).filter(visible);
  if(!visGpus.length)continue;
  const byNvsw=new Map(),ungrouped=[];
  for(const g of visGpus){
   const sw=gpuToNvsw.get(g);
   if(sw!==undefined){if(!byNvsw.has(sw))byNvsw.set(sw,[]);byNvsw.get(sw).push(g);}
   else ungrouped.push(g);
  }
  if(byNvsw.size>1){
   for(const sw of [...byNvsw.keys()].sort((a,b)=>a-b)){
    nodeGroups.push({node_idx:hostIdx,label:`主机 ${hostIdx}（逻辑节点 ${grp.node_idx}）`,gpus:byNvsw.get(sw)});
    hostIdx++;
   }
   if(ungrouped.length){
    nodeGroups.push({node_idx:hostIdx,label:`主机 ${hostIdx}（逻辑节点 ${grp.node_idx}）`,gpus:ungrouped});
    hostIdx++;
   }
  }else{
   nodeGroups.push({node_idx:grp.node_idx,label:`节点 ${grp.node_idx}`,gpus:visGpus});
   hostIdx++;
  }
 }
 const visibleSwitches=switches.filter(sw=>{
  const hasVis=visibleLinks.some(l=>l.src===sw||l.dst===sw);
  if(hasVis)return true;
  return !allLinks.some(l=>l.src===sw||l.dst===sw);
 });
 const nvSwitches=[],supernodeSwitches=[],leafSwitches=[],spineSwitches=[];
 for(const sw of visibleSwitches){
  const adj=visibleLinks.filter(l=>l.src===sw||l.dst===sw);
  const hasNv=adj.some(l=>l.link_class==='nvlink');
  const hasSuper=adj.some(l=>l.link_class==='supernode');
  const touchesGpu=adj.some(l=>!switchSet.has(l.src===sw?l.dst:l.src));
  if(hasNv)nvSwitches.push(sw);
  else if(hasSuper)supernodeSwitches.push(sw);
  else if(touchesGpu)leafSwitches.push(sw);
  else spineSwitches.push(sw);
 }
 const gpuGap=72,nodePad=32,nodeGap=52,marginX=44;
 let curX=marginX;
 const pos=new Map(),nodeBoxes=[];
 const hasRdmaTier=leafSwitches.length>0||spineSwitches.length>0;
 const hasDirectGpuLinks=visibleLinks.some(l=>!switchSet.has(l.src)&&!switchSet.has(l.dst));
 const ySpine=44;
 const yLeaf=spineSwitches.length?132:58;
 const yGpu=hasRdmaTier?((leafSwitches.length?yLeaf:ySpine)+108):(hasDirectGpuLinks?92:72);
 const yNv=yGpu+100;
 const ySuper=nvSwitches.length?(yNv+72):(yGpu+100);
 const svgH=supernodeSwitches.length?(ySuper+48):nvSwitches.length?(yNv+48):(yGpu+62);
 for(const grp of nodeGroups){
  const gpus=grp.gpus||[];
  if(!gpus.length)continue;
  const startX=curX;
  gpus.forEach((gid,idx)=>{pos.set(Number(gid),{x:curX+nodePad+idx*gpuGap,y:yGpu});});
  const width=Math.max(1,gpus.length-1)*gpuGap+nodePad*2;
  nodeBoxes.push({nodeIdx:grp.node_idx,label:grp.label||`节点 ${grp.node_idx}`,x:startX-10,y:yGpu-28,w:width+20,h:72});
  curX+=width+nodeGap;
 }
 const naturalW=nodeGroups.length?(curX-nodeGap+marginX):460;
 const swMinGap=supernodeSwitches.length?106:96;
 const maxSwRow=Math.max(nvSwitches.length,supernodeSwitches.length,leafSwitches.length,spineSwitches.length);
 const swRowW=maxSwRow>0?((maxSwRow-1)*swMinGap+124):0;
 const svgW=Math.max(460,naturalW,swRowW);
 if(svgW>naturalW){
  const shiftX=(svgW-naturalW)/2;
  for(const p of pos.values())p.x+=shiftX;
  for(const nb of nodeBoxes)nb.x+=shiftX;
 }
 placeSwitchRowNonOverlapping(nvSwitches,yNv,visibleLinks,pos,svgW,swMinGap);
 placeSwitchRowNonOverlapping(supernodeSwitches,ySuper,visibleLinks,pos,svgW,swMinGap);
 placeSwitchRowNonOverlapping(leafSwitches,yLeaf,visibleLinks,pos,svgW,swMinGap);
 placeSwitchRowNonOverlapping(spineSwitches,ySpine,visibleLinks,pos,svgW,swMinGap);
 const shadowPeers=buildShadowPeerMap(allGpus);
 return{svgW,svgH,pos,nodeBoxes,switches:visibleSwitches,switchSet,nvSwitches,supernodeSwitches,leafSwitches,spineSwitches,gpus:visibleGpus,gpuMeta,shadowRanks,shadowPeers,usesExpandedIds};
}
let topologyLayoutCache=null;
function getTopologyLayout(){
 const manifest=C.manifest;
 if(!topologyLayoutCache||topologyLayoutCache.manifest!==manifest||topologyLayoutCache.cluster!==C.cluster){
  topologyLayoutCache={manifest,cluster:C.cluster,layout:buildTopologyLayout(manifest,C.cluster)};
 }
 return topologyLayoutCache.layout;
}
const topologyViewState=new Map();
function topoColorFor(lc){
 if(lc==='nvlink')return T.topoNvlink||'#2ecc71';
 if(lc==='supernode')return T.topoSupernode||'#a78bfa';
 if(lc==='rdma')return T.topoRdma||'#4f8cff';
 return T.topoOther||'#94a3b8';
}
function topoEdgePath(ps,pd,isDirectSameRow,slot,totalParallel){
 if(isDirectSameRow){
  const span=Math.abs(pd.x-ps.x),mx=(ps.x+pd.x)/2,arc=Math.min(68,28+Math.max(0,span/72-1)*8)+slot*10;
  return{tag:'path',attrs:`d="M ${ps.x.toFixed(1)} ${ps.y.toFixed(1)} Q ${mx.toFixed(1)} ${(ps.y-arc).toFixed(1)} ${pd.x.toFixed(1)} ${pd.y.toFixed(1)}"`,mx,my:ps.y-arc*0.5};
 }
 if(totalParallel>1){
  const dx=pd.x-ps.x,dy=pd.y-ps.y,len=Math.hypot(dx,dy)||1,off=slot*18;
  const cx=(ps.x+pd.x)/2-(dy/len)*off,cy=(ps.y+pd.y)/2+(dx/len)*off;
  return{tag:'path',attrs:`d="M ${ps.x.toFixed(1)} ${ps.y.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${pd.x.toFixed(1)} ${pd.y.toFixed(1)}"`,mx:(ps.x+2*cx+pd.x)/4,my:(ps.y+2*cy+pd.y)/4};
 }
 return{tag:'line',attrs:`x1="${ps.x.toFixed(1)}" y1="${ps.y.toFixed(1)}" x2="${pd.x.toFixed(1)}" y2="${pd.y.toFixed(1)}"`,mx:(ps.x+pd.x)/2,my:(ps.y+pd.y)/2};
}
function renderTopologyAt(id){
 const manifest=C.manifest;
 const layout=getTopologyLayout();
 const wrap=$(id),statsEl=$(id+'Stats'),toolsEl=$(id+'Tools'),legendEl=$(id+'Legend'),hoverBar=$(id+'Hover'),tooltipEl=$(id+'Tooltip'),stageEl=$(id+'Stage');
 if(!wrap)return;
 const {svgW,svgH,pos,nodeBoxes,switches,switchSet,nvSwitches,supernodeSwitches,leafSwitches,spineSwitches,gpus,gpuMeta,shadowRanks}=layout;
 if(!gpus.length&&!switches.length){
  if(statsEl)statsEl.textContent='';
  if(toolsEl)toolsEl.replaceChildren();
  if(legendEl)legendEl.replaceChildren();
  wrap.innerHTML='<div class="empty"><strong>缺少结构配置</strong></div>';
  return;
 }
 const visible=nid=>!shadowRanks.has(Number(nid));
 // Number physical ports on the full manifest links first so ns-3 port IDs match topology.txt order.
 const allPortLinks=physicalLinkPorts(manifest.links||[],D.ports.ports);
 const visibleLinks=allPortLinks.filter(e=>visible(e.src)&&visible(e.dst)&&pos.has(e.src)&&pos.has(e.dst));
 const totals=new Map(),parallel=new Map();
 for(const e of visibleLinks){const key=[e.src,e.dst].sort((a,b)=>a-b).join(':');totals.set(key,(totals.get(key)||0)+1);}
 if(statsEl){
  statsEl.textContent=`(${gpus.length} GPU · ${switches.length} 交换机 · ${visibleLinks.length} 链路)`;
 }
 const view=topologyViewState.get(id)||{zoom:1};
 topologyViewState.set(id,view);
 const applyZoom=()=>{
  const svg=wrap.querySelector('svg');
  if(svg)svg.style.width=(view.zoom*100).toFixed(0)+'%';
  const resetBtn=toolsEl?.querySelector('[data-topo-action="zoom-reset"]');
  if(resetBtn)resetBtn.textContent=Math.round(view.zoom*100)+'%';
 };
 if(toolsEl&&!toolsEl.dataset.bound){
  toolsEl.dataset.bound='1';
  toolsEl.innerHTML='<button type="button" class="topo-btn" data-topo-action="zoom-out" title="缩小">－</button><button type="button" class="topo-btn" data-topo-action="zoom-reset" title="重置为适应宽度">100%</button><button type="button" class="topo-btn" data-topo-action="zoom-in" title="放大">＋</button><button type="button" class="topo-btn" data-topo-action="download" title="保存拓扑 SVG 图片">保存 SVG</button>';
  toolsEl.onclick=ev=>{
   const btn=ev.target.closest('button[data-topo-action]');
   if(!btn)return;
   const act=btn.dataset.topoAction;
   if(act==='zoom-in')view.zoom=Math.min(4,+(view.zoom*1.25).toFixed(2));
   else if(act==='zoom-out')view.zoom=Math.max(1,+(view.zoom/1.25).toFixed(2));
   else if(act==='zoom-reset')view.zoom=1;
   else if(act==='download'){
    const svg=wrap.querySelector('svg');if(!svg)return;
    const clone=svg.cloneNode(true);
    clone.removeAttribute('style');
    clone.setAttribute('width',String(svgW));
    clone.setAttribute('height',String(svgH));
    const bgRect=document.createElementNS('http://www.w3.org/2000/svg','rect');
    bgRect.setAttribute('x','0');bgRect.setAttribute('y','0');bgRect.setAttribute('width',String(svgW));bgRect.setAttribute('height',String(svgH));bgRect.setAttribute('fill',T.raised||T.panel||'#181b1f');
    clone.insertBefore(bgRect,clone.firstChild);
    const blob=new Blob(['<?xml version="1.0" encoding="UTF-8"?>\n'+new XMLSerializer().serializeToString(clone)],{type:'image/svg+xml;charset=utf-8'});
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`${(M.name||'topology').replace(/[^\w\u4e00-\u9fa5.-]+/g,'_')}-topology.svg`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
    return;
   }
   applyZoom();
  };
 }
 if(legendEl){
  const present=new Set(visibleLinks.map(e=>e.link_class||'other'));
  const items=[];
  if(present.has('nvlink'))items.push(['NVLink',topoColorFor('nvlink')]);
  if(present.has('supernode'))items.push(['Supernode',topoColorFor('supernode')]);
  if(present.has('rdma'))items.push(['RDMA',topoColorFor('rdma')]);
  if([...present].some(c=>c!=='nvlink'&&c!=='supernode'&&c!=='rdma'))items.push(['其他链路',topoColorFor('other')]);
  if(state.port!=='all')items.push([`当前筛选端口 (${state.port})`,T.topoSelect||'#fbbf24']);
  legendEl.innerHTML=items.map(([label,color])=>`<span class="topo-legend-item"><span class="topo-swatch" style="background:${color}"></span>${esc(label)}</span>`).join('');
 }
 const portFilterOptions=new Set([...$('portFilter').options].map(o=>o.value));
 const defaultHint='悬停链路、GPU 或交换机查看端口与流量详情，点击链路可按端口筛选';
 const svgParts=[];
 // 1. Physical host / node boxes
 for(const nb of nodeBoxes){
  svgParts.push(
   `<rect x="${nb.x}" y="${nb.y}" width="${nb.w}" height="${nb.h}" rx="8" fill="${T.topoNodeBg}" stroke="${T.border}" stroke-width="1" stroke-dasharray="4 3" />`,
   `<text x="${nb.x+8}" y="${nb.y+nb.h-6}" fill="${T.muted}" font-size="10.5" font-family="system-ui,-apple-system,sans-serif">${esc(nb.label)}</text>`
  );
 }
 // 2. Physical links (clean hit area + visible stroke; selected port highlighted with inline port pills)
 const selectedPills=[];
 for(const e of visibleLinks){
  const ps=pos.get(e.src),pd=pos.get(e.dst);
  const key=[e.src,e.dst].sort((a,b)=>a-b).join(':');
  const idx=parallel.get(key)||0;parallel.set(key,idx+1);
  const totalP=totals.get(key)||1,slot=idx-(totalP-1)/2;
  const isDirectSameRow=!switchSet.has(e.src)&&!switchSet.has(e.dst)&&ps.y===pd.y;
  const geom=topoEdgePath(ps,pd,isDirectSameRow,slot,totalP);
  const lc=String(e.link_class||'').toLowerCase();
  const matchedClass=state.linkClass==='all'||lc===state.linkClass;
  const srcKey=e.srcPort!==null?`${e.src}:${e.srcPort}`:'',dstKey=e.dstPort!==null?`${e.dst}:${e.dstPort}`:'';
  const isPortSel=state.port!=='all'&&(state.port===srcKey||state.port===dstKey);
  const stroke=isPortSel?(T.topoSelect||'#fbbf24'):topoColorFor(lc);
  const width=isPortSel?2.8:(isDirectSameRow?1.7:1.6);
  const opacity=isPortSel?1.0:!matchedClass?.12:(state.port!=='all'?.28:.68);
  const srcName=`${deviceName(e.src)}.P${e.srcPort??'?'}`,dstName=`${deviceName(e.dst)}.P${e.dstPort??'?'}`;
  const stats=[e.srcEndpoint.record,e.dstEndpoint.record].filter(Boolean).map(portBusy).filter(Number.isFinite);
  const util=stats.length?sum(stats)/stats.length:null;
  const dirLabel=state.direction.toUpperCase();
  const srcVal=e.srcEndpoint.record?portValue(e.srcEndpoint.record):null;
  const dstVal=e.dstEndpoint.record?portValue(e.dstEndpoint.record):null;
  const trafficLines=[];
  if(srcVal!==null)trafficLines.push(`${srcName} ${dirLabel}：${num(srcVal/1e9,3)} GB`);
  if(dstVal!==null)trafficLines.push(`${dstName} ${dirLabel}：${num(dstVal/1e9,3)} GB`);
  const detail=[
   `链路 #${e.linkIndex}${lc?` (${linkClassShort(lc)})`:''}`,
   `端口：${srcName} ↔ ${dstName}`,
   `链路类型：${lc?groupName(lc):'未声明'}`,
   `配置带宽：${num(e.bandwidth_bps/1e9)} Gbit/s · 传播时延：${num(e.latency_ns)} ns`,
   ...(e.error_rate?[`配置错误率：${num(e.error_rate*100,6)}%`]:[]),
   ...trafficLines,
   ...(util!==null?[`端口对 ${dirLabel} 有流占用：${num(util)}%`]:[]),
  ].join('\n');
  const barTip=`链路 #${e.linkIndex} · ${srcName} ↔ ${dstName} | ${lc?linkClassShort(lc):'default'} | ${num(e.bandwidth_bps/1e9)} Gbit/s | ${num(e.latency_ns)} ns${srcVal!==null?` | ${dirLabel} ${num(srcVal/1e9,3)} GB`:''}${util!==null?` | 占用 ${num(util)}%`:''}`;
  const clickCandidates=[
   !switchSet.has(e.src)?srcKey:null,!switchSet.has(e.dst)?dstKey:null,srcKey,dstKey
  ].filter(k=>k&&portFilterOptions.has(k));
  const clickPort=clickCandidates[0]||'';
  svgParts.push(
   `<g class="topo-edge-group" data-src="${e.src}" data-dst="${e.dst}" data-port="${esc(clickPort)}" data-tip="${esc(barTip)}" data-detail="${esc(detail)}">`+
   `<${geom.tag} class="topo-edge-vis" ${geom.attrs} fill="none" stroke="${stroke}" stroke-width="${width}" stroke-linecap="round" opacity="${opacity}" />`+
   `<${geom.tag} class="topo-edge-hit" ${geom.attrs} />`+
   `</g>`
  );
  if(isPortSel){
   const addPill=(pFrom,pTo,label)=>{
    const dx=pTo.x-pFrom.x,dy=pTo.y-pFrom.y,len=Math.hypot(dx,dy)||1,t=Math.min(.32,32/len);
    const px=pFrom.x+dx*t,py=pFrom.y+dy*t,pw=Math.max(24,label.length*7+8);
    selectedPills.push(`<rect x="${(px-pw/2).toFixed(1)}" y="${(py-9).toFixed(1)}" width="${pw}" height="18" rx="4" fill="${T.topoSwBg}" stroke="${T.topoSelect||'#fbbf24'}" stroke-width="1.2" /><text x="${px.toFixed(1)}" y="${(py+3.5).toFixed(1)}" text-anchor="middle" fill="${T.nodeLabel}" font-size="10" font-family="ui-monospace,monospace" font-weight="600">${esc(label)}</text>`);
   };
   if(e.srcPort!==null)addPill(ps,pd,`P${e.srcPort}`);
   if(e.dstPort!==null)addPill(pd,ps,`P${e.dstPort}`);
  }
 }
 // 3. Switches (exact WebUI labels & colors: Spine, Leaf, NVSw, Supernode)
 const swVisCounts=new Map();
 for(const e of visibleLinks){
  for(const [a,b] of [[e.src,e.dst],[e.dst,e.src]]){
   if(!switchSet.has(a))continue;
   let rec=swVisCounts.get(a);if(!rec)swVisCounts.set(a,rec={gpu:0,sw:0});
   if(switchSet.has(b))rec.sw++;else rec.gpu++;
  }
 }
 for(const sw of switches){
  const p=pos.get(sw);if(!p)continue;
  const isNv=nvSwitches.includes(sw),isSuper=supernodeSwitches.includes(sw),isSpine=spineSwitches.includes(sw);
  const label=isNv?`NVSw ${sw}`:isSuper?`Supernode ${sw}`:isSpine?`Spine ${sw}`:`Leaf ${sw}`;
  const border=isNv?topoColorFor('nvlink'):isSuper?topoColorFor('supernode'):topoColorFor('rdma');
  const boxW=isSuper?92:70;
  const info=switchInfo(sw),vc=swVisCounts.get(sw)||{gpu:0,sw:0},visPorts=vc.gpu+vc.sw;
  const swPorts=visiblePortsAll().filter(pt=>pt.node===sw&&(state.linkClass==='all'||(pt.link_class||pt.group)===state.linkClass));
  const swTx=sum(swPorts,pt=>sum(pt.points.filter(r=>inBin(r[0])),r=>r[1]));
  const swRx=sum(swPorts,pt=>sum(pt.points.filter(r=>inBin(r[0])),r=>r[2]));
  const portDesc=`${visPorts}（${vc.gpu} GPU / ${vc.sw} 交换机）`;
  const detail=[
   `交换机 ${label} (SW${sw})`,
   `类型：${info?.roleZh||'交换机'}`,
   `链路类型：${info?.classes?.length?info.classes.map(linkClassShort).join(' / '):'未声明'}`,
   `连接端口：${portDesc}`,
   `单口带宽：${info?.bws?.length?info.bws.map(v=>num(v,0)+' Gbit/s').join(' / '):'未知'}`,
   ...(swPorts.length?[`当前时段转发 TX：${num(swTx/1e9,3)} GB · 接收 RX：${num(swRx/1e9,3)} GB`]:[]),
  ].join('\n');
  const barTip=`${label} (SW${sw}) | ${info?.roleZh||'交换机'} | 端口 ${portDesc}${swPorts.length?` | TX ${num(swTx/1e9,3)} GB / RX ${num(swRx/1e9,3)} GB`:''}`;
  svgParts.push(
   `<g class="topo-node-group" data-node="${sw}" data-tip="${esc(barTip)}" data-detail="${esc(detail)}">`+
   `<rect x="${(p.x-boxW/2).toFixed(1)}" y="${(p.y-13).toFixed(1)}" width="${boxW}" height="26" rx="6" fill="${T.topoSwBg}" stroke="${border}" stroke-width="1.5" />`+
   `<text x="${p.x.toFixed(1)}" y="${(p.y+4).toFixed(1)}" text-anchor="middle" fill="${T.nodeLabel}" font-size="10.5" font-weight="600" font-family="system-ui,-apple-system,sans-serif">${esc(label)}</text>`+
   `</g>`
  );
 }
 // 4. GPUs (clean circles with centered ID)
 for(const g of gpus){
  const gid=Number(g.id),p=pos.get(gid);if(!p)continue;
  const meta=gpuMeta.get(gid);
  const gPorts=visiblePortsAll().filter(pt=>pt.node===gid&&(state.linkClass==='all'||(pt.link_class||pt.group)===state.linkClass));
  const gTx=sum(gPorts,pt=>sum(pt.points.filter(r=>inBin(r[0])),r=>r[1]));
  const gRx=sum(gPorts,pt=>sum(pt.points.filter(r=>inBin(r[0])),r=>r[2]));
  const roleParts=[];
  if(meta){
   roleParts.push(`逻辑节点 ${meta.node_idx} · 实例 ${meta.instance_idx}${meta.pd_type?` (${meta.pd_type})`:''}`);
   roleParts.push(`TP ${meta.tp_rank}/${meta.tp_size} · PP ${meta.pp_rank}/${meta.pp_size}${meta.ep_size>1?` · EP ${meta.ep_size}`:''}${meta.dp_group?` · DP ${meta.dp_group}`:''}`);
   if(meta.hardware||meta.model_name)roleParts.push([meta.hardware,meta.model_name].filter(Boolean).join(' · '));
  }
  const detail=[
   `GPU ${gid}`,
   ...roleParts,
   ...(gPorts.length?[`当前时段 TX：${num(gTx/1e9,3)} GB · RX：${num(gRx/1e9,3)} GB`]:[]),
  ].join('\n');
  const barTip=`GPU ${gid}${roleParts.length?' | '+roleParts.slice(0,2).join(' | '):''}${gPorts.length?` | TX ${num(gTx/1e9,3)} GB / RX ${num(gRx/1e9,3)} GB`:''}`;
  svgParts.push(
   `<g class="topo-node-group" data-node="${gid}" data-tip="${esc(barTip)}" data-detail="${esc(detail)}">`+
   `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="14" fill="${T.topoGpuBg}" stroke="${topoColorFor('rdma')}" stroke-width="1.5" />`+
   `<text x="${p.x.toFixed(1)}" y="${(p.y+4).toFixed(1)}" text-anchor="middle" fill="${T.nodeLabel}" font-size="10.5" font-weight="600" font-family="system-ui,-apple-system,sans-serif">${gid}</text>`+
   `</g>`
  );
 }
 if(selectedPills.length)svgParts.push(`<g class="topo-selected-pills">${selectedPills.join('')}</g>`);
 wrap.innerHTML=`<svg viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">${svgParts.join('')}</svg>`;
 applyZoom();
 const showTooltip=(ev,text)=>{
  if(!tooltipEl||!stageEl||!text)return;
  tooltipEl.textContent=text;
  tooltipEl.hidden=false;
  const rect=stageEl.getBoundingClientRect();
  const tw=tooltipEl.offsetWidth||220,th=tooltipEl.offsetHeight||80;
  let x=ev.clientX-rect.left+14,y=ev.clientY-rect.top+14;
  if(x+tw>rect.width-8)x=Math.max(8,ev.clientX-rect.left-tw-14);
  if(y+th>rect.height-8)y=Math.max(8,ev.clientY-rect.top-th-14);
  tooltipEl.style.left=x+'px';tooltipEl.style.top=y+'px';
 };
 const hideTooltip=()=>{if(tooltipEl)tooltipEl.hidden=true;};
 const edgeGroups=[...wrap.querySelectorAll('.topo-edge-group')];
 const resetEdgeHighlight=()=>{
  for(const g of edgeGroups){const vis=g.querySelector('.topo-edge-vis');if(vis){vis.style.opacity='';vis.style.strokeWidth='';}}
 };
 for(const g of edgeGroups){
  g.addEventListener('mouseenter',ev=>{
   if(hoverBar)hoverBar.textContent=g.dataset.tip||defaultHint;
   showTooltip(ev,g.dataset.detail);
  });
  g.addEventListener('mousemove',ev=>showTooltip(ev,g.dataset.detail));
  g.addEventListener('mouseleave',()=>{if(hoverBar)hoverBar.textContent=defaultHint;hideTooltip();});
  g.addEventListener('click',()=>{
   const p=g.dataset.port;if(!p)return;
   $('portFilter').value=state.port===p?'all':p;
   apply();
  });
 }
 for(const n of wrap.querySelectorAll('.topo-node-group')){
  n.addEventListener('mouseenter',ev=>{
   const nid=n.dataset.node;
   for(const g of edgeGroups){
    const vis=g.querySelector('.topo-edge-vis');if(!vis)continue;
    const hit=g.dataset.src===nid||g.dataset.dst===nid;
    vis.style.opacity=hit?'1':'0.1';
    if(hit)vis.style.strokeWidth='2.6';
   }
   if(hoverBar)hoverBar.textContent=n.dataset.tip||defaultHint;
   showTooltip(ev,n.dataset.detail);
  });
  n.addEventListener('mousemove',ev=>showTooltip(ev,n.dataset.detail));
  n.addEventListener('mouseleave',()=>{
   resetEdgeHighlight();
   if(hoverBar)hoverBar.textContent=defaultHint;
   hideTooltip();
  });
 }
}
function renderTopology(){
 if(activeSection==='overview')renderTopologyAt('topology');
 if(activeSection==='configuration')renderTopologyAt('topologyConfig');
}
function renderSection(){
 switch(activeSection){
  case 'overview': {
   const ports=renderPorts(),groups=D.flows.groups.filter(inFlow);
   showKpis(groups,ports);
   renderLinkClassSummary(ports,groups);
   renderTopology();
   break;
  }
  case 'ports': {
   const qps=readPageData('portsData');
   D.qps=coarsenReport({meta:RAW.meta,qps},activeWindowFactor).qps;
   renderPorts();
   break;
  }
  case 'flows':
   D.flows.sample=readPageData('flowDetailsData');
   $('flowSampleNote').textContent=D.flows.sampled
    ? `散点与明细：${num(D.flows.sample.length,0)} 条样本 / ${num(D.flows.count,0)} 条原始记录`
    : '';
   renderFlows();
   break;
  case 'serving':
   Object.assign(D,readPageData('servingData'));
   renderServing();
   break;
  case 'packets': {
   const trace=readPageData('packetsData');
   D.trace=coarsenReport({meta:RAW.meta,trace},activeWindowFactor).trace;
   renderTrace();
   break;
  }
  case 'configuration': renderConfigs(); break;
  case 'sources': renderSources(); break;
 }
}
function showSection(id,updateHash=true,render=true){
  const sections=[...document.querySelectorAll('main .section')],valid=sections.some(section=>section.id===id);id=valid?id:'overview';activeSection=id;
 for(const section of sections)section.hidden=section.id!==id;
 $('kpis').hidden=id!=='overview';
 for(const link of document.querySelectorAll('.rail a[href^="#"]')){const current=link.getAttribute('href')==='#'+id;link.classList.toggle('active',current);if(current)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');}
 for(const rec of storedCharts.values())if(rec.el.closest('.section')?.id!==id)rec.visible=false;
 if(id!=='flows'&&frameTimer){clearInterval(frameTimer);frameTimer=null;$('playFrames').textContent='▶ 播放';$('playFrames').setAttribute('aria-pressed','false');}
 if(updateHash&&location.hash!=='#'+id)history.pushState(null,'','#'+id);
 window.scrollTo({top:0,behavior:'instant'});
 if(!render)return;
 requestAnimationFrame(()=>{
   if(activeSection!==id)return;
   renderSection();
 });
}
function initNavigation(){for(const link of document.querySelectorAll('.rail a[href^="#"]'))link.addEventListener('click',event=>{if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;event.preventDefault();showSection(link.getAttribute('href').slice(1));});window.addEventListener('hashchange',()=>showSection(location.hash.slice(1),false));showSection(location.hash.slice(1)||'overview',false,false);}

function pathCells(){const ids=endpointIds(),switches=getTopologyLayout().switchSet,adj=new Map();for(const e of (C.manifest.links||[]).filter(lk=>!isShadowLink(lk))){for(const[a,b]of [[e.src,e.dst],[e.dst,e.src]]){if(!adj.has(a))adj.set(a,[]);adj.get(a).push({node:b,latency:e.latency_ns,bandwidth:e.bandwidth_bps/1e9});}}const metric=$('pathMetric').value,data=[];ids.forEach((source,i)=>{const best=new Map([[source,{hops:0,latency:0,bandwidth:0}]]),todo=[source];while(todo.length){const a=todo.shift(),prev=best.get(a);if(a!==source&&!switches.has(a))continue;for(const e of adj.get(a)||[]){const candidate={hops:prev.hops+1,latency:prev.latency+e.latency,bandwidth:prev.hops?Math.min(prev.bandwidth,e.bandwidth):e.bandwidth},old=best.get(e.node);if(!old||candidate.hops<old.hops||(candidate.hops===old.hops&&candidate.latency<old.latency)){best.set(e.node,candidate);todo.push(e.node);}}}ids.forEach((d,j)=>{if(best.has(d))data.push([j,i,best.get(d)[metric]]);});});heat('pathMatrix',ids.map(String),ids.map(String),data,metric==='hops'?'跳':metric==='latency'?'ns':'Gbit/s');}
function deploymentData(){
 const usesExpanded=getTopologyLayout().usesExpandedIds;
 const root={name:'Cluster',children:[]},parallel=[],mem=[];let rank=0;
 for(const[nodeIndex,node]of(C.cluster.nodes||[]).entries()){
  const nodeTree={name:`Server ${nodeIndex}`,children:[]};
  if(node.cpu_mem)mem.push({name:`CPU ${nodeIndex}`,bw:node.cpu_mem.mem_bw,capacity:node.cpu_mem.mem_size,latency:node.cpu_mem.mem_latency});
  for(const[i,inst]of(node.instances||[]).entries()){
   let pp=inst.pp_size||1,tp=inst.tp_size;const configured=inst.num_npus;
   if(tp&&configured&&configured!==tp*pp&&configured%tp===0)pp=configured/tp;
   if(!tp)tp=configured?configured/pp:1;
   const count=configured||tp*pp,effective=count*(inst.pd_type==='prefill'&&usesExpanded?2:1),ep=inst.ep_size??null;
   const branch={name:`I${nodeIndex}.${i} · ${inst.pd_type||'combined'}`,detail:`${inst.model_name}\n${inst.hardware}\nTP=${tp} PP=${pp} EP=${ep??'未声明'} DP=${inst.dp_group||'—'}`,children:[]};
   const stageStart=rank;
   for(let j=0;j<effective;j++){
    const sender=j>=count,local=j%count,stage=Math.floor(local/tp),lane=local%tp;
    branch.children.push({name:sender?`Sender rank ${rank}`:`GPU rank ${rank}`,detail:branch.detail+(sender?'\nPrefill sender auxiliary endpoint':'')});
    parallel.push({rank,server:nodeIndex,instance:`I${nodeIndex}.${i}`,tp,pp,stage,lane,dp:inst.dp_group||null,ep,sender,start:stageStart});rank++;
   }
   nodeTree.children.push(branch);
   if(inst.npu_mem)mem.push({name:`I${nodeIndex}.${i} GPU`,bw:inst.npu_mem.mem_bw,capacity:inst.npu_mem.mem_size,latency:inst.npu_mem.mem_latency,mem_util:inst.npu_mem.mem_util});
  }
  root.children.push(nodeTree);
 }
 return{root,parallel,mem};
}
function parallelGroups(parallel){const groups=new Map(),rows=parallel.filter(p=>!p.sender);function add(name,members){if(members.length>1)groups.set(name,members.map(p=>p.rank));}const buckets=new Map();function bucket(name,p){if(!buckets.has(name))buckets.set(name,[]);buckets.get(name).push(p);}for(const p of rows){if(p.tp>1)bucket(`TP ${p.instance}/stage${p.stage}`,p);if(p.pp>1)bucket(`PP ${p.instance}/tp${p.lane}`,p);if(p.dp)bucket(`DP ${p.dp}/stage${p.stage}/tp${p.lane}`,p);if(p.ep>1)bucket(`EP ${p.ep<=p.tp?p.instance:(p.dp||p.instance)}/stage${p.stage}`,p);}for(const[name,members]of buckets)add(name,members);return{groups,rows};}
function renderClusterMetrics(){const {root,parallel,mem}=deploymentData();if(!root.children.length)empty('parallel','缺少实例与 rank 分配配置');else{const {groups,rows}=parallelGroups(parallel);if(!groups.size)empty('parallel','当前配置的 TP / PP / DP / EP 均为 1');else{const kind={TP:0,PP:1,DP:2,EP:3},names=[...groups.keys()].sort((a,b)=>kind[a.slice(0,2)]-kind[b.slice(0,2)]||a.localeCompare(b,undefined,{numeric:true})).reverse(),ids=rows.map(p=>p.rank),cells=[];names.forEach((g,i)=>groups.get(g).forEach(rank=>{const j=ids.indexOf(rank);if(j>=0)cells.push([j,i,1]);}));heat('parallel',ids.map(String),names,cells,'成员');}}
 const tiers=[['cxl_mem','CXL'],['remote_mem','Remote']];for(const[key,label]of tiers){const spec=C.memory[key]||{},raw=C.cluster[key]||{};if(Object.keys(spec).length||Object.keys(raw).length)mem.push({name:label,bw:raw.mem_bw??spec['mem-bw'],capacity:raw.mem_size,latency:raw.mem_latency??spec['mem-latency']});} const valid=mem.filter(m=>Number.isFinite(m.bw));bars('memory',valid.map(m=>m.name),[{name:'带宽',data:valid.map(m=>m.bw)}],'GB/s');}
function renderConfigs(){renderTopology();const links=(C.manifest.links||[]).map((e,i)=>({...e,origIndex:i})).filter(e=>!isShadowLink(e)).sort((a,b)=>linkClassOrder(a.link_class||'unknown')-linkClassOrder(b.link_class||'unknown')||a.origIndex-b.origIndex),shown=links,labels=shown.map(e=>`#${e.origIndex} ${deviceName(e.src)} ↔ ${deviceName(e.dst)}${e.link_class?` [${linkClassShort(e.link_class)}]`:''}`);bars('linkCapacity',labels,[{name:'配置带宽',data:shown.map(e=>({value:e.bandwidth_bps/1e9,itemStyle:e.link_class?{color:linkClassColor(e.link_class)}:undefined}))}],'Gbit/s');bars('linkLatency',labels,[{name:'传播时延',data:shown.map(e=>({value:e.latency_ns,itemStyle:e.link_class?{color:linkClassColor(e.link_class)}:undefined}))}],'ns');pathCells();renderClusterMetrics();}
function renderSources(){table('sourceTable',['数据源','状态','大小','文件'],M.files.map(f=>[f.kind,f.exists?'已识别':'缺失',f.exists?num(f.bytes/2**20)+' MiB':'—',f.path||'—']));const warnings=[...M.warnings,...(C.warnings||[]),...(D.ports.warnings||[]),...(D.qps.warnings||[]),...(D.trace.warnings||[])];const shadowCnt=getTopologyLayout().shadowRanks.size;const notes=['网页可合并最细粒度的整数倍；始终从原始汇总重算，点击应用后生效，不能细化到低于生成粒度。','时间筛选以报告分箱为边界；端口按区间结束时间、流按开始时间、请求按到达时间归窗。','端口利用率按参与流的 [开始, 完成) 时间并集 / 所选总时间计算，包含流内包间空隙；UDP 与反向 ACK/NACK 的实际端口观测建立流参与关系。缺少完整 trace / FCT 或无法确认覆盖时显示未知。','逐端口字节包括包头、控制包与逐跳转发；直连 / 交换网络汇总仅取 GPU 侧端口，交换机侧不重复计数。','消息大小分布保留全部流的精确字节大小，滚轮缩放时重新分桶，最细 1 B；FCT 的 CDF 与分位数按全量流的对数分箱近似。逐流散点和明细可抽样，筛选仅作用于报告中保留的明细。','物理端口筛选作用于端口与队列图。','包事件总量、丢弃排行、协议分布标示为整个已处理区间；事件计数不是唯一包数。','配置声明的容量、算法与候选路径不等于实际占用、执行顺序或 ECMP 路径。',...(shadowCnt?[`P/D 分离仿真中用于 KV 传输建模的 ${shadowCnt} 个内部辅助虚拟端点及其辅助端口已自动隐藏，对应 KV 传输流已映射至对端 Decode GPU 展示。`]:[]),...warnings];$('notes').innerHTML='<ul>'+notes.map(n=>`<li>${esc(n)}</li>`).join('')+'</ul>';}
function syncTime(){
 const startValue=Number($('timeLo').value),endValue=Number($('timeHi').value);
 const start=Math.min(Math.max(0,Number.isFinite(startValue)?Math.round(startValue*1e6):0),Math.max(0,configNs-1));
 const end=Math.min(configNs,Math.max(start+1,Number.isFinite(endValue)?Math.round(endValue*1e6):configNs));
 state.lo=Math.max(0,Math.min(M.bins-1,Math.floor(start/binNs)));
 state.hi=Math.max(state.lo,Math.min(M.bins-1,Math.ceil(end/binNs)-1));
 $('timeLo').value=state.lo*binMs;$('timeHi').value=btime(state.hi);
}
let windowSnapNote='';
function msText(ms){return String(+Number(ms).toPrecision(10));}
function windowFactor(commit){
 const ms=Number($('windowSize').value);if($('windowSize').value.trim()===''||!Number.isFinite(ms)||ms<=0)return NaN;
 const raw=ms*1e6/sourceBinNs,factor=Math.min(RAW.meta.bins,Math.max(1,Math.round(raw)));
 if(commit){const exact=Math.abs(raw-factor)<1e-6*Math.max(1,factor);windowSnapNote=exact?'':`（已取整为 ${msText(sourceBinNs*factor/1e6)} ms，须为最细 ${msText(sourceBinNs/1e6)} ms 的整数倍）`;$('windowSize').value=msText(sourceBinNs*factor/1e6);}
 return factor;
}
async function apply(){
 const sequence=++applySequence,factor=windowFactor(true),button=$('applyFilters');
 button.disabled=true;button.textContent='应用中…';$('applyStatus').textContent='正在更新视图…';
 try{
  const view=await viewForFactor(factor);if(sequence!==applySequence)return;
  activateView(factor,view);syncTime();state.linkClass=$('linkClassFilter').value;state.port=$('portFilter').value;state.direction=$('direction').value;
  state.frame=0;flowPage=0;
   renderSection();
  await new Promise(resolve=>requestAnimationFrame(resolve));
  if(sequence===applySequence)$('applyStatus').textContent=windowFactor(false)===activeWindowFactor?'已应用'+windowSnapNote:'窗口时长待应用';
 }catch(error){
  if(sequence===applySequence){$('applyStatus').textContent='应用失败：'+error.message;console.error(error);}
 }finally{
  if(sequence===applySequence){button.disabled=false;button.textContent='应用';}
 }
}
function buildPortFilterOptions(){
 const byBucket=new Map();
 for(const p of visiblePortsAll().slice().sort(comparePorts)){
  const b=portBucket(p);
  let rec=byBucket.get(b.key);if(!rec)byBucket.set(b.key,rec={label:b.label,ports:[]});
  rec.ports.push(p);
 }
 return '<option value="all">全部端口</option>'+[...byBucket.values()].map(g=>`<optgroup label="${esc(`${g.label} (${g.ports.length} 端口)`)}">${g.ports.map(p=>`<option value="${p.node}:${p.port}">${esc(portName(p))}</option>`).join('')}</optgroup>`).join('');
}
function init(){if(typeof echarts==='undefined')throw new Error('内嵌 ECharts 未加载');initNavigation();$('runName').textContent=M.name;$('timeLo').max=configNs/1e6;$('timeHi').max=configNs/1e6;$('timeHi').value=configNs/1e6;const classes=[...new Set([...visiblePortsAll().map(p=>p.link_class||p.group),...Object.entries(C.routes||{}).filter(([k])=>{const[a,b]=k.split(':');return !isShadowId(a)&&!isShadowId(b);}).map(([,v])=>v)].filter(x=>x&&x!=='transit'&&x!=='unknown'))].sort((a,b)=>linkClassOrder(a)-linkClassOrder(b)||a.localeCompare(b));$('linkClassFilter').innerHTML='<option value="all">全部链路</option>'+classes.map(c=>`<option value="${esc(c)}">${esc(groupName(c))}</option>`).join('');$('portFilter').innerHTML=buildPortFilterOptions();const ids=allEndpointIds();const flowOptions='<option value="all">全部节点</option>'+ids.map(i=>`<option value="${i}">节点 ${i}</option>`).join('');$('flowSrcFilter').innerHTML=flowOptions;$('flowDstFilter').innerHTML=flowOptions;$('windowSizeList').innerHTML=availableWindowFactors().map(factor=>`<option value="${msText(sourceBinNs*factor/1e6)}"></option>`).join('');$('windowSize').value=msText(sourceBinNs/1e6);$('windowSize').min=msText(sourceBinNs/1e6);$('windowSize').oninput=()=>{$('applyStatus').textContent='窗口时长待应用';};$('windowSize').onkeydown=e=>{if(e.key==='Enter')apply();};$('applyFilters').onclick=apply;$('resetFilters').onclick=()=>{$('timeLo').value=0;$('timeHi').value=configNs/1e6;$('linkClassFilter').value='all';$('portFilter').value='all';apply();};$('frameMs').onchange=()=>{state.frame=0;renderFrame();};for(const id of ['flowSport','flowDport','flowSizeMin','flowSizeMax','flowFctMin','flowFctMax','flowStartMin','flowStartMax','flowSlowMin','flowSlowMax'])$(id).oninput=()=>{flowPage=0;renderFlowTable();};for(const id of ['flowSrcFilter','flowDstFilter'])$(id).onchange=()=>{flowPage=0;renderFlowTable();};$('flowClearFilters').onclick=()=>{for(const id of ['flowSport','flowDport','flowSizeMin','flowSizeMax','flowFctMin','flowFctMax','flowStartMin','flowStartMax','flowSlowMin','flowSlowMax'])$(id).value='';$('flowSrcFilter').value='all';$('flowDstFilter').value='all';flowPage=0;renderFlowTable();};for(const id of ['matrixMetric','pathMetric','qpStatistic','qpAggMode','portAggMode','portAggStat','portHeatMode'])$(id).onchange=()=>id==='pathMetric'?pathCells():id==='matrixMetric'?renderFlows():renderPorts();$('frameSlider').oninput=()=>{state.frame=+$('frameSlider').value;renderFrame();};$('playFrames').onclick=()=>{if(frameTimer){clearInterval(frameTimer);frameTimer=null;$('playFrames').textContent='▶ 播放';$('playFrames').setAttribute('aria-pressed','false');}else{$('playFrames').textContent='❚❚ 暂停';$('playFrames').setAttribute('aria-pressed','true');frameTimer=setInterval(()=>{state.frame=(state.frame+1)%(Number($('frameSlider').max)+1);renderFrame();},800);}};
  $('flowPrev').onclick=()=>{flowPage--;renderFlowTable();};$('flowNext').onclick=()=>{flowPage++;renderFlowTable();};apply();}
try{init();window.dashboard={data:D,state,apply,charts:storedCharts};matchMedia('(prefers-color-scheme: light)').addEventListener('change',()=>{loadTheme();apply();});}catch(e){$('bootError').style.display='block';$('bootError').textContent='报告初始化失败：'+e.message;console.error(e);}
</script></body></html>'''



def _source_snapshot(paths):
    result = {}
    for value in paths:
        if value is None:
            continue
        path = Path(value).expanduser().resolve()
        if path.is_file():
            stat = path.stat()
            result[str(path)] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return result


def _atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=str(path.parent),
                                         prefix='.' + path.name + '.', suffix='.tmp',
                                         delete=False) as stream:
            name = stream.name
            stream.write(text)
        os.replace(name, str(path))
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def load_echarts(path=None):
    """Embed a pinned, integrity-checked asset for an offline report."""
    if path is None:
        cache_root = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache')))
        path = cache_root / 'llmservingsim' / ('echarts-' + ECHARTS_VERSION + '.min.js')
        if not path.is_file():
            _log('Downloading ECharts {} for offline embedding...'.format(ECHARTS_VERSION))
            with urllib.request.urlopen(ECHARTS_URL, timeout=60) as response:
                data = response.read(5 * 1024 * 1024 + 1)
            if len(data) > 5 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != ECHARTS_SHA256:
                raise ValueError('Downloaded ECharts asset failed the pinned SHA-256 check')
            _atomic_text(path, data.decode('utf-8'))
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError('Expected an ECharts {} JavaScript file under 5 MiB: {}'.format(ECHARTS_VERSION, path))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ECHARTS_SHA256:
        raise ValueError('ECharts SHA-256 mismatch; supply the unmodified {} dist/echarts.min.js'.format(ECHARTS_VERSION))
    return data.decode('utf-8').replace('</script', '<\\/script')


def load_dagre(path=None):
    """Embed pinned Dagre with its MIT notice for an offline report."""
    if path is None:
        cache_root = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache')))
        path = cache_root / 'llmservingsim' / ('dagre-' + DAGRE_VERSION + '.min.js')
        if not path.is_file():
            _log('Downloading Dagre {} for offline embedding...'.format(DAGRE_VERSION))
            with urllib.request.urlopen(DAGRE_URL, timeout=60) as response:
                data = response.read(1024 * 1024 + 1)
            if len(data) > 1024 * 1024 or hashlib.sha256(data).hexdigest() != DAGRE_SHA256:
                raise ValueError('Downloaded Dagre asset failed the pinned SHA-256 check')
            _atomic_text(path, data.decode('utf-8'))
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError('Expected a Dagre {} JavaScript file under 1 MiB: {}'.format(DAGRE_VERSION, path))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DAGRE_SHA256:
        raise ValueError('Dagre SHA-256 mismatch; supply the unmodified {} dist/dagre.min.js'.format(DAGRE_VERSION))
    return (DAGRE_LICENSE + data.decode('utf-8')).replace('</script', '<\\/script')


def _trace_cached(path, duration, args, warnings, fct_path=None, coverage_path=None):
    def progress(done, total):
        _stage_progress('trace', 'Scanning packet trace')(done, total, 'events')
    def scan():
        header = _read_trace_python(path, duration, args.bins, max_events=0,
                                    max_samples=0, bin_ns=args.window_ns)
        observer = None
        if header['total_records'] and args.trace_limit != 0:
            _log('Indexing completed-flow lifetimes for port occupancy...')
            observer = FlowOccupancy(fct_path, header['ports'], header['duration_ns'], args.window_ns,
                                     max_memory_bytes=args.occupancy_memory_mb * 1024 * 1024,
                                     sample_every=args.occupancy_sample)
            observer.mark_covered_nodes(_trace_coverage(coverage_path))
        result = read_trace(path, duration, args.bins, args.trace_limit,
                            args.trace_samples, progress=progress, bin_ns=args.window_ns,
                            occupancy=observer, engine=args.trace_engine)
        _BAR.complete('trace')
        result['flow_occupancy'] = (observer.finish(result['duration_ns'], complete=result['status'] == 'complete')
                                    if observer is not None else
                                    dict(status='missing', method='flow_active_union', ports=[], warnings=[
                                        'No packet records scanned; flow-active port occupancy is unknown.']))
        return result
    if args.skip_trace:
        _BAR.skip('trace')
        result = read_trace(None, duration, args.bins, bin_ns=args.window_ns)
        result['status'] = 'skipped'
        return result
    if path is None or not Path(path).is_file():
        _BAR.skip('trace')
        return scan()
    if args.no_trace_cache:
        return scan()
    path = Path(path)
    stat = path.stat()
    identity = {'version': TRACE_CACHE_VERSION, 'path': str(path.resolve()),
                'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino,
                'duration': duration, 'bin_ns': args.window_ns, 'limit': args.trace_limit,
                'samples': args.trace_samples, 'engine': args.trace_engine,
                'occupancy_memory_mb': args.occupancy_memory_mb, 'occupancy_sample': args.occupancy_sample,
                'flow_inputs': {key: list(value) for key, value in _source_snapshot([fct_path, coverage_path]).items()}}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    cache_file = path.parent / '.dashboard-cache' / ('trace-' + key + '.json.gz')
    if cache_file.is_file():
        try:
            with gzip.open(cache_file, 'rt', encoding='utf-8') as source:
                text = source.read(128 * 1024 * 1024 + 1)
            if len(text) <= 128 * 1024 * 1024:
                cached = json.loads(text)
                if cached.get('identity') == identity:
                    _log('Using cached trace summary: {}'.format(cache_file.name))
                    _BAR.skip('trace')
                    return cached['trace']
        except (OSError, ValueError, KeyError, EOFError):
            warnings.append('Ignored an unreadable trace summary cache; rebuilt it from the source.')
    result = scan()
    temp_path = None
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(cache_file.parent), delete=False) as tmp:
            temp_path = tmp.name
        with gzip.open(temp_path, 'wt', encoding='utf-8') as target:
            json.dump({'identity': identity, 'trace': result}, target, separators=(',', ':'), allow_nan=False)
        os.replace(temp_path, str(cache_file))
    except OSError as error:
        warnings.append('Could not save trace cache: {}'.format(error))
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
    return result


def build_report(args):
    paths = discover_input(args.input, args.cluster_config, args.serving_csv,
                           args.compare_serving_csv)
    output_dir = paths['output_dir']
    trace_path = Path(args.trace_file).expanduser().resolve() if args.trace_file else output_dir / 'mix.tr'
    comparison_configs = list(args.compare_config)
    for directory in args.compare_config_dir:
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError('Config comparison directory does not exist: {}'.format(directory))
        comparison_configs.extend(sorted(directory.glob('*.json')))
    for path in comparison_configs:
        if not Path(path).is_file():
            raise ValueError('Comparison config does not exist: {}'.format(path))
    file_specs = [('Port bandwidth', output_dir / 'port_bandwidth.csv'),
                  ('QP rate', output_dir / 'qp_rate.csv'),
                  ('Completed flows', output_dir / 'fct.txt'), ('Packet trace', trace_path),
                  ('Cluster config', paths['cluster']), ('Serving requests', paths['serving']),
                  ('Serving comparison', paths['compare']),
                  ('Network manifest', paths['ns3_dir'] / 'network_manifest.json'),
                  ('Physical topology', paths['ns3_dir'] / 'topology.txt'),
                  ('ns-3 settings', paths['ns3_dir'] / 'config.txt'),
                  ('Traced nodes', output_dir / 'trace.txt'),
                  ('Logical dimensions', paths['ns3_dir'] / 'logical_topology.json'),
                  ('Logical network', paths['run_dir'] / 'network' / 'network.yml'),
                  ('System algorithms', paths['run_dir'] / 'system' / 'system.json'),
                  ('Memory expansion', paths['run_dir'] / 'memory' / 'memory_expansion.json')]
    source_paths = [path for _, path in file_specs] + [Path(p) for p in comparison_configs]
    if args.echarts_js:
        source_paths.append(args.echarts_js)
    if args.dagre_js:
        source_paths.append(args.dagre_js)
    before = _source_snapshot(source_paths)
    config = load_configs(paths, comparison_configs)
    output = Path(args.output).expanduser().resolve() if args.output else output_dir / 'dashboard.html'
    if str(output) in before or output == Path(__file__).resolve():
        raise ValueError('Output path must not overwrite an input or the generator itself')
    warnings = []
    sizes = {'ports': _file_size(output_dir / 'port_bandwidth.csv'), 'flows': _file_size(output_dir / 'fct.txt'),
             'qps': _file_size(output_dir / 'qp_rate.csv'), 'trace': _file_size(trace_path)}
    csv_total = max(1, sizes['ports'] + sizes['flows'] + sizes['qps'])
    _BAR.plan({'discover': sizes['ports'], 'trace': sizes['trace'], 'ports': sizes['ports'],
               'flows': sizes['flows'], 'qps': sizes['qps'],
               'render': max(0.03 * (csv_total + sizes['trace']), 1 << 20)})
    _BAR.update('discover', 0.0, 'Reading Serving requests', force=True)
    serving = read_serving(paths['serving'], args.max_request_samples)
    comparison = read_serving(paths['compare'], args.max_request_samples)
    _log('Discovering the simulation time range...')
    duration = max(detect_duration(output_dir, _stage_progress('discover', 'Scanning time range')), int(serving['max_end_ns']), 1)
    _BAR.complete('discover')
    # Only scan QP timestamps if no other input supplies a useful horizon.
    if duration <= 1 and (output_dir / 'qp_rate.csv').is_file():
        for row in _dash_dict_rows(output_dir / 'qp_rate.csv', ('time_ns',)):
            try:
                duration = max(duration, int(row['time_ns']))
            except (ValueError, TypeError, OverflowError):
                pass
    args.bins = _window_count(duration, args.window_ns)
    trace = _trace_cached(trace_path, duration, args, warnings,
                           output_dir / 'fct.txt', output_dir / 'trace.txt')
    duration = max(duration, trace['duration_ns'])
    args.bins = _window_count(duration, args.window_ns)
    _log('Time windows: {} ms each, {:,} windows; final window may be shorter.'.format(
        args.window_ns / 1000000, args.bins))
    _log('Aggregating port samples...')
    ports = read_ports(output_dir / 'port_bandwidth.csv', duration, args.bins,
                       config['manifest'].get('npu_endpoints'), bin_ns=args.window_ns,
                       progress=_stage_progress('ports', 'Aggregating port samples'),
                       manifest=config['manifest'])
    _BAR.complete('ports')
    attach_flow_occupancy(ports, trace.get('flow_occupancy', {}), duration, args.window_ns)
    # Per-window unions already live in ports; keep trace diagnostics without duplicating them in HTML.
    trace['flow_occupancy'] = {key: value for key, value in trace.get('flow_occupancy', {}).items() if key != 'ports'}
    for key in ('sample', 'packets', 'index'):
        trace.pop(key, None)
    trace['warnings'] = [warning for warning in trace.get('warnings', [])
                         if not warning.startswith('Packet timelines group observed UDP headers')]
    _log('Aggregating completed flows...')
    flows = read_flows(output_dir / 'fct.txt', duration, args.bins,
                       args.max_flow_samples, args.max_flow_groups, bin_ns=args.window_ns,
                       progress=_stage_progress('flows', 'Aggregating completed flows'))
    _BAR.complete('flows')
    _log('Reconstructing QP send-limit state...')
    qps = read_qps(output_dir / 'qp_rate.csv', duration, args.bins, bin_ns=args.window_ns,
                   progress=_stage_progress('qps', 'Reconstructing QP state'))
    _BAR.complete('qps')
    for label, data in [('Completed flows', flows), ('Serving requests', serving),
                        ('Serving comparison', comparison)]:
        if data['invalid']:
            warnings.append('{}: skipped {:,} malformed rows.'.format(label, data['invalid']))
    if _source_snapshot(source_paths) != before:
        raise ValueError('An input changed while building the report; rerun after the simulation completes')
    files = [{'kind': kind, 'path': str(path) if path is not None else None,
              'exists': path is not None and Path(path).is_file(),
              'bytes': Path(path).stat().st_size if path is not None and Path(path).is_file() else 0}
             for kind, path in file_specs]
    meta = {'name': args.title or paths['run_dir'].name, 'input': str(Path(args.input).expanduser().resolve()),
            'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
            'duration_ns': duration, 'bin_ns': args.window_ns,
            'window_ms': args.window_ns / 1000000,
            'bins': args.bins, 'files': files, 'warnings': warnings}
    flow_details = flows.pop('sample')
    data = {'meta': meta, 'config': config, 'ports': ports, 'flows': flows,
            'qps': {'warnings': qps['warnings'], 'pairs': [
                {'src': pair['src'], 'dst': pair['dst']} for pair in qps['pairs']
            ]},
            'trace': {key: trace[key] for key in ('processed', 'status', 'warnings')}}
    _BAR.update('render', 0.2, 'Rendering HTML', force=True)
    def encode_payload(value):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                          allow_nan=False).replace('<', '\\u003c')

    asset = load_echarts(args.echarts_js)
    dagre_asset = load_dagre(args.dagre_js)
    # Replacement values may contain token-like source text; replace each
    # placeholder exactly once in a single regular-expression pass.
    replacements = {'__TITLE__': html.escape(meta['name']), '__DATA__': encode_payload(data),
                    '__FLOW_DETAILS__': encode_payload(flow_details),
                    '__SERVING_DATA__': encode_payload({'serving': serving, 'compare': comparison}),
                    '__PORTS_DATA__': encode_payload(qps), '__PACKETS_DATA__': encode_payload(trace),
                    '__ECHARTS__': asset, '__DAGRE__': dagre_asset}
    content = re.sub('|'.join(replacements), lambda m: replacements[m.group()], DASHBOARD_HTML)
    _BAR.update('render', 0.8, 'Writing HTML', force=True)
    _atomic_text(output, content)
    _BAR.complete('render', 'Done')
    _BAR.close()
    print('Wrote {}'.format(output))
    print('Ports: {} | completed flows: {:,} | QP events: {:,} | packet events: {:,} ({})'.format(
        len(ports['ports']), flows['count'], qps['events'], trace['processed'], trace['status']))
    print('HTML: {:.2f} MiB; fully offline after generation.'.format(output.stat().st_size / 2 ** 20))
    if args.summary_json:
        summary = Path(args.summary_json).expanduser().resolve()
        if str(summary) in before or summary == output or summary == Path(__file__).resolve():
            raise ValueError('Summary output must not overwrite an input, HTML output or generator')
        _atomic_text(summary, json.dumps({'meta': meta, 'ports': len(ports['ports']),
            'flows': flows['count'], 'flow_bytes': sum(g['bytes'] for g in flows['groups']),
            'tx_bytes': sum(p['total_tx'] for p in ports['ports']), 'qp_events': qps['events'],
            'trace_events': trace['processed'], 'trace_status': trace['status']}, indent=2, ensure_ascii=False))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', help='Run directory, ns3/output directory, or cluster JSON for config-only analysis')
    parser.add_argument('--output', type=Path, help='HTML file (default: INPUT/ns3/output/dashboard.html)')
    parser.add_argument('--title', help='Report title')
    parser.add_argument('--cluster-config', type=Path, help='Source cluster config; otherwise discover it from the run log')
    parser.add_argument('--serving-csv', type=Path, help='Serving request CSV; otherwise try the exact run-name sibling CSV')
    parser.add_argument('--compare-serving-csv', type=Path, help='Optional second Serving request CSV')
    parser.add_argument('--compare-config', type=Path, action='append', default=[], help='Additional cluster JSON; repeat as needed')
    parser.add_argument('--compare-config-dir', type=Path, action='append', default=[], help='Include JSON files from this directory in the parameter map')
    parser.add_argument('--window-ms', dest='window_ns', type=_window_ms_ns,
                        default=100000000, metavar='MS',
                        help='Finest retained time window in milliseconds; webpage can combine whole windows (default: 100)')
    parser.add_argument('--max-flow-samples', type=int, default=50000,
                        help='Maximum flow records embedded for scatter plots and detail (default: %(default)s); aggregates use all flows')
    parser.add_argument('--max-flow-groups', type=int, help='Optional maximum (source,destination,time) aggregate groups; default is unlimited')
    parser.add_argument('--max-request-samples', type=int, help='Optional maximum embedded request rows; default retains all requests')
    parser.add_argument('--trace-engine', choices=('auto', 'python', 'numpy'), default='auto', help='Bounded trace reader; auto uses NumPy when installed, otherwise standard Python')
    parser.add_argument('--trace-file', type=Path, help='Override the packet trace path')
    parser.add_argument('--trace-limit', type=int, help='Explicitly process only the first N packet events; report is marked partial')
    parser.add_argument('--trace-samples', type=int, default=1000, help='Bounded uniform packet event sample (default: 1000)')
    parser.add_argument('--occupancy-memory-mb', type=int, default=512, metavar='MB',
                        help='Memory allowed for the completed-flow lifetime index behind port occupancy; '
                             'runs with many flows need more (default: 512)')
    parser.add_argument('--occupancy-sample', type=int, default=1, metavar='N',
                        help='Examine every N-th eligible packet event for port occupancy; N>1 is faster but approximate '
                             '(default: 1, exact)')
    parser.add_argument('--skip-trace', action='store_true', help='Skip packet tracing while retaining CSV and configuration charts')
    parser.add_argument('--no-trace-cache', action='store_true', help='Disable the source-identity-keyed packet summary cache')
    parser.add_argument('--echarts-js', type=Path, help='Pinned ECharts 5.6.0 dist/echarts.min.js for offline report generation')
    parser.add_argument('--dagre-js', type=Path, help='Pinned Dagre 1.1.5 dist/dagre.min.js for offline report generation')
    parser.add_argument('--summary-json', type=Path, help='Optional small build summary for verification')
    args = parser.parse_args()
    for name, low in [('max_flow_samples', 0), ('max_request_samples', 1), ('max_flow_groups', 1)]:
        value = getattr(args, name)
        if value is not None and value < low:
            parser.error('--{} must be at least {}'.format(name.replace('_', '-'), low))
    for name, low, high in [('trace_samples', 0, 100000)]:
        if not low <= getattr(args, name) <= high:
            parser.error('--{} must be between {} and {}'.format(name.replace('_', '-'), low, high))
    if args.occupancy_sample < 1:
        parser.error('--occupancy-sample must be at least 1')
    if args.occupancy_memory_mb < 1:
        parser.error('--occupancy-memory-mb must be at least 1')
    if args.trace_limit is not None and args.trace_limit < 0:
        parser.error('--trace-limit must be nonnegative')
    try:
        build_report(args)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error) as error:
        _BAR.close()
        parser.exit(1, 'ns3-dashboard: {}\n'.format(error))
    finally:
        _BAR.close()


if __name__ == '__main__':
    main()
