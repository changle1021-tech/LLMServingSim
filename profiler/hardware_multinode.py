"""Distributed multi-node hardware acquisition with separate NVLink and RDMA fits."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import traceback
import uuid

from .core import hardware_multinode as hardware
from .core import logger as log


_NETWORK_ENV = (
    'NCCL_IB_HCA', 'UCX_NET_DEVICES', 'NCCL_SOCKET_IFNAME',
    'GLOO_SOCKET_IFNAME', 'NCCL_IB_GID_INDEX', 'NCCL_IB_DISABLE',
    'NCCL_NET', 'NCCL_ALGO', 'NCCL_PROTO', 'NCCL_CROSS_NIC',
    'NCCL_PXN_DISABLE', 'NCCL_NET_GDR_LEVEL',
)
_TIER_CHOICES = ('nvlink', 'rdma', 'global')


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def _layout(npus):
    names = ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE',
             'MASTER_ADDR', 'MASTER_PORT')
    if any(name not in os.environ for name in names):
        raise ValueError('Launch this entry point with torchrun on every node')
    rank, local, world, local_world = (int(os.environ[key]) for key in names[:4])
    if (world != npus or world < 2 or local_world < 1 or world % local_world
            or not 0 <= rank < world or not 0 <= local < local_world
            or rank % local_world != local):
        raise ValueError('Invalid torchrun layout or --npus differs from WORLD_SIZE')
    return rank, local, world, local_world


def _resolve_tiers(requested, world, local_world):
    """Build per-tier rank subsets for separate intra-node (NVLink) and inter-node (RDMA) fits.

    Assumes standard torchrun contiguous rank-to-node layout (``rank % local_world == local_rank``):
      - ``nvlink``: node 0's local ranks ``[0, ..., local_world - 1]`` (intra-node only)
      - ``rdma``: ``local_rank == 0`` on every node ``[0, local_world, ...]`` (inter-node only)
      - ``global``: all ranks ``[0, ..., world - 1]`` (combined multi-node group)
    Global rank 0 is sub-rank 0 in every tier so rank 0 directly records all timings.
    """
    nodes = world // local_world
    if requested is None:
        selected = []
        if local_world >= 2:
            selected.append('nvlink')
        if nodes >= 2:
            selected.append('rdma')
    else:
        selected = list(dict.fromkeys(requested))
        for tier in selected:
            if tier not in _TIER_CHOICES:
                raise ValueError(f'Unsupported tier: {tier!r}')
        if 'nvlink' in selected and local_world < 2:
            raise ValueError('Tier "nvlink" requires at least 2 GPUs per node (LOCAL_WORLD_SIZE >= 2)')
        if 'rdma' in selected and nodes < 2:
            raise ValueError('Tier "rdma" requires at least 2 nodes (WORLD_SIZE / LOCAL_WORLD_SIZE >= 2)')
    if not selected:
        raise ValueError('No measurable communication tier for the given topology')

    plan = {}
    for tier in selected:
        if tier == 'nvlink':
            plan[tier] = dict(
                ranks=list(range(local_world)),
                npus=local_world,
                nodes=1,
                local_world_size=local_world,
                link_class='nvlink',
                scope='intra-node NVLink/P2P effective calibration',
            )
        elif tier == 'rdma':
            plan[tier] = dict(
                ranks=[node_idx * local_world for node_idx in range(nodes)],
                npus=nodes,
                nodes=nodes,
                local_world_size=1,
                link_class='rdma',
                scope='inter-node RDMA effective calibration (1 GPU per node)',
            )
        else:
            link_class = ('mixed' if (nodes >= 2 and local_world >= 2)
                          else ('nvlink' if nodes == 1 else 'rdma'))
            plan[tier] = dict(
                ranks=list(range(world)),
                npus=world,
                nodes=nodes,
                local_world_size=local_world,
                link_class=link_class,
                scope='effective calibration for the complete measured group',
            )

    unavailable = {}
    if local_world < 2 and 'nvlink' not in plan:
        unavailable['nvlink'] = {
            'unavailable': 'single GPU per node; intra-node NVLink requires local_world_size >= 2',
        }
    if nodes < 2 and 'rdma' not in plan:
        unavailable['rdma'] = {
            'unavailable': 'single node; inter-node RDMA requires nodes >= 2',
        }
    return selected, plan, unavailable


def _barrier(dist, name, rank, world, run_store, timeout_seconds=600):
    dist.init_process_group(
        'gloo',
        rank=rank,
        world_size=world,
        store=dist.PrefixStore(f'barrier/{name}/', run_store),
        timeout=datetime.timedelta(seconds=timeout_seconds),
    )
    try:
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _rdma_reference(path):
    environment = {key: os.environ.get(key) for key in _NETWORK_ENV}
    devices = sorted(str(p) for p in Path('/dev/infiniband').glob('uverbs*')
                     if p.is_char_device())
    if path is None:
        return dict(reference=None, environment=environment, devices=devices)
    reference = json.loads(path.read_text())
    for key, value in reference['environment'].items():
        if key not in _NETWORK_ENV:
            raise ValueError(f'Unsupported RDMA reference environment key: {key}')
        if os.environ.get(key) != value:
            raise ValueError(f'{key} differs from the vLLM RDMA reference')
    expected = sorted(p for p in reference['devices']
                      if Path(p).name.startswith('uverbs'))
    if not expected:
        raise ValueError('The vLLM RDMA reference must admit a uverbs device')
    if environment['NCCL_IB_DISABLE'] == '1' or environment['NCCL_NET'] == 'Socket':
        raise ValueError('TCP-only NCCL settings conflict with the RDMA reference')
    if devices != expected:
        raise ValueError('Mounted uverbs devices differ from the vLLM RDMA reference')
    for device in reference['devices']:
        if not Path(device).is_char_device():
            raise ValueError(f'Referenced RDMA device is unavailable: {device}')
    return dict(reference=str(path), reference_sha256=hashlib.sha256(
        path.read_bytes()).hexdigest(), mapping=reference,
        environment=environment, devices=devices)


def _nic_snapshot(reference):
    # Use all ports admitted by the reference, not every NIC on the host.
    ports = set()
    for assignment in reference.get('mapping', {}).get('assignments', []):
        ports.update(assignment['ports'])
    for entry in (reference['environment'].get('UCX_NET_DEVICES') or '').split(','):
        if ':' in entry and entry.rsplit(':', 1)[1].isdigit():
            ports.add(entry)
    if not ports:
        for device in reference['devices']:
            ibdev = Path('/sys/class/infiniband_verbs') / Path(device).name / 'ibdev'
            if ibdev.is_dir():
                for hca in ibdev.iterdir():
                    for port in (Path('/sys/class/infiniband') / hca.name / 'ports').glob('*'):
                        ports.add(f'{hca.name}:{port.name}')
    result = {}
    for entry in sorted(ports):
        hca, number = entry.split(':')
        port = Path('/sys/class/infiniband') / hca / 'ports' / number
        facts = {}
        for key in ('state', 'rate', 'counters/port_xmit_data',
                    'counters/port_rcv_data', 'counters/port_rcv_errors',
                    'counters/port_xmit_discards'):
            try:
                facts[key] = (port / key).read_text().strip()
            except OSError as exc:
                facts[key] = {'unavailable': str(exc)}
        result[entry] = facts
    return dict(at=hardware._dt(), ports=result, data_counter_unit='4-byte words')


def _combined(records, memory_bw):
    combined = dict(records[0])
    samples = [dict(row, repeat=index + 1) for index, record in enumerate(records)
               for row in record['samples']]
    fit = hardware._fit(samples, npus=combined['npus'],
                        local_mem_bw_gbps=memory_bw)
    combined.update(samples=samples, fit=fit,
        collective_fits=hardware._fit_collectives(samples,
            npus=combined['npus'], local_mem_bw_gbps=memory_bw,
            fixed_latency_ns=fit['latency_ns']))
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware', required=True)
    parser.add_argument('--npus', required=True, type=int)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--rdma-reference', type=Path)
    parser.add_argument(
        '--tiers',
        nargs='+',
        choices=_TIER_CHOICES,
        default=None,
        help='Tiers to measure and fit separately. Default: nvlink (intra-node) '
             'and rdma (inter-node) whenever the topology supports them. '
             'Add global to also measure the combined multi-node group.',
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    rank, local, world, local_world = _layout(args.npus)
    selected_tiers, tier_plan, unavailable_tiers = _resolve_tiers(
        args.tiers, world, local_world)
    import torch
    import torch.distributed as dist

    output = args.output_dir.resolve()
    created = False
    try:
        # Finish every node's preflight before creating a shared or local path.
        dist.init_process_group('gloo', rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=180))
        participant = dict(rank=rank, local_rank=local, hostname=socket.gethostname(),
            local_world_size=local_world, output=str(output), error=None,
            repeats=args.repeats, hardware=args.hardware,
            tiers=selected_tiers,
            run_id=uuid.uuid4().hex if rank == 0 else None)
        try:
            if output.exists():
                raise ValueError(f'Output directory must not exist: {output}')
            if local >= torch.cuda.device_count():
                raise ValueError('LOCAL_RANK does not name a visible CUDA device')
            participant['rdma'] = _rdma_reference(args.rdma_reference)
            torch.cuda.set_device(local)
            gpu = torch.cuda.get_device_properties(local)
            participant['gpu'] = dict(name=gpu.name, uuid=str(getattr(gpu, 'uuid', 'unknown')))
        except Exception as exc:
            participant['error'] = f'{type(exc).__name__}: {exc}'
        participants = [None] * world
        dist.all_gather_object(participants, participant)
        errors = [row for row in participants if row['error']]
        if errors:
            raise ValueError(f'Cluster preflight failed: {errors}')
        if any((row['repeats'], row['hardware'], row['local_world_size'], row['tiers'])
               != (args.repeats, args.hardware, local_world, selected_tiers)
               for row in participants):
            raise ValueError('All ranks must use the same acquisition settings')
        # Torchrun owns the TCP store. Unique prefixes prevent repeated groups
        # from consuming a previous group's NCCL bootstrap keys.
        run_store = dist.PrefixStore(
            f"hardware_multinode/{participants[0]['run_id']}/",
            dist.TCPStore(os.environ['MASTER_ADDR'], int(os.environ['MASTER_PORT']),
                          is_master=False,
                          timeout=datetime.timedelta(seconds=180)))
        output.mkdir(parents=True, exist_ok=True)
        created = True
        with (output / f'rank_{rank:03d}_start.json').open('x') as stream:
            json.dump(participant, stream, indent=2)
        if local == 0:
            _write(output / f'node_{rank:03d}_nic_before.json',
                   _nic_snapshot(participant['rdma']))
        if rank == 0:
            _write(output / 'provenance.json', dict(
                entry='python -m profiler.hardware_multinode', participants=participants,
                npus=world, repeats=args.repeats,
                tiers=selected_tiers, tier_plan=tier_plan,
                unavailable_tiers=unavailable_tiers,
                protocol='original global-rank-zero CUDA-graph and isolated timings per tier',
                fit='separate per-tier shared joint latency; per-operation bandwidth at that tier latency',
                torch=str(torch.__version__), cuda=torch.version.cuda,
                nccl=torch.cuda.nccl.version(),
                sources={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__), Path(hardware.__file__))}))
        dist.barrier()
        dist.destroy_process_group()
        log.configure('INFO')
        spec = hardware.probe_spec()
        memory_bw = int(spec['memory_bw_gbps'])

        tier_results = {}
        for tier_name in selected_tiers:
            tier = tier_plan[tier_name]
            tier_ranks = tier['ranks']
            tier_dir = output / tier_name
            tier_dir.mkdir(parents=True, exist_ok=True)
            if local == 0:
                _write(tier_dir / f'node_{rank:03d}_nic_before.json',
                       _nic_snapshot(participant['rdma']))
            _barrier(dist, f'{tier_name}_start', rank, world, run_store)

            records = []
            if rank in tier_ranks:
                sub_rank = tier_ranks.index(rank)
                sub_world = tier['npus']
                for index in range(args.repeats):
                    if sub_rank == 0:
                        log.info('[%s] Collective acquisition %d/%d across %d ranks (%s)',
                                 tier_name, index + 1, args.repeats, sub_world, tier_ranks)
                    samples = hardware._worker(
                        sub_rank, sub_world, hardware._SIZES_BYTES,
                        None, local_rank=local,
                        store=dist.PrefixStore(f'tier_{tier_name}/repeat_{index}/', run_store))
                    if sub_rank != 0:
                        continue
                    fit = hardware._fit(samples, npus=sub_world, local_mem_bw_gbps=memory_bw)
                    record = dict(
                        tier=tier_name,
                        link_class=tier['link_class'],
                        npus=sub_world,
                        ranks=tier_ranks,
                        collectives=list(hardware._COLLECTIVES),
                        dtype='bfloat16',
                        samples=samples,
                        fit=fit,
                        launch=dict(kind='torchrun', nodes=tier['nodes'],
                                    local_world_size=tier['local_world_size']),
                        scope=tier['scope'],
                        sample_bytes='AllReduce input; AllGather local input; ReduceScatter local output',
                        collective_fits=hardware._fit_collectives(
                            samples, npus=sub_world,
                            local_mem_bw_gbps=memory_bw, fixed_latency_ns=fit['latency_ns']))
                    repeat_dir = tier_dir / f'repeat_{index + 1:03d}'
                    hardware.write_hardware_yaml(repeat_dir / 'hardware.yaml',
                                                 args.hardware, spec, record)
                    records.append(record)

            _barrier(dist, f'{tier_name}_end', rank, world, run_store, timeout_seconds=600)
            if local == 0:
                _write(tier_dir / f'node_{rank:03d}_nic_after.json',
                       _nic_snapshot(participant['rdma']))
            if rank == 0:
                combined_tier = _combined(records, memory_bw)
                _write(tier_dir / 'raw_samples.json', combined_tier['samples'])
                hardware.write_hardware_yaml(tier_dir / 'hardware.yaml',
                                             args.hardware, spec, combined_tier)
                tier_defaults = hardware._defaults(spec, combined_tier)
                _write(tier_dir / 'cluster_links.json',
                       hardware.cluster_links_from_defaults(tier_defaults))
                tier_results[tier_name] = combined_tier
                tfit = combined_tier['fit']
                log.info('[%s] fit: link_bw=%.6f GiB/s  link_latency=%d ns  mean |residual|=%.1f%%',
                         tier_name, tfit['bandwidth_gbps'], tfit['latency_ns'],
                         tfit['mean_abs_residual_pct'])

        if local == 0:
            _write(output / f'node_{rank:03d}_nic_after.json',
                   _nic_snapshot(participant['rdma']))
        dist.init_process_group('gloo', rank=rank, world_size=world,
                                store=dist.PrefixStore('completion/', run_store),
                                timeout=datetime.timedelta(seconds=180))
        dist.barrier()
        if rank == 0:
            all_samples = [
                dict(row, tier=tier_name, tier_npus=record['npus'])
                for tier_name, record in tier_results.items()
                for row in record['samples']
            ]
            _write(output / 'raw_samples.json', all_samples)
            tiers_doc = dict(tier_results)
            tiers_doc.update(unavailable_tiers)
            global_inter = tier_results.get('global')
            _, hw_doc = hardware.write_tiered_hardware_yaml(
                output / 'hardware.yaml', args.hardware, spec, tiers_doc,
                global_inter=global_inter)
            cluster_links = hardware.cluster_links_from_defaults(hw_doc['defaults'])
            _write(output / 'cluster_links.json', cluster_links)
            _write(output / 'COMPLETED.json', dict(
                status='completed',
                repeats=args.repeats,
                tiers=selected_tiers,
                samples=len(all_samples),
                samples_by_tier={name: len(rec['samples'])
                                 for name, rec in tier_results.items()},
                hardware_yaml_sha256=hashlib.sha256(
                    (output / 'hardware.yaml').read_bytes()).hexdigest(),
                cluster_links_sha256=hashlib.sha256(
                    (output / 'cluster_links.json').read_bytes()).hexdigest()))
            log.success('Wrote %s and %s', output / 'hardware.yaml',
                        output / 'cluster_links.json')
        dist.barrier()
        return 0
    except BaseException as exc:
        if created:
            _write(output / f'ABORTED_rank_{rank:03d}.json',
                   dict(status='aborted', error=traceback.format_exc()))
            if rank == 0:
                (output / 'COMPLETED.json').unlink(missing_ok=True)
                _write(output / 'ABORTED.json', dict(status='aborted',
                                                   error=str(exc)))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    sys.exit(main())
