"""Derive operation-specific effective links from a completed hardware sweep.

This is an explicit alternative to the acquisition's shared-latency model.
Both bandwidth and latency are fitted independently for each collective using
all its samples and the original relative-least-squares Ring fitter. Serving
results are never inputs. The acquisition and its original fits stay intact.

Supports both tiered multi-node ``hardware.yaml`` files (fitting ``nvlink``
and ``rdma`` independently and emitting 2-D ``[nvlink, rdma]`` cluster links
alongside per-tier files) and single-group ``hardware.yaml`` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .core import hardware_multinode as hardware


def _derive_interconnect(interconnect):
    samples = interconnect['samples']
    if not samples or any(sample.get('us_graphed') is None for sample in samples):
        raise ValueError('This calibration requires CUDA-graph timings for every sample')
    if any(sample['us'] != sample['us_graphed'] for sample in samples):
        raise ValueError('The fit target must be the recorded CUDA-graph timing')
    npus = interconnect['npus']
    memory_bw = interconnect['fit']['assumptions']['local_mem_bw_gbps']
    fits = {}
    for operation in hardware._COLLECTIVES:
        selected = [sample for sample in samples if sample['collective'] == operation]
        fits[operation] = hardware._fit(selected, npus=npus,
                                        local_mem_bw_gbps=memory_bw)
    joint = interconnect['fit']
    links = dict(
        link_bw=joint['bandwidth_gbps'],
        link_latency=joint['latency_ns'],
        collective_links={
            operation: dict(
                link_bw=fit['bandwidth_gbps'],
                link_latency=fit['latency_ns'],
            )
            for operation, fit in fits.items()
        },
    )
    return dict(
        method='independent per-collective relative least squares; '
               'all recorded graphed samples; no fixed latency',
        npus=npus,
        samples=len(samples),
        bandwidth_unit='GiB/s',
        latency_unit='ns',
        fits=fits,
        cluster_links=links,
    )


def derive(document):
    measured = document['measured']
    raw_tiers = measured.get('interconnect_tiers')
    if isinstance(raw_tiers, dict) and raw_tiers:
        measured_tiers = {
            name: record for name, record in raw_tiers.items()
            if isinstance(record, dict) and 'samples' in record
        }
        if not measured_tiers:
            raise ValueError('interconnect_tiers contains no measured tier samples')
        tier_results = {
            name: _derive_interconnect(record)
            for name, record in measured_tiers.items()
        }
        if 'nvlink' in tier_results and 'rdma' in tier_results:
            nv = tier_results['nvlink']['cluster_links']
            rd = tier_results['rdma']['cluster_links']
            combined_links = dict(
                link_bw=[nv['link_bw'], rd['link_bw']],
                link_latency=[nv['link_latency'], rd['link_latency']],
                collective_links={
                    operation: dict(
                        link_bw=[
                            nv['collective_links'][operation]['link_bw'],
                            rd['collective_links'][operation]['link_bw'],
                        ],
                        link_latency=[
                            nv['collective_links'][operation]['link_latency'],
                            rd['collective_links'][operation]['link_latency'],
                        ],
                    )
                    for operation in hardware._COLLECTIVES
                },
            )
            dims = ['nvlink', 'rdma']
        else:
            primary_name = ('nvlink' if 'nvlink' in tier_results
                            else 'rdma' if 'rdma' in tier_results
                            else next(iter(tier_results)))
            combined_links = tier_results[primary_name]['cluster_links']
            dims = [primary_name]
        return dict(
            method='independent per-collective relative least squares per tier; '
                   'all recorded graphed samples; no fixed latency',
            dims=dims,
            bandwidth_unit='GiB/s',
            latency_unit='ns',
            tiers=tier_results,
            cluster_links=combined_links,
        )

    interconnect = measured['interconnect']
    if interconnect is None:
        raise ValueError('No measured interconnect found in hardware.yaml')
    return _derive_interconnect(interconnect)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware-yaml', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error('--output-dir must not exist')
    import yaml

    source = args.hardware_yaml.read_bytes()
    result = derive(yaml.safe_load(source))
    result.update(input=str(args.hardware_yaml.resolve()),
                  input_sha256=hashlib.sha256(source).hexdigest(),
                  source_sha256={str(path.resolve()): hashlib.sha256(
                      path.read_bytes()).hexdigest()
                      for path in (Path(__file__), Path(hardware.__file__))})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'fit.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output_dir / 'cluster_links.json').write_text(
        json.dumps(result['cluster_links'], indent=2) + '\n')
    if 'tiers' in result:
        for tier_name, tier_res in result['tiers'].items():
            tier_dir = args.output_dir / tier_name
            tier_dir.mkdir(parents=True, exist_ok=True)
            (tier_dir / 'fit.json').write_text(json.dumps(tier_res, indent=2) + '\n')
            (tier_dir / 'cluster_links.json').write_text(
                json.dumps(tier_res['cluster_links'], indent=2) + '\n')
    print(args.output_dir / 'cluster_links.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
