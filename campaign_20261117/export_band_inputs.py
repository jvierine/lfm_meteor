"""Export November event and monostatic heights for altitude-band influx.

Reads the saved campaign influx product, the per-event physical fits and the
monostatic meteor selection. No fitting is repeated. The output holds, for
each quality event in the influx product, the median fitted height used by
influx.py, and the accepted monostatic apparent-beam heights inside the same
simultaneous recording intervals.
"""
import argparse
import hashlib
from pathlib import Path
import h5py
import numpy as np
from influx import in_intervals
from monostatic_selection import load_selection


def export(influx, events, sanya, group):
    with h5py.File(influx) as h:
        names = [n.decode() for n in h['event_id'][:]]
        intervals = h['recording_intervals_utc_ns'][:]
        attrs = {k: h.attrs[k] for k in ('altitude_factor', 'common_lower_km', 'common_upper_km',
                                         'monostatic_common', 'monostatic_total', 'tristatic_common',
                                         'quality_events', 'live_hours')}
    height = np.array([float(np.median(h5py.File(events / n / 'physical.h5')['height_km'][:]))
                       for n in names])
    keep, mono_height = load_selection(sanya)
    with h5py.File(sanya / 'catalogue.h5') as h:
        mono_time = h['event_start_utc_ns'][:] + (h['event_stop_utc_ns'][:] - h['event_start_utc_ns'][:]) // 2
    keep &= in_intervals(mono_time, intervals)
    lo, hi = attrs['common_lower_km'], attrs['common_upper_km']
    # Reproduce the saved altitude factor before exporting.
    assert int(keep.sum()) == attrs['monostatic_total']
    assert int(np.sum(keep & (mono_height >= lo) & (mono_height <= hi))) == attrs['monostatic_common']
    assert int(np.sum((height >= lo) & (height <= hi))) == attrs['tristatic_common']
    group['event_id'] = np.array(names, dtype=h5py.string_dtype())
    group['tristatic_event_median_height_km'] = height
    group['monostatic_apparent_beam_height_km'] = mono_height[keep]
    group.attrs.update(attrs)
    group.attrs.update(influx_source=str(influx), influx_sha256=hashlib.sha256(influx.read_bytes()).hexdigest(),
                       monostatic_source=str(sanya / 'meteor_selection.h5'),
                       height_definition='median fitted height over all used measurements, as in influx.py')
    print(group.name, len(names), 'events;', int(keep.sum()), 'monostatic', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/gpfs/pub/data_other/juha'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    late = a.root / '20261121_tristatic/matching/late'
    campaigns = {
        'november17': (a.root / '20261117_tristatic/november_mass_influx.h5',
                       a.root / '20261117_tristatic/events', a.root / '20261117_sanya'),
        'november21': (late / 'nov21_mass_influx.h5', late / 'events', late / '20261117_sanya'),
    }
    with h5py.File(a.output, 'w') as h:
        h.attrs['generator_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        for name, paths in campaigns.items():
            export(*paths, h.create_group(name))
    print(a.output)


if __name__ == '__main__':
    main()
