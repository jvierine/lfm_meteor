"""Per-event pooled RCS mass losses for the November campaigns.

Repeats the November branch of the pooled-figure calculation: fitted-beam RCS,
system temperature 250 K plus the modelled Sanya sky temperature, the pooled
lookup table, unique within-table roots, gain >= -10 dB and gaps <= 50 ms.
Unlike the figure product, event identifiers are kept so the masses can enter
the influx calculation. Paired values are checked against figure8.h5.
"""
import argparse
import hashlib
from pathlib import Path
import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from export_voltage_rcs_mass import RATE_FACTOR, invert

SANYA_RECEIVER_K = 250.
NOVEMBER_REFERENCE_K = 120.


def pooled_mass(path, sky_time, sky, interpolate, source):
    with h5py.File(path) as h:
        assert h.attrs['system_temperature_k'] == NOVEMBER_REFERENCE_K
        t = h['time_ns'][:]/1e9
        assert t.min() >= sky_time[0] and t.max() <= sky_time[-1]
        rcs = h['rcs_dbsm'][:] + 10*np.log10((SANYA_RECEIVER_K+np.interp(t, sky_time, sky))/NOVEMBER_REFERENCE_K)
        alt, vel, gain, ts = (h[k][:] for k in ('height_km', 'speed_km_s', 'relative_gain_db', 'time_s'))
    curves = interpolate(np.c_[alt, vel])
    rate = RATE_FACTOR*10**np.array([invert(c, r, source)[0] for c, r in zip(curves, rcs)])
    valid = (gain >= -10) & np.isfinite(rate)
    dt = np.diff(ts)
    use = valid[:-1] & valid[1:] & (dt <= .050001)
    return np.sum(dt[use]*(rate[:-1][use]+rate[1:][use])/2) if use.any() else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/gpfs/pub/data_other/juha'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    stage = a.root/'paired_mass_uncertainty'
    with h5py.File(stage/'lookup.h5') as h:
        grid = (h['altitude_km'][:], h['velocity_km_s'][:])
        interpolate = RegularGridInterpolator(grid, h['rcs_dbsm'][:], bounds_error=False, fill_value=np.nan)
        source = np.log10(h['source_n0_rM2_m_inv'][:])
    with h5py.File(stage/'figure8.h5') as h:
        pair_ids = h['mass_comparison/event_id'].asstr()[:]
        pair_rcs = dict(zip(pair_ids, h['mass_comparison/rcs_mass_kg'][:]))
    campaigns = {'17': a.root/'20261117_tristatic/november_mass_influx.h5',
                 '21': a.root/'20261121_tristatic/matching/late/nov21_mass_influx.h5'}
    with h5py.File(a.output, 'w') as out:
        out.attrs.update(system_temperature='250 K receiver plus modelled sky temperature',
                         generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         lookup=str(stage/'lookup.h5'))
        for day, influx in campaigns.items():
            with h5py.File(influx) as h:
                ids = h['event_id'].asstr()[:]
            with h5py.File(stage/'sanya_noise.h5') as h:
                sky_time, sky = h[day+'/unix_s'][:], h[day+'/sky_k'][:]
            events = a.root/f'202611{day}_tristatic/fitted_beam/events'
            mass = np.array([pooled_mass(events/e/'rcs.h5', sky_time, sky, interpolate, source) for e in ids])
            checked = [(pair_rcs[f'202611{day}:{e}'], m) for e, m in zip(ids, mass) if f'202611{day}:{e}' in pair_rcs]
            np.testing.assert_allclose(*zip(*checked), rtol=1e-10)
            g = out.create_group('november'+day)
            g['event_id'] = np.array(ids, dtype=h5py.string_dtype())
            g['rcs_mass_kg'] = mass
            g.attrs.update(influx_source=str(influx), paired_checked=len(checked),
                           usable=int(np.sum(np.isfinite(mass) & (mass > 0))))
            print(day, len(ids), 'events', g.attrs['usable'], 'usable;', len(checked), 'pairs match figure8', flush=True)
    print(a.output)


if __name__ == '__main__':
    main()
