"""Altitude-band mass influx and selection-weighted orbit classes, three campaigns.

Each campaign estimates only the influx from the altitude band it samples:
22 April 2024 below 95 km, 17 November 2026 from 95 to 103 km and
21 November 2026 above 103 km. The global rate is the sum of the three
band rates. Each band uses the campaign's own collecting area, radiant
exposure, speed weighting and monostatic height distribution:

    F_band = N_mono(band)/N_mono(ref) * N_tri(ref)/N_tri(band),

where ref is the campaign's existing reference interval near peak common-volume
sensitivity. Only tri-static events inside the band contribute. Events in the
band without usable masses receive the median weighted in-band contribution.

No trajectory, mass or orbit is refitted. The script first reproduces the
existing whole-altitude campaign estimates as a consistency check.
"""
import argparse
import hashlib
from pathlib import Path
import h5py
import numpy as np

P = np.linspace(3., 3.5, 101)
CRITERIA = ('TJMinusI', 'KMinusI', 'QMinusI', 'PMinusI', 'EpsilonMinusI')
GAUSS_K2 = 0.01720209895**2
JUPITER_A_AU = 5.2026


def criteria(a, e, inc, period):
    """Jopek and Williams (2013) cometary flags, as in the April classification."""
    with np.errstate(invalid='ignore', divide='ignore'):
        k = np.log(a*(1+e)/(1-e)) - 1
        aphelion = a*(1+e)
        energy = -GAUSS_K2/(2*a)
        tj = 1/a + 2*JUPITER_A_AU**-1.5*np.sqrt(np.maximum(a*(1-e*e), 0))*np.cos(np.deg2rad(inc))
    extra = (inc > 75) | (e >= 1)
    return np.stack([(tj < .58) | extra, (k > 0) | extra, (aphelion > 4.6) | extra,
                     (period*e > 2.5) | extra, (energy > -5.28e-5) | extra])


def event_fractions(a, e, inc, period, valid):
    flags = criteria(a, e, inc, period).astype(float)
    flags[:, ~valid] = np.nan
    return np.nanmean(flags, axis=2).T  # events x criteria


def strings(dataset):
    return dataset.asstr()[:] if dataset.dtype.kind == 'O' else np.char.decode(dataset[:])


def april(root):
    cat = root/'tristatic_seven_parameter_catalogue_20261108'
    cal = root/'tristatic_calibrated_likelihood_20261109'
    with h5py.File(cat/'products/radiants.h5') as h:
        ids = strings(h['event_id']); speed = h['speed_km_s'][:]
        hours = h['family_effective_exposure_sum_h'][:]; area = float(h.attrs['area_horizontal_km2'])
        live = float(h.attrs['observed_hours'])
    with h5py.File(cat/'products/altitude_correction.h5') as h:
        assert (strings(h['event_id']) == ids).all()
        height = h['tristatic_event_median_height_km'][:]
        mono = h['monostatic_event_median_height_km'][:]; falt = float(h.attrs['altitude_sampling_factor'])
    index = {e: i for i, e in enumerate(ids)}
    masses = {}
    with h5py.File(cal/'products/mass_influx.h5') as h:
        masses['dynamic'] = dict(zip(strings(h['event_id']), h['mass_kg'][:]))
    with h5py.File(cal/'current_mass_influx.h5') as h:
        masses['rcs'] = dict(zip(strings(h['rcs/event_id']), h['rcs/mass_kg'][:]))
    with h5py.File(cat/'orbits/orbits.h5') as h:
        orbit_ids = strings(h['event_id'])
        frac = event_fractions(h['a_au'][:], h['e'][:], h['i_deg'][:], h['period_years'][:], h['valid'][:])
    return dict(name='22 April 2024', ids=ids, height=height, speed=speed, hours=hours, area=area,
                altitude=95., falt=falt, mono=mono, mono_layer=(80., 120.), ref=(92., 95.), ref_closed=False,
                band=(80., 95.), live=live, masses=masses, orbit_index=np.array([index[e] for e in orbit_ids]),
                orbit_fraction=frac)


def november(folder, influx_name, group, revised=None, band=None, name=None, pooled_rcs=None):
    with h5py.File(folder/influx_name) as h:
        ids = strings(h['event_id']); speed = h['speed_km_s'][:]; hours = h['family_effective_hours'][:]
        attrs = dict(h.attrs)
        masses = {k: dict(zip(strings(h[k+'/event_id']), h[k+'/mass_kg'][:])) for k in ('dynamic', 'rcs')}
    if pooled_rcs is not None:
        # Pooled calibration: 250 K receiver plus modelled sky temperature, fitted beam.
        with h5py.File(pooled_rcs) as h:
            g = h[group]; assert (strings(g['event_id']) == ids).all()
            value = g['rcs_mass_kg'][:]
        masses['rcs'] = {e: m for e, m in zip(ids, value) if np.isfinite(m) and m > 0}
    if revised is not None:
        with h5py.File(folder/revised) as h:
            assert list(strings(h['event_id'])) == list(masses['dynamic'])
            masses['dynamic'] = dict(zip(strings(h['event_id']), h['revised_mass_kg'][:]))
    with h5py.File(folder.parent/'nov17/altitude_band_inputs.h5') as h:
        g = h[group]; assert (strings(g['event_id']) == ids).all()
        height = g['tristatic_event_median_height_km'][:]; mono = g['monostatic_apparent_beam_height_km'][:]
    with h5py.File(folder/'figure10.h5') as h:
        assert (strings(h['event_id']) == ids).all()
        a = h['a_au'][:]
        frac = event_fractions(a, h['e'][:], h['i_deg'][:], a**1.5, np.isfinite(a) & (a > 0))
    return dict(name=name, ids=ids, height=height, speed=speed, hours=hours,
                area=float(attrs['collecting_area_km2']), altitude=float(attrs['reference_altitude_km']),
                falt=float(attrs['altitude_factor']), mono=mono, mono_layer=(75., 120.),
                ref=(float(attrs['common_lower_km']), float(attrs['common_upper_km'])), ref_closed=True,
                band=band, live=float(attrs['live_hours']), masses=masses,
                orbit_index=np.arange(len(ids)), orbit_fraction=frac)


def inside(x, interval, closed):
    lo, hi = interval
    return (x >= lo) & ((x <= hi) if closed else (x < hi))


def base_weight(c):
    """Rate weight in tonne/day per kg, without altitude or speed factors."""
    earth = 4*np.pi*(6371.+c['altitude'])**2
    return 4*earth/c['area']*24/c['hours']/1000


def rates(c, select, factor):
    """Median-imputed rate, two-largest omission and source partition at every exponent.

    The partition uses each event's mean cometary fraction over the five
    criteria. Missing masses keep the median contribution and their own
    classification; events without orbits are kept separately as unclassified.
    """
    out = {}
    w0 = base_weight(c)*factor
    member = np.full(len(c['ids']), np.nan)
    member[c['orbit_index']] = c['orbit_fraction'].mean(axis=1)
    for kind, table in c['masses'].items():
        have = np.array([e in table for e in c['ids']]) & select
        absent = select & ~have
        mass = np.array([table[e] for e in c['ids'][have]])
        contribution = mass[None]*w0[have][None]*(72/c['speed'][have][None])**P[:, None]
        missing = int(absent.sum())
        measured = contribution.sum(axis=1)
        median = np.median(contribution, axis=1)
        full = np.concatenate([contribution, np.repeat(median[:, None], missing, axis=1)], axis=1)
        votes = np.r_[member[have], member[absent]]
        known = np.isfinite(votes)
        partition = np.stack([full[:, known]@votes[known], full[:, known]@(1-votes[known]),
                              full[:, ~known].sum(axis=1)], axis=1)
        np.testing.assert_allclose(partition.sum(axis=1), measured+missing*median)
        out[kind] = dict(measured=measured, median_adjusted=measured+missing*median,
                         omit_top_two=np.sort(contribution, axis=1)[:, :-2].sum(axis=1),
                         measured_events=int(have.sum()), missing_events=missing,
                         largest_fraction=contribution.max(axis=1)/measured,
                         cometary_asteroidal_unclassified=partition)
    return out


def band_factor(c):
    top = c['band'][1] >= 120  # include the upper layer limit only for the highest band
    mono_band = inside(c['mono'], c['band'], top) & inside(c['mono'], c['mono_layer'], True)
    tri_band = inside(c['height'], c['band'], top)
    mono_ref = inside(c['mono'], c['ref'], c['ref_closed'])
    tri_ref = inside(c['height'], c['ref'], c['ref_closed'])
    assert np.all(tri_ref <= tri_band) and np.all(mono_ref <= mono_band), 'reference must lie inside band'
    counts = dict(mono_band=int(mono_band.sum()), mono_ref=int(mono_ref.sum()),
                  tri_band=int(tri_band.sum()), tri_ref=int(tri_ref.sum()), tri_all=len(c['height']))
    return counts['mono_band']/counts['mono_ref']*counts['tri_ref']/counts['tri_band'], tri_band, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--april-results', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--table', type=Path)
    parser.add_argument('--pooled-november-rcs', type=Path,
                        help='per-event pooled November RCS masses replacing the 120 K reductions')
    a = parser.parse_args()
    pooled = a.pooled_november_rcs
    campaigns = [april(a.april_results),
                 november(a.inputs/'nov17', 'november_mass_influx.h5', 'november17',
                          'november_mass_influx_top_two_mainlobe.h5', (95., 103.), '17 November 2026', pooled),
                 november(a.inputs/'nov21', 'nov21_mass_influx.h5', 'november21',
                          None, (103., 120.), '21 November 2026', pooled)]
    keys = ('april22', 'november17', 'november21')
    with h5py.File(a.output, 'w') as h:
        h.attrs.update(
            method='sum of three altitude-band rates; each band uses one campaign',
            band_factor='N_mono(band)/N_mono(ref)*N_tri(ref)/N_tri(band) within each campaign',
            missing_mass='median weighted in-band contribution, per campaign and estimator',
            uncertainty='p=3..3.5 sensitivity only; not a confidence interval',
            caveat='bands come from different nights and calibrations; no homogenized refit',
            classification='Jopek-Williams event-mean cometary fractions over saved bound orbital samples',
            corrected_classification='events weighted by daily-rate weight per event: area, exposure, band factor, (72/v)^p; only events inside their campaign band',
            november_rcs=str(pooled) if pooled else 'original 120 K campaign reductions',
            generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        h['p'] = P
        totals = {k: np.zeros(len(P)) for k in ('dynamic', 'rcs')}
        omit = {k: np.zeros(len(P)) for k in ('dynamic', 'rcs')}
        sources = {k: np.zeros((len(P), 3)) for k in ('dynamic', 'rcs')}
        equal = []; weighted_num = 0; weighted_den = 0
        for key, c in zip(keys, campaigns):
            g = h.create_group(key); g.attrs.update(name=c['name'], live_hours=c['live'],
                                                    band_km=c['band'], reference_km=c['ref'])
            whole = rates(c, np.ones(len(c['ids']), bool), c['falt'])
            factor, select, counts = band_factor(c)
            band = rates(c, select, factor)
            g.attrs.update(band_factor=factor, whole_altitude_factor=c['falt'], **counts)
            for label, result in (('whole_altitude', whole), ('band', band)):
                for kind, values in result.items():
                    sub = g.create_group(f'{label}/{kind}')
                    for name, value in values.items():
                        sub[name] = value
            for kind in totals:
                totals[kind] += band[kind]['median_adjusted']; omit[kind] += band[kind]['omit_top_two']
                sources[kind] += band[kind]['cometary_asteroidal_unclassified']
            print(c['name'], counts, 'F_band %.3f' % factor)
            for kind in ('dynamic', 'rcs'):
                print('  whole', kind, whole[kind]['median_adjusted'][[0, -1]].round(3),
                      '| band', kind, band[kind]['median_adjusted'][[0, -1]].round(3),
                      'n', band[kind]['measured_events'], '+', band[kind]['missing_events'])
            fraction = c['orbit_fraction']
            equal.append(fraction)
            w = (base_weight(c)*factor)[c['orbit_index']][:, None]*(72/c['speed'][c['orbit_index']])[:, None]**P[None]
            w *= select[c['orbit_index']][:, None]
            weighted_num = weighted_num + np.einsum('ep,ek->pk', w, fraction)
            weighted_den = weighted_den + w.sum(axis=0)
            g['orbit_event_cometary_fraction'] = fraction
        for kind in totals:
            h[f'total/{kind}/median_adjusted'] = totals[kind]; h[f'total/{kind}/omit_top_two'] = omit[kind]
            print('TOTAL', kind, totals[kind][[0, -1]].round(3), 'omit top two', omit[kind][[0, -1]].round(3))
            h[f'total/{kind}/cometary_asteroidal_unclassified'] = sources[kind]
            classified = sources[kind][:, 0]/sources[kind][:, :2].sum(axis=1)
            h[f'total/{kind}/classified_cometary_fraction'] = classified
            print('  cometary fraction of classified', classified[[0, -1]].round(3),
                  'unclassified fraction', (sources[kind][:, 2]/totals[kind])[[0, -1]].round(3))
            for key, c in zip(keys, campaigns):
                s = h[f'{key}/band/{kind}/cometary_asteroidal_unclassified'][:]
                print('   ', key, 'cometary fraction', (s[:, 0]/s[:, :2].sum(axis=1))[[0, -1]].round(3))
        equal = np.concatenate(equal)
        uncorrected = np.r_[equal.mean(axis=0), equal.mean()]
        corrected = weighted_num/weighted_den[:, None]
        corrected = np.column_stack([corrected, corrected.mean(axis=1)])
        h['classification/criteria'] = np.array(CRITERIA+('CombinedMean',), dtype=h5py.string_dtype())
        h['classification/equal_weight_cometary_fraction'] = uncorrected
        h['classification/corrected_cometary_fraction'] = corrected
        h['classification'].attrs.update(events=len(equal),
                                         corrected_events=int(sum(band_factor(c)[1][c['orbit_index']].sum() for c in campaigns)))
        print('classification events', len(equal), 'equal', uncorrected.round(3))
        print('corrected p=3', corrected[0].round(3), 'p=3.5', corrected[-1].round(3))
    if a.table:
        write_table(a.table, uncorrected, corrected)
    print(a.output)


def percent(x):
    return f'{100*x:.0f}\\%'


def span(values):
    lo, hi = sorted((round(100*values.min()), round(100*values.max())))
    return f'{lo}\\%' if lo == hi else f'{lo}--{hi}\\%'


def write_table(path, uncorrected, corrected):
    labels = [r'$T_J-i$', r'$K-i$', r'$Q-i$', r'$P-i$', r'$\varepsilon-i$', 'Combined']
    lines = ['% Generated by estimate_band_mass_influx.py',
             '% Equal-weight and selection-weighted fractions; weighted ranges span p=3..3.5.',
             r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r' & \multicolumn{2}{c}{Detected} & \multicolumn{2}{c}{Corrected} \\',
             r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
             r'Criterion & Com. & Ast. & Com. & Ast. \\', r'\midrule']
    for k, label in enumerate(labels):
        lines.append(f'{label} & {percent(uncorrected[k])} & {percent(1-uncorrected[k])} & '
                     f'{span(corrected[:, k])} & {span(1-corrected[:, k])} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', '']
    path.write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
