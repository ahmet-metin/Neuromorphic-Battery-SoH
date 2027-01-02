"""Reproduce the Type A intervals and meter-error scenarios for Table 6A.

Run from the repository root:
    python -m pip install scipy
    python validation/energy_uncertainty.py

The implementation was assisted by ChatGPT (OpenAI). All quantities are
computed from the original retained result.json records; no new experiments,
model training or synthetic observations are used.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t


def welch_log_ratio(akd, cpu):
    """95% CI for ratio of geometric means, expressed as percent change."""
    a, b = np.log(akd), np.log(cpu)
    va = a.var(ddof=1) / len(a)
    vb = b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb)**2 / (va**2 / (len(a)-1) + vb**2 / (len(b)-1))
    center = a.mean() - b.mean()
    half = t.ppf(0.975, df) * se
    lo, hi = 100 * np.expm1([center-half, center+half])
    return float(lo), float(hi), float(df)


def analyze(root):
    directory = root / 'hardware/02_CPU_Esdegerlik_2026-12-07/rpi_check/main'
    paths = sorted(directory.rglob('result.json'))
    if len(paths) != 90:
        raise ValueError(f'Expected 90 saturation runs; found {len(paths)}')
    groups = defaultdict(list)
    records = [json.loads(p.read_text()) for p in paths]
    if sum(x['count'] for x in records) != 19623417:
        raise ValueError('Unexpected saturation prediction count')
    if any(x['mismatch'] or x.get('smoke') for x in records):
        raise ValueError('Unexpected invalid/smoke run')
    for x in records:
        model = x['model']
        if 'flat' not in model and 'gap' not in model:
            continue  # FP32 models are not matched integer comparisons.
        dataset = re.search(r'D[123]', model).group()
        architecture = 'FLAT' if 'flat' in model else 'GAP'
        if x['mode'] not in ('akida', 'chip'):
            raise ValueError(f"Unexpected execution mode: {x['mode']}")
        processor = 'AKD' if x['mode'] == 'chip' else 'CPU'
        groups[dataset, architecture, processor].append(x)
    if len(groups) != 12 or sum(map(len, groups.values())) != 60:
        raise ValueError('Expected 12 groups (60 matched-model runs)')
    result = []
    for ds in ('D1', 'D2', 'D3'):
        for arch in ('FLAT', 'GAP'):
            a, b = groups[ds, arch, 'AKD'], groups[ds, arch, 'CPU']
            if len(a) != 5 or len(b) != 5:
                raise ValueError(f'{ds} {arch}: expected five runs per processor')

            def values(rows, field):
                return np.asarray([float(x[field]) for x in rows])

            at, bt = values(a, 'total_mj'), values(b, 'total_mj')
            ai, bi = values(a, 'extra_mj'), values(b, 'extra_mj')
            ar, br = values(a, 'rate'), values(b, 'rate')
            for v in (at, bt, ai, bi, ar, br):
                if not np.all(np.isfinite(v) & (v > 0)):
                    raise ValueError('Positive finite values required')
            ratio = at.mean() / bt.mean()
            inc_ratio = ai.mean() / bi.mean()
            lo, hi, df = welch_log_ratio(at, bt)
            il, ih, idf = welch_log_ratio(ai, bi)

            # Correct the recorded active power by a common additive offset.
            # A constant offset of d W changes energy/prediction by
            # 1000*d/rate (mJ). The ratio of arithmetic means is monotonic
            # in d over [-1, 1], so testing the endpoints gives the extrema.
            endpoint_changes = {}
            for offset in (-1, 1):
                shifted = (at + 1000*offset/ar).mean() / (bt + 1000*offset/br).mean()
                endpoint_changes[offset] = float(100*(shifted-ratio))

            # With measured power = gain * true power, a common multiplicative
            # gain cancels. For differential gain alone, a measured ratio r>1
            # becomes <=1 only if gain_AKD/gain_CPU >= r. Equivalently,
            # CPU gain must be >= (1-1/r)*100 percent lower than AKD gain.
            result.append(dict(
                dataset=ds, architecture=arch, n_cpu=len(b), n_akd=len(a),
                total_change_pct=float(100*(ratio-1)),
                total_ci95_low_pct=lo, total_ci95_high_pct=hi,
                total_welch_df=df,
                incremental_change_pct=float(100*(inc_ratio-1)),
                incremental_ci95_low_pct=il, incremental_ci95_high_pct=ih,
                incremental_welch_df=idf,
                offset_minus_1W_change_pp=endpoint_changes[-1],
                offset_plus_1W_change_pp=endpoint_changes[1],
                max_abs_offset_change_pp=max(map(abs, endpoint_changes.values())),
                power_difference_W=float(values(b,'active_w').mean()-values(a,'active_w').mean()),
                gain_ratio_AKD_over_CPU_to_remove_increase=float(ratio),
                cpu_gain_lower_than_AKD_threshold_pct=float(100*(1-1/ratio)),
            ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    rows = analyze(args.root)
    destination = args.output or args.root / 'validation/energy_uncertainty.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['dataset']} {r['architecture']}: total {r['total_change_pct']:+.1f}% "
              f"(95% CI {r['total_ci95_low_pct']:.1f} to {r['total_ci95_high_pct']:.1f}%), "
              f"incremental {r['incremental_change_pct']:+.1f}% "
              f"(95% CI {r['incremental_ci95_low_pct']:.1f} to {r['incremental_ci95_high_pct']:.1f}%)")
    print(f"Maximum common-offset effect: {max(r['max_abs_offset_change_pp'] for r in rows):.3f} pp")
    print(f"Smallest differential-gain threshold: {min(r['cpu_gain_lower_than_AKD_threshold_pct'] for r in rows):.3f}%")
    print(f"Maximum mean active-power difference: {max(r['power_difference_W'] for r in rows):.3f} W")
    print(f"Saved {destination}")


if __name__ == '__main__':
    main()
