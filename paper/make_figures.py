"""Figures for the ICCV draft (16/12/2026). Reads only local result files; writes paper/figures/*.pdf|png.

matplotlib lives in paper/.figlib (installed with --target so the locked .venv stays unchanged).
Colors: reference categorical slots 1-3 (validated all-pairs, light surface) and one sequential blue ramp.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'paper/.figlib'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / 'paper/figures'
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SEQ = ['#a8cdf5', '#5a9de8', '#1a5fae']          # light -> dark, one hue (ordinal settings)
TEXT, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'figure.dpi': 200})


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf8'))


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', dpi=250)
    plt.close(fig)
    print('wrote', name)


def fig_settings():
    """FiNDR v1 cACC: balanced 3/class vs long-tail vs long-tail with 20% classes missing."""
    v4, v4x = read('outputs/pilot_c_v4/report.json'), read('outputs/pilot_v4x/report.json')['cells']
    rows = [  # dataset, balanced, longtail, missing20
        ('Pets', 79.34, v4['dev']['pets/longtail']['v1']['cACC'], v4['dev']['pets/longtail_missing20']['v1']['cACC']),
        ('Birds', 58.08, v4['dev']['birds/longtail']['v1']['cACC'], v4['dev']['birds/longtail_missing20']['v1']['cACC']),
        ('Dogs', v4x['dogs/b3_fresh']['v1']['cACC'], v4x['dogs/longtail']['v1']['cACC'], v4x['dogs/longtail_missing20']['v1']['cACC']),
        ('Cars', v4x['cars/b3_published']['v1']['cACC'], v4x['cars/longtail']['v1']['cACC'], v4x['cars/longtail_missing20']['v1']['cACC']),
        ('Flowers', 80.51, v4['fresh']['flowers/longtail']['v1']['cACC'], v4['fresh']['flowers/longtail_missing20']['v1']['cACC']),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    for i, (name, b, lt, m) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.axhline(y, color=GRID, lw=0.6, zorder=1)
        for x, dy, c, lab in [(b, 0.14, SEQ[0], 'balanced (3/class)'), (lt, 0, SEQ[1], 'long-tail'), (m, -0.14, SEQ[2], 'long-tail, 20% classes missing')]:
            ax.scatter(x, y + dy, s=30, color=c, edgecolor='white', linewidth=1.2, zorder=3, label=lab if i == 0 else None)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlabel('FiNDR cACC (%)')
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, 1.32), ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
    save(fig, 'fig_settings')
    return rows


def fig_metric_gap():
    """CLIP (true names) minus FiNDR under four name metrics, Flowers (v3_label) and Cars (v3); 95% bootstrap CI."""
    d = read('outputs/pilot_b/v3/rescore.json')['datasets']
    metrics = [('sACC', 'single-name\nsACC'), ('sACC_multi', 'multi-name\nsACC'), ('name_accept', 'exact-name\nacceptance'),
               ('hierarchical', 'hierarchical\nscore')]
    lists = {'flowers': 'v3_label', 'cars': 'v3'}
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    width = 0.36
    for j, (dataset, color, label) in enumerate([('flowers', BLUE, 'Flowers-102'), ('cars', ORANGE, 'Stanford Cars')]):
        for i, (key, _) in enumerate(metrics):
            k = key if key == 'sACC' else f'{key}@{lists[dataset]}'
            x = d[dataset]['differences'][f'CLIP - FiNDR | {k}']
            pos = i + (j - 0.5) * width
            ax.bar(pos, x['mean'], width=width - 0.04, color=color, label=label if i == 0 else None, zorder=2)
            ax.errorbar(pos, x['mean'], yerr=[[x['mean'] - x['ci95'][0]], [x['ci95'][1] - x['mean']]],
                        color=TEXT, lw=0.8, capsize=1.5, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics], fontsize=6.5)
    ax.set_ylabel('CLIP − FiNDR (points)')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=6.5)
    save(fig, 'fig_metric_gap')


def fig_v4_cells():
    """Gain over FiNDR v1 on the eight fresh confirmation cells: refinement only, and full v4 (merge + refinement)."""
    v4, v4x = read('outputs/pilot_c_v4/report.json')['fresh'], read('outputs/pilot_v4x/report.json')['cells']
    cells = [('Flowers LT', v4['flowers/longtail']), ('Flowers LT-m20', v4['flowers/longtail_missing20']),
             ('Pl@ntNet LT', v4['plantnet2/longtail']), ('Pl@ntNet LT-m20', v4['plantnet2/longtail_missing20']),
             ('Cars LT', v4x['cars/longtail']), ('Cars LT-m20', v4x['cars/longtail_missing20']),
             ('Dogs LT', v4x['dogs/longtail']), ('Dogs LT-m20', v4x['dogs/longtail_missing20'])]
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    h = 0.36
    for i, (name, c) in enumerate(cells):
        y = len(cells) - 1 - i
        for j, (variant, color, label) in enumerate([('refine_nomerge', AQUA, 'refinement only'), ('v4', BLUE, 'v4 (merge + refinement)')]):
            ax.barh(y + (0.5 - j) * h, c[variant]['gain_cACC'], height=h - 0.04, color=color, label=label if i == 0 else None, zorder=2)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axvline(3, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.text(3.1, len(cells) - 0.45, '+3 criterion', color=MUTED, fontsize=6)
    ax.axhline(3.5, color=GRID, lw=0.8)
    ax.text(-3.9, 3.56, 'protocol 1', fontsize=6, color=MUTED, ha='left', va='bottom')
    ax.text(-3.9, 3.44, 'protocol 2', fontsize=6, color=MUTED, ha='left', va='top')
    ax.set_yticks(range(len(cells)), [c[0] for c in cells][::-1])
    ax.set_xlabel('cACC gain over FiNDR (points)')
    ax.set_xlim(-4, 9)
    ax.set_ylim(-0.6, len(cells) - 0.3)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=6.5, bbox_to_anchor=(1.0, 0.02))
    save(fig, 'fig_v4_cells')


def fig_repeats():
    """cACC of three complete re-runs of the naming step vs Table 1 (band = +/-1.5)."""
    rep = read('outputs/results/vlm_repeats_report.json')
    meta_up = read('outputs/results/pets/fresh_meta_upstream/summary.json')['metrics']['cACC']['mean']
    fig, ax = plt.subplots(figsize=(3.3, 1.35))
    for y, (dataset, table1, label) in enumerate([('pets', 86.5, 'Pets'), ('birds', 58.8, 'Birds')]):
        ax.axvspan(table1 - 1.5, table1 + 1.5, ymin=(y + 0.15) / 2, ymax=(y + 0.85) / 2, color=GRID, zorder=0)
        ax.plot([table1, table1], [y - 0.35, y + 0.35], color=MUTED, lw=0.8, zorder=1)
        xs = [r['cACC'] for r in rep[dataset]['runs']]
        ax.scatter(xs, [y] * len(xs), s=30, color=BLUE, edgecolor='white', linewidth=1.2, zorder=3,
                   label='re-run, auto metadata' if y == 0 else None)
        if dataset == 'pets':
            ax.scatter([meta_up], [y], s=30, marker='D', color=ORANGE, edgecolor='white', linewidth=1.0, zorder=3,
                       label='upstream manual metadata')
    ax.set_yticks([0, 1], ['Pets', 'Birds'])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel('FiNDR cACC (%); gray band = Table 1 ± 1.5')
    ax.set_xscale('linear')
    ax.set_xlim(55, 90)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='center', bbox_to_anchor=(0.45, 0.5), fontsize=6)
    save(fig, 'fig_repeats')


def fig_v5_cells():
    """Gain of v4 (anchor 0.5) and v5 (anchor 0.7) over FiNDR v1 on every confirmation cell (17/12/2026)."""
    r = read('outputs/pilot_c_v5/report.json')
    get = lambda kind, key: r[kind][key]
    groups = [('v4 confirmation 1 (v5: dev)', [('Flowers LT', get('seen', 'v4fresh/flowers/longtail')), ('Flowers LT-m20', get('seen', 'v4fresh/flowers/longtail_missing20')),
                                              ('Pl@ntNet LT', get('seen', 'v4fresh/plantnet2/longtail')), ('Pl@ntNet LT-m20', get('seen', 'v4fresh/plantnet2/longtail_missing20'))]),
              ('v4 confirmation 2 (v5: dev)', [('Cars LT', get('seen', 'v4x/cars/longtail')), ('Cars LT-m20', get('seen', 'v4x/cars/longtail_missing20')),
                                              ('Dogs LT', get('seen', 'v4x/dogs/longtail')), ('Dogs LT-m20', get('seen', 'v4x/dogs/longtail_missing20'))]),
              ('v5 confirmation (Dogs: new names only)', [('Aircraft LT', get('fresh', 'aircraft/longtail')), ('Aircraft LT-m20', get('fresh', 'aircraft/longtail_missing20')),
                                              ('Food-101 LT', get('fresh', 'food/longtail')), ('Food-101 LT-m20', get('fresh', 'food/longtail_missing20')),
                                              ('Dogs LT, new names', get('stress', 'dogs_r2/longtail')), ('Dogs LT-m20, new names', get('stress', 'dogs_r2/longtail_missing20'))])]
    ys, labels, y = [], [], 0.0
    fig, ax = plt.subplots(figsize=(3.4, 3.9))
    h = 0.38
    for gi, (g, cells) in enumerate(groups):
        ax.text(-3.9, y, g, fontsize=6, color=MUTED, ha='left', va='center', style='italic')
        if gi:
            ax.axhline(y + 0.55, color=GRID, lw=0.8)
        y -= 0.9
        for name, c in cells:
            for j, (key, color, label) in enumerate([('gain_v4', '#b5b5b5', 'v4 (anchor 0.5)'), ('gain_v5', BLUE, 'v5 (anchor 0.7)')]):
                ax.barh(y + (0.5 - j) * h, c[key], height=h - 0.04, color=color, label=label if not ys else None, zorder=2)
            ys.append(y); labels.append(name)
            y -= 1
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(ys, labels)
    ax.set_xlabel('cACC gain over FiNDR (points)')
    ax.set_xlim(-4, 9)
    ax.set_ylim(y + 0.4, 0.5)
    ax.grid(axis='x', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=6.5, bbox_to_anchor=(1.0, 0.0))
    save(fig, 'fig_v5_cells')


if __name__ == '__main__':
    fig_settings()
    fig_metric_gap()
    fig_v4_cells()
    fig_v5_cells()
    fig_repeats()
