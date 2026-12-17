"""Tables, figures and the verdict of the v6 study (17/12/2026).

Reads outputs/study/scores_B16.json and scores_L14.json (scripts/study_score.py) and configs/pilot_c_v6.json.
Writes outputs/study/report.json, outputs/study/tables.md and paper/figures/fig_v6_*.{pdf,png}.
Gains are cACC of a method minus cACC of FiNDR v1 on the same cell (mean over seeds).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

OUT = ROOT / 'outputs/study'
METHODS = ['v3', 'v4', 'v5', 'v6', 'v6_nomerge', 'v6_guard', 'kmeans']
LABEL = {'v3': 'v3 (merge+norm)', 'v4': 'v4 (anchor 0.5)', 'v5': 'v5 (anchor 0.7)', 'v6': 'v6 (TransCLIP, pre-reg.)',
         'v6_nomerge': 'v6 w/o merge', 'v6_guard': 'v6 + size guard (post hoc)', 'kmeans': 'k-means (no names)'}
GROUPS = [('v6_conf', 'Fresh confirmation of v6 (primary)'), ('dev_c', 'Pilot C development'), ('v4_conf', 'v4 confirmation'),
          ('v4x', 'v4 second confirmation'), ('v5_conf', 'v5 confirmation'), ('lmm_repeat', 'New LMM runs (Aircraft, Food, Dogs)'),
          ('balanced', 'Table-1 setting (3 images/class)')]
SHORT = {'v6_conf': 'v6 confirm.', 'dev_c': 'development', 'v4_conf': 'v4 confirm.', 'v4x': 'v4 confirm. 2',
         'v5_conf': 'v5 confirm.', 'lmm_repeat': 'LMM re-runs', 'balanced': 'FiNDR setting (3/class)'}


def gain(cell, m, metric='cACC'):
    a, b = cell['methods'].get(m, {}).get(metric), cell['methods']['v1'].get(metric)
    return None if a is None or b is None else a['mean'] - b['mean']


def worst_seed(cell, m):
    return min(np.array(cell['methods'][m]['cACC']['runs']) - np.array(cell['methods']['v1']['cACC']['runs']))


def fill_guard(scores):
    """v6_guard equals v6 wherever no merge group exceeds the guard (scored explicitly where it differs)."""
    for c in scores.values():
        c['methods'].setdefault('v6_guard', c['methods']['v6'])
    return scores


def summary(cells, methods=METHODS, metric='cACC'):
    out = {}
    for m in methods:
        g = [gain(c, m, metric) for c in cells.values() if gain(c, m, metric) is not None]
        if g:
            out[m] = {'n': len(g), 'mean': float(np.mean(g)), 'min': float(np.min(g)), 'negative': int(sum(x < 0 for x in g))}
    return out


def fmt(x):
    return '—' if x is None else f'{x:+.2f}'


def main():
    protocol = json.loads((ROOT / 'configs/pilot_c_v6.json').read_text(encoding='utf8'))
    B = fill_guard(json.loads((OUT / 'scores_B16.json').read_text()))
    L = fill_guard(json.loads((OUT / 'scores_L14.json').read_text())) if (OUT / 'scores_L14.json').exists() else {}
    rep, md = {}, ['# v6 study: every scored cell, every post-hoc method', '',
                   'Gain = cACC(method) − cACC(FiNDR v1), same names, same cell, mean over seeds (B/16: 10, L/14: 3).', '']
    # primary endpoint
    prim = {c: B[c] for c in protocol['primary_cells']}
    gains = {c: gain(prim[c], 'v6') for c in prim}
    ep = protocol['endpoint']
    passed = all(g >= ep['every_primary_cell_gain_min'] for g in gains.values()) and np.mean(list(gains.values())) >= ep['mean_primary_gain_min']
    rep['primary'] = {'gains': gains, 'mean': float(np.mean(list(gains.values()))), 'passed': bool(passed),
                      'worst_seed': {c: float(worst_seed(prim[c], 'v6')) for c in prim}}
    md += ['## 1. Pre-registered endpoint (fresh: Viet Medi set 2, DTD)', '',
           f"Rule: every cell ≥ {ep['every_primary_cell_gain_min']:+.1f} and mean ≥ {ep['mean_primary_gain_min']:+.1f}. "
           f"**{'PASSED' if passed else 'FAILED'}**: mean {rep['primary']['mean']:+.2f}.", '',
           '| Cell | v1 cACC | ' + ' | '.join(LABEL[m] for m in METHODS if m != 'v6_guard') + ' | v6 worst seed |',
           '|---|---|' + '---|' * (len(METHODS) - 1) + '---|']
    for c, cell in prim.items():
        md.append(f"| {c} | {cell['methods']['v1']['cACC']['mean']:.2f} | " +
                  ' | '.join(fmt(gain(cell, m)) for m in METHODS if m != 'v6_guard') + f" | {worst_seed(cell, 'v6'):+.2f} |")
    # all cells by group
    rep['groups'] = {}
    md += ['', '## 2. All cells by group (B/16): mean gain [min] (cells < 0)', '',
           '| Group | n | ' + ' | '.join(LABEL[m] for m in METHODS) + ' |', '|---|---|' + '---|' * len(METHODS)]
    for gid, gname in GROUPS + [('all', 'All cells')]:
        cells = {k: v for k, v in B.items() if gid == 'all' or v['group'] == gid}
        if not cells:
            continue
        s = summary(cells)
        rep['groups'][gid] = s
        md.append(f'| {gname} | {len(cells)} | ' + ' | '.join(
            f"{s[m]['mean']:+.2f} [{s[m]['min']:+.2f}] ({s[m]['negative']})" if m in s else '—' for m in METHODS) + ' |')
    # every cell
    md += ['', '## 3. Every cell (B/16)', '', '| Cell | group | merge call | v1 cACC | ' + ' | '.join(METHODS) + ' |',
           '|---|---|---|---|' + '---|' * len(METHODS)]
    for k, c in B.items():
        md.append(f"| {k} | {c['group']} | {'yes' if c['merge_available'] else 'no'} | {c['methods']['v1']['cACC']['mean']:.2f} | "
                  + ' | '.join(fmt(gain(c, m)) for m in METHODS) + ' |')
    # LMM variance
    md += ['', '## 4. LMM variance: same discovery images, independent naming runs (v6 gain)', '',
           '| Dataset / scenario | run 1 | run 2 | run 3 |', '|---|---|---|---|']
    rep['lmm_runs'] = {}
    for d, runs in [('aircraft', ['aircraft', 'aircraft_r2', 'aircraft_r3']), ('food', ['food', 'food_r2', 'food_r3']),
                    ('dogs', ['dogs', 'dogs_r2', 'dogs_r3'])]:
        for s in ['longtail', 'longtail_missing20']:
            g = [gain(B[f'{r}/{s}'], 'v6') if f'{r}/{s}' in B else None for r in runs]
            rep['lmm_runs'][f'{d}/{s}'] = g
            md.append(f'| {d}/{s} | ' + ' | '.join(fmt(x) for x in g) + ' |')
    # other metrics
    md += ['', '## 5. sACC and NMI (all cells, B/16): mean gain [min] (cells < 0)', '', '| Metric | ' +
           ' | '.join(LABEL[m] for m in METHODS if m != 'kmeans') + ' |', '|---|' + '---|' * (len(METHODS) - 1)]
    rep['other_metrics'] = {}
    for metric in ['sACC', 'NMI']:
        s = summary(B, [m for m in METHODS if m != 'kmeans'], metric)
        rep['other_metrics'][metric] = s
        md.append(f'| {metric} | ' + ' | '.join(f"{s[m]['mean']:+.2f} [{s[m]['min']:+.2f}] ({s[m]['negative']})" for m in s) + ' |')
    # backbone
    if L:
        common = {k: L[k] for k in L if k in B}
        s = summary(common)
        rep['L14'] = {'cells': len(common), 'summary': s}
        md += ['', f'## 6. Backbone ablation: CLIP ViT-L/14 as the prototype encoder ({len(common)} cells, 3 seeds)', '',
               '| | ' + ' | '.join(LABEL[m] for m in METHODS) + ' |', '|---|' + '---|' * len(METHODS),
               '| L/14 | ' + ' | '.join(f"{s[m]['mean']:+.2f} [{s[m]['min']:+.2f}] ({s[m]['negative']})" for m in METHODS if m in s) + ' |']
        md.append('| L/14 v1 cACC − B/16 v1 cACC (mean) | ' + f"{np.mean([common[k]['methods']['v1']['cACC']['mean'] - B[k]['methods']['v1']['cACC']['mean'] for k in common]):+.2f} |")
    # diagnostic
    km = np.array([gain(c, 'kmeans') - gain(c, 'v3') for c in B.values()])
    v4 = np.array([gain(c, 'v4') - gain(c, 'v3') for c in B.values()])
    v6 = np.array([gain(c, 'v6') - gain(c, 'v3') for c in B.values()])
    v5 = np.array([gain(c, 'v5') - gain(c, 'v3') for c in B.values()])
    rep['diagnostic'] = {'n': len(km), 'r_kmeans_v4': float(np.corrcoef(km, v4)[0, 1]), 'r_kmeans_v5': float(np.corrcoef(km, v5)[0, 1]),
                         'r_kmeans_v6': float(np.corrcoef(km, v6)[0, 1])}
    md += ['', '## 7. Why unbounded transduction fails: does the refinement gain follow how well image clusters fit the classes?', '',
           f"Pearson r over {len(km)} cells between (k-means − v3) and (method − v3): v4 {rep['diagnostic']['r_kmeans_v4']:.2f}, "
           f"v5 {rep['diagnostic']['r_kmeans_v5']:.2f}, v6 {rep['diagnostic']['r_kmeans_v6']:.2f}."]
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1))
    (OUT / 'tables.md').write_text('\n'.join(md) + '\n', encoding='utf8')
    figures(B)
    print('\n'.join(md))


def figures(B):
    # Slide/report version (13 in wide) and a compact paper version (two-column figure*, 7 in wide).
    draw(B, figsize=(13, 4.2), fs=7, stem='fig_v6_cells', targets=['paper/figures', 'chung_khao/figures'])
    draw(B, figsize=(7.2, 3.3), fs=6.5, stem='fig_v6_cells_paper', targets=['paper/figures'], compact=True)


def draw(B, figsize, fs, stem, targets, compact=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order = [g for g, _ in GROUPS]
    names = sorted(B, key=lambda k: (order.index(B[k]['group']), k))
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(names))
    w = 0.27
    for off, m, col in [(-w, 'v4', '#9e9e9e'), (0, 'v5', '#7fa7d6'), (w, 'v6', '#1f4e9c')]:
        ax.bar(x + off, [max(gain(B[k], m), -6) for k in names], w, color=col, label=LABEL[m])
    ax.plot(x, [gain(B[k], 'v6_nomerge') for k in names], 'o', ms=2.5 if compact else 3, color='#e08a00',
            label=LABEL['v6_nomerge'])
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(x, [k.replace('/longtail_missing20', '/m20').replace('/longtail', '/LT').replace('balanced_', 'b3_')
                      .replace('balanced3', 'b3').replace('_published', '_pub').replace('_fresh_run', '_r') for k in names], rotation=90, fontsize=fs - (1 if compact else 0))
    ax.set_xlim(-0.8, len(names) - 0.2)
    ax.set_ylabel('cACC gain over FiNDR v1 (pp)', fontsize=fs + 1)
    ax.tick_params(axis='y', labelsize=fs)
    ax.set_ylim(-6, 11.5)
    for i, k in enumerate(names):
        if gain(B[k], 'v6') < -6:
            ax.annotate(f"v3-v6: {gain(B[k], 'v6'):.0f} (LLM merge)", (i, -5.6), xytext=(i - (13 if compact else 9), -4.6),
                        fontsize=fs, color='#b00020', arrowprops=dict(arrowstyle='->', color='#b00020', lw=0.6))
    prev = None
    for i, k in enumerate(names):
        if B[k]['group'] != prev:
            ax.axvline(i - 0.5, color='#cccccc', lw=0.6)
            label = SHORT[B[k]['group']]
            if compact:
                label = label.replace(' (3/class)', '').replace('confirm.', 'conf.')
            ax.text(i - 0.4, 11.2, label, fontsize=fs, va='top')
            prev = B[k]['group']
    ax.legend(fontsize=fs + 1, loc='upper center', bbox_to_anchor=(0.5, -0.5 if compact else -0.4), ncol=4, frameon=False)
    fig.tight_layout()
    for t in targets:
        target = ROOT / t
        target.mkdir(parents=True, exist_ok=True)
        fig.savefig(target / f'{stem}.pdf', bbox_inches='tight')
        fig.savefig(target / f'{stem}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
