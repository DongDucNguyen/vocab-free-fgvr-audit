"""Collect the Pilot A fresh-VLM results (OpenRouter run of 06/12/2026) into one report.

Reads only local files; no network. Writes outputs/results/pilot_a_fresh_report.json and
outputs/results/pilot_a_fresh_tables.md.

Correction recorded here: run_local.py writes `data_provenance.source` (copied from the
manifest) and `limitations[0]` as "published outputs reused" for every run. For imported
runs those two strings are wrong; `vlm_source: imported_outputs` is right. run_local.py is
left unchanged so the code hash of the earlier replays stays valid; this report states the
correct source instead.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, deny_network  # noqa: E402

RUNS = [  # (dataset, result tag, vlm_runs folder, role)
    ('pets', 'fresh', 'outputs/vlm_runs/pets', 'chính: metadata do Qwen tự tạo (META_INFO_AUTO=True, đúng mã gốc)'),
    ('pets', 'fresh_meta_upstream', 'outputs/vlm_runs/pets/meta_upstream',
     'biến thể: metadata thủ công của upstream (pet/breed/zoologist)'),
    ('birds', 'fresh', 'outputs/vlm_runs/birds', 'chính: metadata do Qwen tự tạo, discovery sạch từ train'),
]
REPLAY = {'pets': 'outputs/results/pets/published/summary.json',
          'birds': 'outputs/results/birds/published_holdout/summary.json'}


def usage(folder):
    folder = ROOT / folder
    responses = read_json(folder / 'responses.json')
    meta_path = folder / 'meta_response.json'
    items = list(responses.values()) + ([read_json(meta_path)] if meta_path.exists() else [])
    u = [r.get('usage', {}) for r in items]
    return {'requests_saved': len(items), 'meta_request': meta_path.exists(),
            'prompt_tokens': sum(x.get('prompt_tokens', 0) for x in u),
            'completion_tokens': sum(x.get('completion_tokens', 0) for x in u),
            'cost_usd': sum(x.get('cost', 0) for x in u),
            'providers': sorted({str(r.get('provider')) for r in items}),
            'models': sorted({str(r.get('model')) for r in items}),
            'first_sent_unix': min(r['sent_at_unix'] for r in items),
            'last_sent_unix': max(r['sent_at_unix'] for r in items),
            'responses_sha256': sha256(folder / 'responses.json')}


def main():
    deny_network()
    audit_path = ROOT / 'outputs/audit/fresh_name_audit_v1_summary.json'
    audit = read_json(audit_path)['runs'] if audit_path.exists() else {}
    report = {'date': '2026-12-06', 'model': 'qwen/qwen2.5-vl-72b-instruct via OpenRouter',
              'correction': __doc__.split('Correction recorded here: ')[1].strip(), 'runs': {}}
    rows = []
    for dataset, tag, folder, role in RUNS:
        path = ROOT / f'outputs/results/{dataset}/{tag}/summary.json'
        if not path.exists():
            print(f'skip {dataset}/{tag}: not scored yet')
            continue
        s = read_json(path)
        meta = read_json(ROOT / folder / 'meta.json')
        replay = read_json(ROOT / REPLAY[dataset])
        entry = {
            'role': role, 'metadata': meta,
            'cACC': s['metrics']['cACC'], 'sACC': s['metrics']['sACC'], 'NMI': s['metrics']['NMI'], 'ARI': s['metrics']['ARI'],
            'reference_table1': s['reference_table1'], 'comparable_to_table1': s['comparable_to_table1'],
            'cACC_absolute_difference': s['cACC_absolute_difference'], 'within_1_5_points': s['within_1_5_points'],
            'cACC_minus_table1': s['metrics']['cACC']['mean'] - s['reference_table1']['cACC'],
            'published_replay': {'cACC': replay['metrics']['cACC']['mean'], 'sACC': replay['metrics']['sACC']['mean'],
                                 'comparable_to_table1': replay['comparable_to_table1']},
            'clip_gt_baseline': s['baseline'], 'candidate_names': s['candidate_names'], 'selected_names': s['selected_names'],
            'discovery_images': s['data_provenance']['discovery_images'], 'test_images': s['data_provenance']['test_images'],
            'vlm_names_source': 'fresh Qwen2.5-VL-72B responses via OpenRouter, imported with vlm_boundary',
            'summary_fields_not_applicable': ['data_provenance.source', 'limitations[0]'],
            'api_usage': usage(folder), 'name_audit': audit.get(f'{dataset}/{tag}'),
            'summary_sha256': sha256(path)}
        report['runs'][f'{dataset}/{tag}'] = entry
        a = entry['name_audit']
        strict = f"{a['strict_correct_percent']:.1f}%" if a else '—'
        rows.append(f"| {dataset.capitalize()} `{tag}` | {meta['category_singular']} / {meta['unit_singular']} / {meta['expert_name']} | "
                    f"{s['metrics']['cACC']['mean']:.2f} ± {s['metrics']['cACC']['std_sample']:.2f} | "
                    f"{s['metrics']['sACC']['mean']:.2f} ± {s['metrics']['sACC']['std_sample']:.2f} | "
                    f"{s['reference_table1']['cACC']} / {s['reference_table1']['sACC']} | "
                    f"{entry['cACC_minus_table1']:+.2f} | {'đạt' if s['within_1_5_points'] else 'không đạt'} | "
                    f"{strict} | "
                    f"{entry['api_usage']['cost_usd']:.4f} |")
    total = sum(r['api_usage']['cost_usd'] for r in report['runs'].values())
    report['total_cost_usd'] = total
    write_json(ROOT / 'outputs/results/pilot_a_fresh_report.json', report)
    md = ['| Lượt | Metadata (loại / đơn vị / chuyên gia) | cACC | sACC | Table 1 (cACC / sACC) | cACC − Table 1 | ±1,5 | Tên đúng (nghiêm) | Chi phí (USD) |',
          '|---|---|---:|---:|---:|---:|---|---:|---:|'] + rows + ['', f'Tổng chi phí API: {total:.4f} USD.']
    (ROOT / 'outputs/results/pilot_a_fresh_tables.md').write_text('\n'.join(md), encoding='utf8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
