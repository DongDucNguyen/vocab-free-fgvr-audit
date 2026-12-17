"""29/11/2026: summarise the three reviewed sheets (outputs/review/reviewed/) and the agreement
between the reviewers and the AI-made lists/labels.

  flowers  verdict counts by priority, field, wiki_status; image-based ('[THEO ẢNH]') verdicts
  cars     verdict counts by priority; classes changed
  audit    agreement with the AI category per stratum (Wilson 95% CI) and the stratum-weighted
           estimate for the full Pets (111) / Birds (600) published-name audit; corrected
           correct-name rate when the reviewer says the photo, not the prediction, is mislabelled

Outputs: outputs/review/reviewed/agreement.json, agreement.md. No network, no API.
"""
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import write_json  # noqa: E402
from pilot_b.review_v3 import FLOWERS_CSV, CARS_CSV, REVIEWED, IMAGE_TAG, read_rows  # noqa: E402

AUDIT_CSV = REVIEWED / 'name_audit_sample_reviewed.csv'
CORRECT = {'dung', 'dong_nghia'}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def flowers():
    rows = read_rows(FLOWERS_CSV)
    out = {'rows': len(rows), 'reviewers': dict(Counter(r['reviewer'] for r in rows)),
           'by_priority': {}, 'by_field': {}, 'by_wiki_status': {}, 'image_based': {}}
    for key, name in [('priority', 'by_priority'), ('field', 'by_field'), ('wiki_status', 'by_wiki_status')]:
        g = defaultdict(Counter)
        for r in rows:
            g[r[key]][r['reviewer_verdict']] += 1
        out[name] = {k: dict(v) for k, v in sorted(g.items())}
    img = [r for r in rows if r['reviewer_note'].startswith(IMAGE_TAG)]
    out['image_based'] = {'rows': len(img), 'verdicts': dict(Counter(r['reviewer_verdict'] for r in img)),
                          'classes': sorted({r['class'] for r in img})}
    kept = sum(r['reviewer_verdict'] == 'dung' for r in rows)
    out['kept_unchanged'] = {'n': kept, 'percent': 100 * kept / len(rows), 'ci95': wilson(kept, len(rows))}
    out['pending'] = [{'class': r['class'], 'field': r['field'], 'name': r['name']} for r in rows if r['reviewer_verdict'] == 'khong_chac']
    return out


def cars():
    rows = read_rows(CARS_CSV)
    out = {'rows': len(rows), 'reviewers': dict(Counter(r['reviewer'] or '(chưa duyệt)' for r in rows)), 'by_priority': {}}
    for p in sorted({r['priority'] for r in rows}):
        sel = [r for r in rows if r['priority'] == p]
        rev = [r for r in sel if r['reviewer_verdict']]
        bad = sum(r['reviewer_verdict'] == 'sai' for r in rev)
        out['by_priority'][p] = {'classes': len(sel), 'reviewed': len(rev), 'dung': len(rev) - bad, 'sai': bad,
                                 'error_percent': 100 * bad / len(rev) if rev else None, 'ci95': wilson(bad, len(rev)),
                                 'expected_errors_unreviewed': (bad / len(rev)) * (len(sel) - len(rev)) if rev else None}
    out['changed'] = [{'class': r['class'], 'edit': r['reviewer_correct_name']} for r in rows if r['reviewer_verdict'] == 'sai']
    return out


def audit():
    rows = read_rows(AUDIT_CSV)
    out = {'rows': len(rows), 'reviewers': dict(Counter(r['reviewer'] for r in rows)), 'datasets': {}}
    for ds in ['pets', 'birds']:
        sel = [r for r in rows if r['dataset'] == ds]
        strata = defaultdict(list)
        for r in sel:
            strata[r['ai_category']].append(r)
        info, total = {'strata': {}}, 0
        est_agree = est_gt_noise = est_unsure = est_correct_ai = 0.0
        for cat, items in sorted(strata.items()):
            size = int(items[0]['stratum_size'])
            n = len(items)
            c = Counter(r['reviewer_verdict'] for r in items)
            info['strata'][cat] = {'stratum_size': size, 'sampled': n, 'verdicts': dict(c),
                                   'agree_percent': 100 * c['dung'] / n, 'agree_ci95': wilson(c['dung'], n)}
            w = size / n
            total += size
            est_agree += w * c['dung']
            est_unsure += w * c['khong_chac']
            # 'sai' on an AI 'sai' row = the reviewer says the prediction matches the photo (GT label noise)
            if cat == 'sai':
                est_gt_noise += w * c['sai']
            if cat in CORRECT:
                est_correct_ai += size
        info['images'] = total
        info['weighted_agree_percent'] = 100 * est_agree / total
        info['weighted_unsure_percent'] = 100 * est_unsure / total
        info['ai_correct_or_synonym_percent'] = 100 * est_correct_ai / total
        info['reviewed_correct_or_synonym_percent'] = 100 * (est_correct_ai + est_gt_noise) / total
        info['estimated_gt_noise_images'] = est_gt_noise
        info['unweighted_agree'] = {'n': sum(r['reviewer_verdict'] == 'dung' for r in sel), 'of': len(sel)}
        info['disagreements'] = [{k: r[k] for k in ('image_path', 'ground_truth', 'prediction', 'ai_category', 'reviewer_verdict', 'reviewer_correct_name')}
                                 for r in sel if r['reviewer_verdict'] != 'dung']
        out['datasets'][ds] = info
    return out


def markdown(res):
    f, c, a = res['flowers'], res['cars'], res['audit']
    pct = lambda x: f'{x:.1f}'
    ci = lambda x: f'[{x[0]:.1f}; {x[1]:.1f}]' if x[0] is not None else '—'
    md = ['# Kết quả duyệt và mức đồng ý với AI (29/11/2026)', '',
          '## Người duyệt', '',
          '| File | Người duyệt ghi trong file | Số dòng đã duyệt |', '|---|---|---:|',
          f'| Hoa | {", ".join(f["reviewers"])} | {f["rows"]}/{f["rows"]} |',
          f'| Xe | {", ".join(k for k in c["reviewers"] if k != "(chưa duyệt)")} | {sum(v["reviewed"] for v in c["by_priority"].values())}/{c["rows"]} |',
          f'| Kiểm toán tên | {", ".join(a["reviewers"])} | {a["rows"]}/{a["rows"]} |', '',
          '## Hoa: phán quyết theo nhóm ưu tiên', '', '| Ưu tiên | dung | chuyen | sai | khong_chac |', '|---|---:|---:|---:|---:|']
    for p, v in f['by_priority'].items():
        md.append(f'| {p} | {v.get("dung", 0)} | {v.get("chuyen", 0)} | {v.get("sai", 0)} | {v.get("khong_chac", 0)} |')
    md += ['', f'Giữ nguyên {f["kept_unchanged"]["n"]}/{f["rows"]} tên ({pct(f["kept_unchanged"]["percent"])}%, KTC {ci(f["kept_unchanged"]["ci95"])}).',
           f'Phán quyết dựa trên ảnh ([THEO ẢNH]): {f["image_based"]["rows"]} dòng, {len(f["image_based"]["classes"])} lớp: {", ".join(f["image_based"]["classes"])}.', '',
           '| wiki_status | dung | chuyen | sai | khong_chac |', '|---|---:|---:|---:|---:|']
    for k, v in f['by_wiki_status'].items():
        md.append(f'| {k} | {v.get("dung", 0)} | {v.get("chuyen", 0)} | {v.get("sai", 0)} | {v.get("khong_chac", 0)} |')
    md += ['', '## Xe', '', '| Ưu tiên | Số lớp | Đã duyệt | Sai | Tỷ lệ sai (KTC 95%) | Số lỗi ước tính trong phần chưa duyệt |', '|---|---:|---:|---:|---:|---:|']
    for p, v in c['by_priority'].items():
        md.append(f'| {p} | {v["classes"]} | {v["reviewed"]} | {v["sai"]} | {pct(v["error_percent"])}% {ci(v["ci95"])} | {v["expected_errors_unreviewed"]:.1f} |')
    md += ['', '## Kiểm toán tên (mẫu phân tầng)', '']
    for ds, v in a['datasets'].items():
        md += [f'### {ds.capitalize()} ({v["images"]} ảnh)', '', '| Nhãn AI | Cỡ tầng | Mẫu | Người duyệt đồng ý | KTC 95% | Khác |', '|---|---:|---:|---:|---:|---|']
        for cat, s in v['strata'].items():
            other = ', '.join(f'{k}: {n}' for k, n in s['verdicts'].items() if k != 'dung') or '—'
            md.append(f'| {cat} | {s["stratum_size"]} | {s["sampled"]} | {pct(s["agree_percent"])}% | {ci(s["agree_ci95"])} | {other} |')
        md += ['', f'- Đồng ý có trọng số theo tầng: **{pct(v["weighted_agree_percent"])}%**; chưa chắc: {pct(v["weighted_unsure_percent"])}%.',
               f'- Tỷ lệ tên đúng hoặc đồng nghĩa: AI {pct(v["ai_correct_or_synonym_percent"])}%, sau duyệt (tính cả ảnh bị gán nhầm nhãn GT) {pct(v["reviewed_correct_or_synonym_percent"])}% (ước tính {v["estimated_gt_noise_images"]:.1f} ảnh nhiễu nhãn).', '']
    return '\n'.join(md) + '\n'


def main():
    res = {'flowers': flowers(), 'cars': cars(), 'audit': audit(), 'api_calls': 0}
    write_json(REVIEWED / 'agreement.json', res)
    text = markdown(res)
    (REVIEWED / 'agreement.md').write_text(text, encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
