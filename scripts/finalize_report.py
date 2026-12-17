"""Validate completed artifacts and write a factual Pilot A handoff report."""
import csv
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pilot_a.common import read_json, write_json, sha256, published_path, top1, deny_network
from pilot_a.run_local import validate_manifest


def verify_features(dataset, signature, manifest):
    import torch
    directory = ROOT / f'outputs/features/{dataset}/{signature}'
    expected = {'discovery_L14.pt': [len(manifest['discovery']), 768],
                'test_B16.pt': [len(manifest['test']), 512]}
    expected.update({f'discovery_B16_views_seed{i}.pt': [len(manifest['discovery']), 11, 512] for i in range(1, 11)})
    checks = {}
    for filename, shape in expected.items():
        path = directory / filename
        tensor = torch.load(path, map_location='cpu', weights_only=True)
        if list(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError(f'Invalid feature tensor: {path}')
        checks[filename] = {'shape': shape, 'sha256': sha256(path)}
    return checks


def name_audit(dataset, manifest):
    records = read_json(published_path(dataset))
    norm = lambda x: re.sub(r'[^a-z0-9]', '', x.lower())
    rows = []
    for row in manifest['discovery']:
        pred = top1(records[row['key']])
        gt = manifest['class_names'][row['label']]
        exact = pred is not None and norm(pred) == norm(gt)
        rows.append({'image_key': row['key'], 'ground_truth': gt, 'prediction': pred,
                     'automatic_status': 'exact_normalized_match' if exact else 'needs_semantic_review',
                     'human_category': 'pending', 'evidence': ''})
    path = ROOT / f'outputs/audit/{dataset}_published_name_review.csv'
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n = sum(r['automatic_status'] == 'exact_normalized_match' for r in rows)
    return {'images': len(rows), 'exact_normalized_matches': n, 'needs_semantic_review': len(rows)-n,
            'note': 'Mismatches are not automatically wrong; synonyms and generic names need separate review.'}


def main():
    deny_network()
    import torch
    torch.set_num_threads(4)
    pets = read_json(ROOT / 'outputs/results/pets/published/summary.json')
    birds = read_json(ROOT / 'outputs/results/birds/published_holdout/summary.json')
    clean = read_json(ROOT / 'outputs/audit/birds_precomputed.json')
    parity = read_json(ROOT / 'outputs/audit/reference_parity.json')
    code_hash = sha256(ROOT / 'pilot_a/run_local.py')
    checks = {}
    for dataset, report, filename, key in [('pets', pets, 'pets.json', 'pets_replay'),
                                           ('birds', birds, 'birds_published_holdout.json', 'birds_diagnostic'),
                                           ('birds', clean, 'birds.json', 'birds_clean')]:
        path = ROOT / 'outputs/manifests' / filename
        manifest = read_json(path)
        validate_manifest(manifest)
        if report['code_sha256'] != code_hash or report['manifest_sha256'] != sha256(path):
            raise ValueError(f'Stale run: {key}')
        checks[key] = verify_features(dataset, report['features_signature'], manifest)
    if not birds['comparable_to_table1'] is False or birds['within_1_5_points'] is not None:
        raise ValueError('Birds diagnostic must not claim benchmark reproduction')
    if parity['test_prediction_agreement'] != 1 or parity['classifier_max_abs_difference'] != 0:
        raise ValueError('Reference parity not exact')
    names = {d: name_audit(d, read_json(ROOT / 'outputs/manifests' / f)) for d, f in
             [('pets', 'pets.json'), ('birds', 'birds_published_holdout.json')]}
    plans = {d: read_json(ROOT / f'outputs/vlm_pending/{d}/plan.json') for d in ['birds', 'pets']}
    if any(x['api_calls_made'] != 0 for x in plans.values()):
        raise ValueError('Unexpected API state')
    status = {'status': 'local_preparation_and_published_replay_complete_vlm_deferred',
              'fresh_end_to_end_pilot_complete': False, 'api_calls_made': 0,
              'feature_artifacts_verified': sum(len(v) for v in checks.values()),
              'feature_checks': checks, 'name_audit': names,
              'planned_vlm_requests_before_retries': sum(p['meta_calls']+p['main_calls'] for p in plans.values()),
              'remaining': ['Fresh VLM metadata and class names.',
                            'Local parsing, name-dependent classification and scoring after VLM responses.',
                            'Semantic review of non-exact names; no unverified synonym/wrong-name counts.']}
    write_json(ROOT / 'outputs/audit/readiness.json', status)
    def value(report, metric):
        s = report['metrics'][metric]
        return f"{s['mean']:.2f} ± {s['std_sample']:.2f}"
    body = f'''# Pilot A: kết quả local và bàn giao VLM

Ngày 10/11/2026. **0 lời gọi API suy luận.** Đã hoàn tất phần chuẩn bị local và replay đầu ra tác giả. Pilot A với đầu ra VLM mới vẫn đang chờ.

## Kết quả đã đo

| Thí nghiệm | Ảnh discovery / test | Lượt | cACC (mean ± sample SD) | sACC (mean ± sample SD) |
|---|---:|---:|---:|---:|
| Pets, tên Qwen công bố | 111 / 3.669 | 10 | {value(pets, 'cACC')} | {value(pets, 'sACC')} |
| Birds, chẩn đoán trên test đã loại discovery | 600 / 5.194 | 10 | {value(birds, 'cACC')} | {value(birds, 'sACC')} |

Các giá trị theo thang 100; SD là độ lệch chuẩn giữa 10 seed tăng cường ảnh, không phải khoảng tin cậy và không đo biến thiên VLM.

Pets lệch **{pets['cACC_absolute_difference']:.4f} điểm** so với mốc Table 1 là 86,5: nằm trong tiêu chí ±1,5 nhưng sát biên. Kết luận chỉ áp dụng cho mốc làm tròn của Table 1 và replay này. Không dùng nó để khẳng định mọi cấu hình hoặc VLM mới sẽ đạt cùng kết quả.

Baseline CLIP tên GT trên Pets: cACC **{pets['baseline']['cACC']:.2f}**, sACC **{pets['baseline']['sACC']:.2f}**, sát các mốc 81,7/87,8. Tên ứng viên/được giữ: {pets['candidate_names']}/{pets['selected_names']} cho Pets và {birds['candidate_names']}/{birds['selected_names']} cho Birds.

Nguồn mốc đối chiếu: [bài FiNDR, Table 1](https://arxiv.org/pdf/2512.18897v1). Số thực nghiệm local: [Pets JSON](../outputs/results/pets/published/summary.json), [Birds JSON](../outputs/results/birds/published_holdout/summary.json).

## Phát hiện về Birds

Toàn bộ 600 ảnh trong JSON công bố thuộc test CUB chính thức, xác nhận bằng annotation gốc đã kiểm tra MD5. Đây là phát hiện đối với **artifact công bố**, không đủ bằng chứng để quy kết cấu hình thí nghiệm gốc.

Đã loại 600 ảnh đó khỏi test khi chạy chẩn đoán. Vì test còn 5.194 ảnh, kết quả Birds bên trên **không được dùng để xác nhận Table 1 hay tiêu chí ±1,5**.

Đã tạo tập Birds sạch: 600 ảnh từ train, đúng 3 ảnh/lớp, seed 1; test đầy đủ 5.794 ảnh, không trùng discovery. Đã trích xuất xong L/14 cho discovery, B/16 cho test, và B/16 cho 11 view/ảnh ở cả 10 seed. Các vector này sẵn sàng cho tên VLM mới.

## Kiểm chứng triển khai

- Hàm classifier gốc được chạy qua AST, giữ nguyên thân hàm, với adapter đường dẫn, model local, manifest và thứ tự set cố định. Với Pets seed 1: sai khác classifier tối đa **0**, dự đoán trùng **100% của 3.669 ảnh**.
- Đã kiểm tra **36 file đặc trưng**: đúng shape, toàn bộ giá trị hữu hạn, lưu SHA256; hash code và manifest khớp run đã thực hiện.
- Bộ kiểm thử kiểm tra Hungarian, cosine sACC, fusion không normalize cuối, preprocessing Pets, ánh xạ tên file, lọc output lỗi, parser không thực thi mã, chặn mạng, và chặn discovery/test overlap.
- Đầu ra replay gồm dự đoán mỗi ảnh, chỉ số mỗi seed, vocabulary, classifier và provenance. Trọng số model/dữ liệu đều nằm local; mã upstream không sửa.

## Kiểm toán tên

| Đầu ra công bố | Tên khớp GT sau chuẩn hóa chữ/dấu | Cần kiểm tra ngữ nghĩa riêng |
|---|---:|---:|
| Pets ({names['pets']['images']} ảnh) | {names['pets']['exact_normalized_matches']} | {names['pets']['needs_semantic_review']} |
| Birds ({names['birds']['images']} ảnh) | {names['birds']['exact_normalized_matches']} | {names['birds']['needs_semantic_review']} |

Tên không khớp có thể là đồng nghĩa, tên rộng hơn, hoặc sai. Chưa gán chúng thành “sai” và chưa báo tỷ lệ đồng nghĩa chưa được kiểm chứng. CSV review ở `outputs/audit/*_published_name_review.csv`. Đây là kiểm toán chuỗi tên theo ảnh, tách biệt khỏi sACC.

## Phần để lại cho VLM

Hai meta jobs đã xuất; main jobs sẽ được dựng từ **meta response thật**. Dự kiến 2 meta + 711 main = **713 request**, chưa tính retry. Không có service API. Model dự kiến `qwen/qwen2.5-vl-72b-instruct`; chưa xác nhận provider/giá/khả dụng tại thời điểm chạy sau.

Để phần service chạy local, main prompt thêm yêu cầu JSON `class_name`. Đây là biến thể được khai báo; không giả định tương đương hoàn toàn với prompt + service Qwen của tác giả. API sender chưa chạy; gói local chỉ chuẩn bị/import jobs. Sau khi có phản hồi, chạy parser và classifier local bằng các lệnh trong [README](../README.md).

Tài liệu phương pháp và quyết định tái lập: [PILOT_A_ANALYSIS.md](PILOT_A_ANALYSIS.md). Trạng thái máy đọc được: [readiness.json](../outputs/audit/readiness.json).
'''
    (ROOT / 'docs/PILOT_A_RESULTS.md').write_text(body, encoding='utf8')
    print(f"Verified {status['feature_artifacts_verified']} feature files; report: docs/PILOT_A_RESULTS.md")
    print(names)


if __name__ == '__main__':
    main()
