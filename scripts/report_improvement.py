"""Post-selection test error analysis; never changes the frozen configuration."""
import json
from pathlib import Path
import sys
import re
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pilot_a.common import read_json,write_json,sha256
from pilot_a.metrics import clustering_accuracy

OUT=ROOT/'outputs/improvement/pets_v1'


def align(pred,labels):
    counts=np.zeros((int(pred.max())+1,int(labels.max())+1),dtype=np.int64)
    np.add.at(counts,(pred,labels),1)
    i,j=linear_sum_assignment(-counts)
    mapping=np.full(len(counts),-1)
    mapping[i]=j
    return mapping[pred]


def paired_bootstrap(baseline,improved,labels,repetitions=500):
    """Paired image resampling; recompute Hungarian per seed and bootstrap sample."""
    rng=np.random.default_rng(20261113)
    differences=[]
    for _ in range(repetitions):
        sample=rng.integers(0,len(labels),len(labels))
        differences.append(100*np.mean([clustering_accuracy(q[sample],labels[sample])-clustering_accuracy(p[sample],labels[sample])
                                        for p,q in zip(baseline,improved)]))
    return {'replicates':repetitions,'seed':20261113,'percentile_95_interval':np.percentile(differences,[2.5,97.5]).tolist(),
            'unit':'paired test image, averaged over 10 fixed augmentation seeds; Hungarian recomputed',
            'limitation':'Conditional on this split, vocabulary and selected configurations; not a correction for validation selection or dataset shift.'}


def main():
    import torch
    from pilot_a.improve import check_stamp
    from pilot_a.metrics import semantic_score
    result=read_json(OUT/'test_results.json')
    check_stamp(result['stamp'])
    frozen=read_json(OUT/'frozen_selection.json')
    assert result['frozen_selection_sha256']==sha256(OUT/'frozen_selection.json')
    reference=read_json(ROOT/'outputs/results/pets/published/summary.json')
    manifest=read_json(ROOT/'outputs/manifests/pets.json')
    validation=read_json(OUT/'validation.json')
    names=read_json(OUT/'names.json')
    classes=manifest['class_names']
    semantics=torch.load(OUT/'features/semantic.pt',map_location='cpu',weights_only=True)
    pred_emb,gt_emb=semantics['pred'].numpy(),semantics['gt'].numpy()
    baseline=np.stack([np.load(ROOT/f'outputs/results/pets/published/predictions_{i:02d}.npz')['predictions'] for i in range(1,11)])
    labels=np.array([r['label'] for r in manifest['test']])
    validation_paths={r['path'] for r in validation['rows']}
    assert not validation_paths & {r['path'] for r in manifest['discovery']+manifest['test']}
    base_aligned=np.stack([align(p,labels) for p in baseline])
    reports={}
    for group in ['B16','overall']:
        saved=np.load(OUT/f'predictions_{group}.npz')
        improved=saved['predictions']
        assert np.array_equal(saved['labels'],labels)
        aligned=np.stack([align(p,labels) for p in improved])
        perclass=[]
        for label,gt in enumerate(classes):
            mask=labels==label
            perclass.append({'class':gt,'test_images':int(mask.sum()),
                             'baseline_cluster_recall':100*float((base_aligned[:,mask]==label).mean()),
                             'improved_cluster_recall':100*float((aligned[:,mask]==label).mean()),
                             'baseline_sACC':100*float(np.mean([semantic_score(p[mask],labels[mask],pred_emb,gt_emb) for p in baseline])),
                             'improved_sACC':100*float(np.mean([semantic_score(p[mask],labels[mask],pred_emb,gt_emb) for p in improved])),
                             'predicted_names_seed1':{names[int(k)]:int(v) for k,v in Counter(improved[0,mask]).most_common(5)}})
        for r in perclass:
            r['change']=r['improved_cluster_recall']-r['baseline_cluster_recall']
        bootstrap=paired_bootstrap(baseline,improved,labels)
        reports[group]={'bootstrap_cACC_gain':bootstrap,
                        'per_class':sorted(perclass,key=lambda x:x['improved_cluster_recall'])}
        write_json(OUT/f'error_analysis_{group}.json',reports[group])
        print(group,bootstrap,flush=True)
    leaderboard=read_json(OUT/'validation_leaderboard.json')
    byid={r['id']:r for r in leaderboard}
    ablations=['B16_legacy_raw_voted_dot_a0.7','B16_clip_raw_voted_dot_a0.7',
               'B16_legacy_raw_voted_cos_a0.7','B16_legacy_ensemble_voted_dot_a0.7',
               'B16_legacy_raw_all_dot_a0.7','L14_legacy_raw_voted_dot_a0.7']
    analysis={'baseline_validation':frozen['reference_validation'],
              'one_change_ablations_validation':[byid[k] for k in ablations],
              'selected':frozen['selected'],'test':result['results'],
              'post_selection_analysis':reports,'api_calls':0}
    write_json(OUT/'analysis.json',analysis)
    table=[]
    base_c=reference['metrics']['cACC']['mean']; base_s=reference['metrics']['sACC']['mean']
    table.append(f'| Tái lập gốc B/16 | {base_c:.2f} | {base_s:.2f} | — |')
    for group,title in [('B16','Cải tiến B/16'),('overall','Tốt nhất trên validation')]:
        r=result['results'][group]
        table.append(f'| {title} | {r["cACC_mean"]:.2f} ± {r["cACC_std"]:.2f} | {r["sACC_mean"]:.2f} ± {r["sACC_std"]:.2f} | +{r["cACC_mean"]-base_c:.2f} / {r["sACC_mean"]-base_s:+.2f} |')
    changes='\n'.join(f'| `{byid[k]["id"]}` | {byid[k]["cACC_mean"]:.2f} | {byid[k]["sACC_mean"]:.2f} |' for k in ablations)
    selected='\n'.join(f'- **{group}**: `{json.dumps(frozen["selected"][group]["config"],ensure_ascii=False)}`.' for group in ['B16','overall'])
    worst=reports['overall']['per_class'][:5]
    errors='\n'.join(f'| {r["class"]} | {r["baseline_cluster_recall"]:.1f} → {r["improved_cluster_recall"]:.1f} | {r["baseline_sACC"]:.1f} → {r["improved_sACC"]:.1f} | {", ".join(r["predicted_names_seed1"])} |' for r in worst)
    cis='\n'.join(f'- {g}: khoảng percentile 95% cho mức tăng cACC: **[{reports[g]["bootstrap_cACC_gain"]["percentile_95_interval"][0]:.2f}; {reports[g]["bootstrap_cACC_gain"]["percentile_95_interval"][1]:.2f}] điểm**.' for g in reports)
    text=f'''# Cải tiến local Pilot A: Pets

Ngày 13/11/2026. 0 lời gọi API. Giữ nguyên 111 ảnh discovery và 56 tên Qwen đã công bố; không thêm tên GT vào classifier. Bản tái lập gốc được giữ nguyên.

## Kết quả test đã khóa cấu hình

Đánh giá 3.669 ảnh test chính thức, 10 seed tăng cường. Mean ± sample SD; cả hai chỉ số càng cao càng tốt.

Riêng phương án L/14 được chọn có alpha=1, nên không dùng visual prototype: 10 seed cho cùng một classifier và cùng dự đoán. SD bằng 0 là hệ quả không còn thành phần ngẫu nhiên này, **không phải** bằng chứng không có bất định hay 10 lần xác nhận độc lập.

| Phương án | cACC | sACC | Tăng so với bản gốc: cACC / sACC |
|---|---:|---:|---:|
{chr(10).join(table)}

Đây là kết quả tốt nhất **trong tập cấu hình đã thử trên validation**, không phải bảo đảm tối ưu toàn cục. Phương án overall có thể dùng encoder lớn hơn B/16; không quy toàn bộ lợi ích cho thuật toán. Tuning dùng **740 ảnh validation có nhãn** từ trainval; đây là nguồn giám sát bổ sung cho chọn tham số, nên không phải tái lập nguyên protocol vocabulary-free ban đầu.

## Những yếu điểm và bằng chứng

1. **Tiền xử lý không thống nhất:** mã Pets dùng ImageNet mean/std cho bỏ phiếu/test, còn TTA dùng CLIP mean/std. Thử chuẩn CLIP cho bỏ phiếu và đánh giá; không mặc định rằng đổi này chắc chắn tăng điểm.
2. **Độ dài mixed prototype ảnh hưởng quyết định:** dot product của mã gốc không chuẩn hóa prototype sau trộn. So sánh dot với cosine để đo tác động thực tế.
3. **Tên thô thiếu ngữ cảnh:** so sánh tên thô với trung bình embedding ba câu mô tả ảnh chung; không thêm thông tin nhãn chuẩn.
4. **Lọc top-1 có thể loại tên:** so sánh chỉ giữ tên nhận phiếu với giữ toàn bộ 56 tên, dùng text prototype cho tên không có ảnh gán. Thêm tên có thể gây nhiễu, nên phải đo.
5. **Hệ số 0,7 chưa chắc hợp Pets:** thử 0,3/0,5/0,7/0,9/1,0. Chọn bằng validation; không nhìn test để sửa hệ số.
6. **Encoder B/16 hạn chế thông tin:** thử L/14 cho classifier cuối, báo riêng với phương án B/16. Chi phí trích xuất/inference cao hơn; vẫn chạy local trên RTX 5070 Ti.
7. **Tên sai/thiếu hoặc tên gần nghĩa vẫn là nút thắt:** cải tiến đặc trưng không thể tự tạo một tên đúng chưa có trong từ vựng. VLM mới và kiểm toán đồng nghĩa vẫn là bước sau; không tự sửa tên theo đáp án test.
8. **Bỏ phiếu nhạy độ chính xác số học:** dùng FP32 cho phép nhân similarity và ghép prototype, vẫn giữ encoder FP16. Trên 111 ảnh, có một phiếu đổi từ `British Shorthair` sang `British Shorthair Cat`, làm giảm phân mảnh hai tên gần nhau. Đây là thay đổi thuật toán số học cần khai báo, không coi nó là điều chỉnh alpha đơn thuần. Bằng chứng ở `precision_audit.json`.

Các thí nghiệm thay một yếu tố trên **validation** (không phải test):

| Cấu hình | cACC validation | sACC validation |
|---|---:|---:|
{changes}

`legacy` là ImageNet normalization của mã Pets; `clip` là CLIP normalization. `raw` dùng tên thô; `ensemble` dùng ba template. `voted` chỉ giữ tên có phiếu; `all` giữ mọi tên. `dot` không chuẩn hóa cuối; `cos` chuẩn hóa mixed prototype. Dòng raw baseline trong grid dùng phép ghép/logit FP32; baseline tham chiếu được chấm riêng từ classifier FP16 đã lưu, nên không nhầm thay đổi độ chính xác số học với tác động của một thành phần.

## Cấu hình được chọn

{selected}

Ở B/16 alpha=0,9, giữ tất cả tên và chỉ giữ tên có phiếu cho điểm validation giống nhau; `all` được chọn bởi tie-break ID đã định trước. Vì vậy không kết luận việc giữ thêm tên tự nó tạo ra mức cải thiện. Thay đổi chính có bằng chứng là phép tính FP32 và giảm trọng số visual prototype; L/14 đem lại lợi ích thêm với chi phí encoder lớn hơn.

Đã đăng ký trước 160 cấu hình = 2 encoder × 2 chuẩn hóa × 2 prompt × 2 cách giữ tên × 2 cách chuẩn hóa prototype × 5 alpha. Tiêu chí: cACC validation trung bình cao nhất với sACC không thấp hơn baseline validation quá 0,1 điểm; tie-break sACC rồi ID. Baseline validation: {frozen['reference_validation']['cACC_mean']:.2f} cACC / {frozen['reference_validation']['sACC_mean']:.2f} sACC.

Hai cấu hình B/16 và overall được ghi vào `frozen_selection.json` **trước khi chấm test**. Không chọn lại theo điểm test. 20 ảnh/lớp được lấy từ trainval sau khi bỏ discovery và file có cùng SHA256 với discovery/test. Ground truth chỉ dùng chia validation, chọn hyperparameter và tính metric; không dùng để tạo tên, pseudo-label hoặc visual prototype.

## Sai số và lớp còn khó

Bootstrap ghép cặp 500 lần trên ảnh test, mỗi lần tính lại Hungarian rồi lấy trung bình 10 seed:

{cis}

Các khoảng này phụ thuộc split, bộ từ vựng và cấu hình đã chọn; không đo đầy đủ rủi ro chuyển miền hoặc thay VLM. SD giữa seed chỉ phản ánh tăng cường ảnh.

Năm lớp có recall cluster thấp nhất với phương án overall:

| Lớp GT | Recall cluster gốc → mới | sACC gốc → mới | Tên thường dự đoán, seed 1 |
|---|---:|---:|---|
{errors}

Recall ở đây dùng Hungarian chỉ để đánh giá, không phải tỷ lệ tên đúng theo exact-match và không đưa phép ánh xạ GT vào inference. Tất cả 37 lớp nằm trong `error_analysis_overall.json`.

## Mã và cách dùng

- Tìm cấu hình: `pilot_a/improve.py`, protocol cố định: `configs/improve_pets_v1.json`.
- Chạy các giai đoạn: `python -m pilot_a.improve prepare`, `select`, rồi `test` bằng Python trong `.venv`.
- Test đã có kết quả thì script từ chối ghi đè; thí nghiệm mới cần version mới. Thư mục nguồn `pilot_a/run_local.py` và các kết quả replay không thay đổi.
- Dự đoán một ảnh: `.\\.venv\\Scripts\\python.exe -m pilot_a.predict --classifier outputs/improvement/pets_v1/classifiers/overall/seed_1.pt --image <duong_dan_anh>`.
- Similarity trả ra không phải xác suất đã hiệu chuẩn. Điểm báo cáo là trung bình 10 classifier; ví dụ lệnh trên dùng classifier seed 1.

Artifacts: [kết quả test](../outputs/improvement/pets_v1/test_results.json), [cấu hình đã khóa](../outputs/improvement/pets_v1/frozen_selection.json), [phân tích lỗi](../outputs/improvement/pets_v1/analysis.json).

Birds sạch vẫn chờ tên VLM như kế hoạch trước. Chưa chuyển điểm cải thiện Pets thành tuyên bố cải thiện Birds. Muốn áp dụng cấu hình sang Birds cần đánh giá riêng; không tối ưu trên test Birds hoặc dùng lại discovery bị trùng test.
'''
    (ROOT/'docs/PILOT_A_IMPROVEMENTS.md').write_text(text,encoding='utf8')
    print('Wrote docs/PILOT_A_IMPROVEMENTS.md',flush=True)


if __name__=='__main__':
    main()
