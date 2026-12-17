"""Render only observed results; missing stages remain pending."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    lines = ['# Kết quả thử Qwen3.5-9B local', '',
             'Hai mức lượng tử hóa cùng model; không dùng API suy luận bên ngoài.', '',
             '| Model | Dataset | Discovery đã xử lý | Giây/ảnh (trung vị) | cACC | sACC |',
             '|---|---|---:|---:|---:|---:|']
    memory_lines = []
    for quant in ['q4','q8']:
        directory = BASE / f'qwen35_9b_{quant}'
        for dataset in ['pets','birds']:
            inf = directory / dataset / 'inference_summary.json'
            ev = directory / dataset / 'evaluation.json'
            if not inf.exists():
                lines.append(f'| {quant} | {dataset} | Chưa hoàn tất | — | — | — |')
                continue
            i = read(inf)
            m = read(ev)['metrics'] if ev.exists() else None
            scores = (f"{m['cACC']['mean']:.2f} ± {m['cACC']['std_sample']:.2f} | "
                      f"{m['sACC']['mean']:.2f} ± {m['sACC']['std_sample']:.2f}") if m else 'Chưa đánh giá | Chưa đánh giá'
            lines.append(f"| {quant} | {dataset} | {i['images_completed']}/{i['images_required']} | {i['main_seconds_median']:.2f} | {scores} |")
        memory = [read(p) for p in directory.glob('gpu_memory_*.json')]
        if memory:
            peak = max(x['peak_device_MiB'] for x in memory)
            memory_lines += ['', f'VRAM toàn GPU cao nhất quan sát cho {quant}: **{peak} MiB**.']
    lines += memory_lines + ['', 'Classifier giữ nguyên B/16 alpha=0,7 của bản replay. Điểm là trung bình 10 seed tăng cường,',
              'tái sử dụng một bộ tên VLM. Birds dùng discovery train sạch và toàn bộ 5.794 ảnh test;',
              'không so trực tiếp với Birds published_holdout 5.194 ảnh. Pets dùng 3.669 ảnh test.',
              '', 'Thời gian bao gồm xử lý ảnh, prompt và sinh JSON tại localhost. VRAM bao gồm desktop và',
              'các ứng dụng khác. Các số này không chứng minh model nào tốt nhất ở mọi dữ liệu.',
              '', '## Kiểm tra tên và metadata', '']
    for dataset in ['pets','birds']:
        paths = [BASE/f'qwen35_9b_{q}/{dataset}/responses.json' for q in ['q4','q8']]
        if all(p.exists() for p in paths):
            a,b = map(read,paths)
            keys = set(a)&set(b)
            def name(response):
                return ' '.join(json.loads(response['raw_text'])['class_name'].lower().split())
            if keys:
                agree = sum(name(a[k])==name(b[k]) for k in keys)
                lines += [f'- {dataset}: tên giữa Q4 và Q8 trùng sau bỏ khác biệt hoa/thường/khoảng trắng '
                          f'ở {agree}/{len(keys)} ảnh ({100*agree/len(keys):.2f}%). Đây là **độ đồng thuận**, không phải độ chính xác.']
        for quant in ['q4','q8']:
            inf = BASE/f'qwen35_9b_{quant}/{dataset}/inference_summary.json'
            if inf.exists():
                i=read(inf)
                lines += [f"- {quant} {dataset}: category=`{i['meta']['category_singular']}`, "
                          f"unit=`{i['meta']['unit_singular']}`, {i['unique_names']} tên duy nhất trước lọc."]
    lines += ['', 'Metadata Pets có thể chọn `species` thay vì `breed`, dẫn đến tên chung như',
              '`Felis catus` hoặc `Canis lupus familiaris`. Không sửa metadata theo GT hoặc chọn lại prompt',
              'sau khi đọc test trong thí nghiệm này. Muốn sửa cần một biến thể và validation riêng.',
              '', 'Pets replay Qwen2.5-VL-72B của tác giả: 85,03 cACC / 83,63 sACC, cùng test và classifier.',
              'Đây là đối chiếu thực nghiệm với artifact công bố, không phải hai VLM được chạy cùng runtime/prompt.',
              'Không so các số này với 89,86 / 85,64 của classifier L/14 đã tune như thể chỉ thay VLM.',
              '', 'Đã dùng Ollama 0.40.16 với chữ ký hợp lệ; llama.cpp b10000 standalone ban đầu bị',
              'Smart App Control chặn trước khi có suy luận. Không thay đổi chính sách Windows.',
              '', 'Xem [protocol và cách chạy](README.md).']
    pet_dirs=[BASE/f'qwen35_9b_{q}/pets' for q in ['q4','q8']]
    if all((p/'evaluation.json').exists() for p in pet_dirs):
        import numpy as np
        va,vb=[read(p/'vocabulary.json') for p in pet_dirs]
        identical=True
        for seed in range(1,11):
            predicted=[]
            for p,v in zip(pet_dirs,[va,vb]):
                ids=np.load(p/f'predictions_{seed:02d}.npz')['predictions']
                predicted.append(np.array(v['candidates'])[ids])
            identical &= np.array_equal(*predicted)
        if identical:
            lines += ['', '**Vì sao Pets bằng điểm?** Hai bản sinh tên khác nhau ở một số ảnh, nhưng bước bỏ phiếu',
                      f"L/14 giữ cùng {len(va['selected'])} tên. Đã kiểm tra: tên dự đoán trên từng ảnh test giống nhau",
                      'ở cả 10 seed; không phải chỉ trùng số làm tròn.']
    verified=[]
    for quant in ['q4','q8']:
        path=BASE/f'qwen35_9b_{quant}/verification.json'
        if path.exists() and read(path)['passed']:
            verified.append(quant)
    lines += ['', 'Kiểm chứng artifact đã đạt: '+', '.join(verified)+'.']
    (BASE / 'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
