"""Run a frozen improved classifier on one local image; zero API calls."""
import argparse
from pathlib import Path
from .common import deny_network
from .run_local import load_clip
from .improve import transform


def predict(classifier_path, image_path, top_k=5):
    deny_network()
    import torch
    import torch.nn.functional as F
    from PIL import Image
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(8)
    saved=torch.load(classifier_path,map_location=device,weights_only=True)
    config=saved['config']
    model=load_clip('ViT-B/16' if config['encoder']=='B16' else 'ViT-L/14',device)
    with Image.open(image_path) as img:
        batch=transform(config['preprocessing'])(img.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        feat=F.normalize(model.encode_image(batch),dim=1).float()
        logits=feat@saved['classifier'].float().T
        values,indices=logits[0].topk(min(top_k,len(saved['names'])))
    return [{'name':saved['names'][i],'similarity_score':v} for i,v in zip(indices.cpu().tolist(),values.cpu().tolist())]


if __name__=='__main__':
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument('--classifier',required=True,type=Path)
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--top-k',type=int,default=5)
    args=parser.parse_args()
    if args.top_k<1:
        parser.error('top-k must be positive')
    print(json.dumps(predict(args.classifier,args.image,args.top_k),ensure_ascii=False,indent=2))
