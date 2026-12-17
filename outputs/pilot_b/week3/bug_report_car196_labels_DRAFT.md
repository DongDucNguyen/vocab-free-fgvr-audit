# DRAFT (not posted): Cars-196 test labels are shifted by one in `data/car196.py`, which affects sACC

**Repositories:** FiNDR (`demidovd98/FiNDR` @ 93ca20b), E-FineR (`demidovd98/e-finer` @ 3415595), FineR (`OatmealLiu/FineR` @ 6a98db0). All three contain the same `CarDataset`.

## What happens

In `CarDataset.__init__`, the 1-based Stanford Cars class index is already converted to 0-based:

```python
self.target.append(img_[4][0][0] - 1)   # Scar original annotation is from 1 ~ 196, therefore, - 1
```

`__getitem__` then subtracts 1 again:

```python
target = self.target[idx] - 1
```

Every test image is therefore labelled `true_class - 1`, and class 0 becomes -1, which Python indexing maps to class 195.

- **cACC, NMI and ARI are not affected.** The Hungarian matching and the clustering scores do not depend on how labels are numbered.
- **sACC is affected.** `main_eval` builds `names_label = [gt_category_sheet[gt_idx] for gt_idx in labels]`, so each predicted name is compared with the name of the *previous* class (usually another model from the same make).

## Evidence

We re-implemented the evaluation locally using the released names and in-context sentences, the authors' Cars-196 archive, CLIP ViT-L/14 + ViT-B/16, all-mpnet-base-v2 and 10 runs. We then computed sACC both ways:

| Method | cACC (ours / paper) | sACC with labels shifted by -1 (ours) | sACC in Table 1 | sACC with correct labels (ours) |
|---|---|---:|---:|---:|
| CLIP zero-shot, GT names | 63.2 / 63.1 | 66.3 | 66.3 | **90.2** |
| FineR | 50.6 / 49.2 | 63.0 | 63.5 | **80.0** |
| E-FineR | 51.3 / 51.2 | 63.9 | 64.0 | **80.7** |
| FiNDR | 56.7 / 56.1 | 64.3 | 64.4 | **83.5** |

The shifted computation reproduces Table 1 to within 0.5 points for all four methods. Other datasets are not affected: the same procedure reproduces Flowers-102 sACC with correct labels (FiNDR 56.6 vs 56.5; CLIP 77.9 vs 77.8).

## Suggested fix

Remove one of the two subtractions. For example, in `__getitem__`:

```python
target = self.target[idx]
```

After that, Cars-196 sACC in Table 1 would need to be recomputed. The method ranking stays the same with corrected labels (CLIP > FiNDR > E-FineR > FineR), but the gaps change. CLIP − FiNDR becomes 6.7 points instead of 1.9, and FiNDR − E-FineR becomes 2.8 instead of 0.4.
