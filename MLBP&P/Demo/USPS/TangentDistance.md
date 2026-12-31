# Tangent Distance on USPS Handwritten Digits

## Implementation

- `uspsData.py`: loads the 7,291 training (`usps`) and 2,007 test (`usps.t`) 16x16 grayscale images with 0-based labels, and caches per-sample tangent vectors.
- `tangentDistance.py`: computes 7 tangent vectors per image (x/y translation, rotation, scaling, two hyperbolic/shear transforms, line thickness) by central finite differences of bilinear affine warps with unit-norm normalization, and solves the two-sided tangent distance by least squares (`min_{alpha,beta} ||(x + Tx*alpha) - (y + Ty*beta)||`, with a 1e-6 ridge).
- `nearestNeighbor.py` / `tester.py` / `test.py`: 1-NN classifier with a Euclidean top-100 prefilter before exact tangent-distance evaluation, plus optional exhaustive mode (`--prefilter 0`) and 1-pixel virtual shift augmentation of training prototypes (`--virtual-shifts 4` or `8`).

## Results (7,291 training / 2,007 test)

| Method | Correct / Total | Accuracy | Error rate |
| --- | --- | --- | --- |
| Euclidean 1-NN (baseline) | 1907 / 2007 | 95.02% | 4.98% |
| Standard tangent distance 1-NN | 1944 / 2007 | 96.86% | 3.14% |
| Tangent distance + virtual shifts (4 or 8 shifts) | 1948 / 2007 | 97.06% | 2.94% |
| Exhaustive tangent distance 1-NN (all 7,291 prototypes, no prefilter) | 1941 / 2007 | 96.71% | 3.29% |

The standard implementation (`--distance tangent`) reaches **96.86% accuracy** (3.14% error), already at or better than the ~3.3% published 1-NN tangent-distance error on the original 7,291-prototype USPS set. Exhausting all 7,291 prototypes instead of using the Euclidean top-100 prefilter does not improve accuracy.

Augmenting the training set with 1-pixel shifted virtual prototypes (`--virtual-shifts 8`, 65,619 prototypes; `--virtual-shifts 4` gives the same accuracy with 36,455 prototypes) reaches **97.06% accuracy** (2.94% error) without any additional data files. Literature numbers above 97% (e.g. Simard et al. 1993, Hastie & Simard 1994 at 2.6% error) used either an enlarged USPS+ training set (9,709 prototypes, including ~2,400 machine-printed digits) or stronger classifiers (kernel density, virtual test data, ensembles).

## Commands

Activate the conda environment with numpy first:

```
conda activate base
```

Standard tangent distance (96.86% accuracy):

```
python -B test.py -t usps -e usps.t --distance tangent
```

Tangent distance with virtual shift prototypes (97.06% accuracy):

```
python -B test.py -t usps -e usps.t --distance tangent --virtual-shifts 8
```

Optional: exhaustive 1-NN with no prefilter (96.71% accuracy, ~23 min):

```
python -B test.py -t usps -e usps.t --distance tangent --prefilter 0
```
