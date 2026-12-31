# Tangent Distance on USPS Handwritten Digits

## Implementation

- `uspsData.py`: loads the 7,291 training (`usps`) and 2,007 test (`usps.t`) 16x16 grayscale images with 0-based labels, and caches per-sample tangent vectors.
- `tangentDistance.py`: computes 7 tangent vectors per image (x/y translation, rotation, isotropic scaling, two hyperbolic/shear transforms, line thickness). The first six are central finite differences of bilinear affine warps with unit-norm normalization; the thickness tangent is the image-gradient magnitude `sqrt(gu^2 + gv^2)` (`_thickness_tangent`). Distance is the two-sided tangent distance `min_{alpha,beta} ||(x + Tx*alpha) - (y + Ty*beta)||` solved with a 1e-6 ridge.
- `nearestNeighbor.py` / `tester.py` / `test.py`: 1-NN classifier with a Euclidean top-K prefilter (`--prefilter`, default 100; 0 = exhaustive) and optional 1-pixel virtual shift augmentation of training prototypes (`--virtual-shifts 4` or `8`).

## Results (7,291 training / 2,007 test)

Euclidean 1-NN baseline: 1907 / 2007 = 95.02% (4.98% error).

Tangent distance 1-NN with `--prefilter 900`:

| Virtual shifts | Correct / Total | Accuracy | Error rate |
| --- | --- | --- | --- |
| 0 (7,291 prototypes) | 1948 / 2007 | 97.06% | 2.94% |
| 4 (36,455 prototypes) | 1958 / 2007 | 97.56% | 2.44% |
| 8 (65,619 prototypes) | 1959 / 2007 | 97.61% | 2.39% |

Tangent distance 1-NN with `--prefilter 100`:

| Virtual shifts | Correct / Total | Accuracy | Error rate |
| --- | --- | --- | --- |
| 0 | 1952 / 2007 | 97.26% | 2.74% |
| 4 | 1953 / 2007 | 97.31% | 2.69% |
| 8 | 1956 / 2007 | 97.46% | 2.54% |

Best result: 1959 / 2007 = 97.61% (2.39% error) with `--prefilter 900 --virtual-shifts 8`, better than the 2.6% error reported in Hastie & Simard (1994) on the original 7,291-prototype USPS set.

## Commands

Activate the conda environment with numpy first:

```
conda activate base
```

Prefilter 900 with virtual shifts 0, 4, and 8:

```
python -B test.py -t usps -e usps.t --distance tangent --prefilter 900 --virtual-shifts 0
python -B test.py -t usps -e usps.t --distance tangent --prefilter 900 --virtual-shifts 4
python -B test.py -t usps -e usps.t --distance tangent --prefilter 900 --virtual-shifts 8
```

Same runs with the default prefilter 100:

```
python -B test.py -t usps -e usps.t --distance tangent --prefilter 100 --virtual-shifts 0
python -B test.py -t usps -e usps.t --distance tangent --prefilter 100 --virtual-shifts 4
python -B test.py -t usps -e usps.t --distance tangent --prefilter 100 --virtual-shifts 8
```
