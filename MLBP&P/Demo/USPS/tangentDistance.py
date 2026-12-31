
import numpy

GRID_SIZE = 16
CENTER = (GRID_SIZE - 1) / 2.0
BACKGROUND = -1.0

TRANSLATION_EPS = 1.0
ROTATION_EPS = 0.05
SCALING_EPS = 0.05
HYPERBOLIC_EPS = 0.05

_U, _V = numpy.meshgrid(
        numpy.arange(GRID_SIZE) - CENTER,
        numpy.arange(GRID_SIZE) - CENTER)


def _sample(image, u, v, fill):
    u0 = numpy.floor(u).astype(int)
    v0 = numpy.floor(v).astype(int)
    fu = u - u0
    fv = v - v0
    valid = (u0 >= 0) & (u0 < GRID_SIZE) & (v0 >= 0) & (v0 < GRID_SIZE)
    top_left = numpy.full(u.shape, fill, dtype=numpy.float64)
    top_right = numpy.full(u.shape, fill, dtype=numpy.float64)
    bottom_left = numpy.full(u.shape, fill, dtype=numpy.float64)
    bottom_right = numpy.full(u.shape, fill, dtype=numpy.float64)
    top_left[valid] = image[v0[valid], u0[valid]]
    valid_r = (u0 + 1 >= 0) & (u0 + 1 < GRID_SIZE) & (v0 >= 0) & (v0 < GRID_SIZE)
    top_right[valid_r] = image[v0[valid_r], u0[valid_r] + 1]
    valid_b = (u0 >= 0) & (u0 < GRID_SIZE) & (v0 + 1 >= 0) & (v0 + 1 < GRID_SIZE)
    bottom_left[valid_b] = image[v0[valid_b] + 1, u0[valid_b]]
    valid_br = (u0 + 1 >= 0) & (u0 + 1 < GRID_SIZE) & (v0 + 1 >= 0) & (v0 + 1 < GRID_SIZE)
    bottom_right[valid_br] = image[v0[valid_br] + 1, u0[valid_br] + 1]
    return ((1.0 - fu) * (1.0 - fv) * top_left
            + fu * (1.0 - fv) * top_right
            + (1.0 - fu) * fv * bottom_left
            + fu * fv * bottom_right)


def warp_affine(image, inverse_matrix, inverse_offset=(0.0, 0.0), fill=BACKGROUND):
    img = numpy.asarray(image, dtype=numpy.float64).reshape(GRID_SIZE, GRID_SIZE)
    u = (inverse_matrix[0, 0] * _U + inverse_matrix[0, 1] * _V
         + inverse_offset[0] + CENTER)
    v = (inverse_matrix[1, 0] * _U + inverse_matrix[1, 1] * _V
         + inverse_offset[1] + CENTER)
    return _sample(img, u, v, fill)


def _rotation_matrix(angle):
    c = numpy.cos(angle)
    s = numpy.sin(angle)
    return numpy.array([[c, -s], [s, c]])


def _hyperbolic_matrix(amount, angle):
    c = numpy.cosh(amount)
    s = numpy.sinh(amount)
    h = numpy.array([[c, s], [s, c]])
    r = _rotation_matrix(angle)
    return r @ h @ r.T


def _finite_difference(image, inverse_fn, eps):
    a_pos, b_pos = inverse_fn(eps)
    a_neg, b_neg = inverse_fn(-eps)
    return (warp_affine(image, a_pos, b_pos)
            - warp_affine(image, a_neg, b_neg)) / (2.0 * eps)


def _translation_inverse(axis):
    def inverse_fn(delta):
        offset = [0.0, 0.0]
        offset[axis] = -delta
        return numpy.eye(2), tuple(offset)
    return inverse_fn


def _rotation_inverse(delta):
    return _rotation_matrix(-delta), (0.0, 0.0)


def _scaling_inverse(delta):
    return numpy.eye(2) / (1.0 + delta), (0.0, 0.0)


def _hyperbolic_inverse(angle):
    def inverse_fn(delta):
        return _hyperbolic_matrix(-delta, angle), (0.0, 0.0)
    return inverse_fn


def _thickness_tangent(image):
    padded = numpy.pad(image, 1, mode="constant", constant_values=BACKGROUND)
    windows = numpy.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    return (windows.max(axis=(-1, -2)) - windows.min(axis=(-1, -2))) / 2.0


def compute_tangents(feature, normalize=True):
    image = numpy.asarray(feature, dtype=numpy.float64).reshape(GRID_SIZE, GRID_SIZE)
    specs = [
            (_translation_inverse(0), TRANSLATION_EPS),
            (_translation_inverse(1), TRANSLATION_EPS),
            (_rotation_inverse, ROTATION_EPS),
            (_scaling_inverse, SCALING_EPS),
            (_hyperbolic_inverse(0.0), HYPERBOLIC_EPS),
            (_hyperbolic_inverse(numpy.pi / 4.0), HYPERBOLIC_EPS),
            ]
    tangents = numpy.empty((GRID_SIZE * GRID_SIZE, len(specs) + 1), dtype=numpy.float64)
    for j, (inverse_fn, eps) in enumerate(specs):
        tangents[:, j] = _finite_difference(image, inverse_fn, eps).ravel()
    tangents[:, -1] = _thickness_tangent(image).ravel()
    if normalize:
        norms = numpy.linalg.norm(tangents, axis=0)
        tangents /= numpy.where(norms > 1e-12, norms, 1.0)
    return tangents


def tangent_gram(tangents):
    return tangents.T @ tangents


def tangent_distance_with_gram(d, training_tangent, test_tangent,
        training_gram, test_gram, ridge=1e-6):
    cross = training_tangent.T @ test_tangent
    size = training_tangent.shape[1]
    gram = numpy.empty((2 * size, 2 * size), dtype=numpy.float64)
    gram[:size, :size] = training_gram
    gram[:size, size:] = -cross
    gram[size:, :size] = -cross.T
    gram[size:, size:] = test_gram
    gram.flat[::2 * size + 1] += ridge
    rhs = numpy.concatenate((-training_tangent.T @ d, test_tangent.T @ d))
    theta = numpy.linalg.solve(gram, rhs)
    residual = d + training_tangent @ theta[:size] - test_tangent @ theta[size:]
    return float(numpy.linalg.norm(residual))


def tangent_distance(x, training_tangent, y, test_tangent, ridge=1e-6):
    return tangent_distance_with_gram(
            x - y, training_tangent, test_tangent,
            tangent_gram(training_tangent), tangent_gram(test_tangent), ridge)


def euclidean_top_k(training_features, test_sample, k):
    diff = training_features - test_sample
    dist2 = numpy.einsum("ij,ij->i", diff, diff)
    if k >= dist2.shape[0]:
        return numpy.arange(dist2.shape[0])
    return numpy.argpartition(dist2, k - 1)[:k]


def tangent_distances_batch(training_features, training_tangents, training_grams,
        test_sample, test_tangent, ridge=1e-6, normalize=False):
    n = len(training_features)
    p = test_tangent.shape[1]
    q = 2 * p
    diag = numpy.arange(q)
    d = training_features - test_sample
    cross = numpy.matmul(numpy.swapaxes(training_tangents, 1, 2), test_tangent)
    gram = numpy.empty((n, q, q), dtype=numpy.float64)
    gram[:, :p, :p] = training_grams
    gram[:, :p, p:] = -cross
    gram[:, p:, :p] = -numpy.swapaxes(cross, 1, 2)
    gram[:, p:, p:] = test_tangent.T @ test_tangent
    rhs = numpy.empty((n, q), dtype=numpy.float64)
    rhs[:, :p] = -numpy.einsum("nki,nk->ni", training_tangents, d)
    rhs[:, p:] = d @ test_tangent

    current_reg = 0.0
    reg = ridge
    for attempt in range(5):
        gram[:, diag, diag] += reg - current_reg
        current_reg = reg
        try:
            chol = numpy.ascontiguousarray(
                    numpy.transpose(numpy.linalg.cholesky(gram), (1, 2, 0)))
            break
        except numpy.linalg.LinAlgError:
            reg *= 10.0
    else:
        raise numpy.linalg.LinAlgError("Tangent Gram matrices are not positive definite")

    b = numpy.ascontiguousarray(rhs.T)
    y = numpy.zeros_like(b)
    for k in range(q):
        y[k] = (b[k] - numpy.sum(chol[k, :k, :] * y[:k], axis=0)) / chol[k, k, :]
    theta = numpy.zeros_like(b)
    for k in range(q - 1, -1, -1):
        theta[k] = (y[k] - numpy.sum(chol[k + 1:, k, :] * theta[k + 1:], axis=0)) / chol[k, k, :]
    theta = numpy.ascontiguousarray(theta.T)
    alpha = theta[:, :p]
    beta = theta[:, p:]
    residual = d + numpy.einsum("nki,ni->nk", training_tangents, alpha) - beta @ test_tangent.T
    dist2 = numpy.einsum("nk,nk->n", residual, residual)
    if normalize:
        transformed = training_features + numpy.einsum("nki,ni->nk", training_tangents, alpha)
        test_transformed = test_sample + beta @ test_tangent.T
        norm_sum = numpy.linalg.norm(transformed, axis=1) + numpy.linalg.norm(test_transformed, axis=1)
        return dist2 / (norm_sum * norm_sum)
    return dist2
