from __future__ import annotations

import numpy as np
import pytest

from koyo.image import clip_hotspots, pearson_similarity


@pytest.mark.parametrize("quantile", (0.99, 0.75))
def test_clip_hotspots(quantile):
    img = np.random.default_rng().integers(0, 255, (50, 50))

    _img = clip_hotspots(img, quantile)
    np.testing.assert_array_equal(img.shape, _img.shape)


@pytest.mark.parametrize("size", ((3, 3), (5, 5)))
def test_pearson_similarity(size):
    img = np.random.default_rng().integers(0, 255, (50, 50))

    score = pearson_similarity(img, img, size)
    assert score == 1.0

    with pytest.raises(ValueError):
        pearson_similarity(img, img, (3, 3, 3))


def test_colocalization_matrix_matches_pairwise():
    from koyo.image import colocalization, colocalization_matrix

    rng = np.random.default_rng(0)
    images = rng.random((3, 20, 20))
    matrix = colocalization_matrix(images)
    for i in range(3):
        for j in range(3):
            assert matrix[i, j] == pytest.approx(colocalization(images[i], images[j]), abs=1e-6)


def _colocalization_reference(images: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Straightforward scipy implementation of ColocML used as the reference."""
    from scipy.ndimage import median_filter

    flat = []
    for image in images:
        image = np.where(np.isfinite(image), image, 0).astype(np.float64)
        image[image < np.quantile(image, 0.5)] = 0
        image = median_filter(image, size).ravel()
        norm = np.linalg.norm(image)
        flat.append(image / norm if norm > 0 else image)
    flat = np.asarray(flat)
    return flat @ flat.T


@pytest.mark.parametrize("size", ((3, 3), (5, 5)))
@pytest.mark.parametrize("shape", ((4, 25, 31), (3, 1, 17), (3, 2, 2)))
@pytest.mark.parametrize("dtype", (np.float32, np.float64, np.int32))
def test_colocalization_matrix_matches_reference(size, shape, dtype):
    from koyo.image import colocalization_matrix

    rng = np.random.default_rng(42)
    # integers produce many ties, which exercises the median/threshold edge cases
    images = rng.integers(0, 6, shape).astype(dtype)
    np.testing.assert_allclose(colocalization_matrix(images, size), _colocalization_reference(images, size), atol=1e-6)


@pytest.mark.parametrize("size", ((3, 3), (5, 5)))
def test_colocalization_matrix_non_finite_pixels(size):
    from koyo.image import colocalization, colocalization_matrix

    rng = np.random.default_rng(1)
    images = rng.random((3, 30, 30))
    images[0, 5, 5] = np.nan
    images[1, 7, 3] = np.inf
    matrix = colocalization_matrix(images, size)
    assert np.isfinite(matrix).all()
    np.testing.assert_allclose(matrix, _colocalization_reference(images, size), atol=1e-6)
    assert colocalization_matrix(images)[0, 1] == pytest.approx(colocalization(images[0], images[1]), abs=1e-6)


def test_colocalization_matrix_edge_cases():
    from koyo.image import colocalization_matrix

    rng = np.random.default_rng(2)
    images = rng.random((3, 10, 10))
    images[2] = 0
    matrix = colocalization_matrix(images)
    assert matrix[0, 0] == pytest.approx(1.0)
    np.testing.assert_array_equal(matrix[2], 0.0)
    assert colocalization_matrix(np.zeros((0, 5, 5))).shape == (0, 0)
    np.testing.assert_array_equal(colocalization_matrix(images[:1]), np.ones((1, 1)))
    # lists of 2D images are accepted
    np.testing.assert_allclose(colocalization_matrix(list(images)), matrix)
    with pytest.raises(ValueError):
        colocalization_matrix(images[0])


def test_clip_hotspots_does_not_modify_input():
    img = np.array([[1.0, np.inf], [3.0, np.nan]])
    original = img.copy()
    clip_hotspots(img)
    np.testing.assert_array_equal(img, original)


def test_reshape_array_batch_from_coordinates_matches_loop():
    from koyo.image import reshape_array_batch, reshape_array_batch_from_coordinates

    rng = np.random.default_rng(0)
    coordinates = np.array([[0, 0], [1, 2], [3, 1]])  # (x, y)
    array = rng.random((3, 4))
    result = reshape_array_batch_from_coordinates(array, (3, 4), coordinates)
    for i in range(4):
        expected = np.zeros((3, 4))
        expected[coordinates[:, 1], coordinates[:, 0]] = array[:, i]
        np.testing.assert_array_equal(result[i], expected)
    batch = reshape_array_batch(array, (3, 4), np.array([0, 5, 7]))
    assert batch.shape == (4, 3, 4)
    np.testing.assert_array_equal(batch.reshape(4, -1)[:, [0, 5, 7]], array.T)
