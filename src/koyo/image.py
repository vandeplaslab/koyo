"""Image processing functions."""

from __future__ import annotations

import numpy as np

from koyo.typing import PathLike


def clip_hotspots(img: np.ndarray, quantile: float = 0.99) -> np.ndarray:
    """Remove hotspots from ion image.

    Parameters
    ----------
    img : np.ndarray
        Image array.
    quantile : float
        Quantile at which to clip intensities.

    Returns
    -------
    img : np.ndarray
        Clipped array.

    """
    mask = np.isnan(img)
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)  # copy - don't modify the caller's array
    min_visible = np.max(img) / 256
    if min_visible > 0:
        hotspot_threshold = np.quantile(img[img > min_visible], quantile)
        img = np.clip(img, None, hotspot_threshold)
    img[mask] = np.nan
    return img


def clip_hotspots_batch_2d(
    arr: np.ndarray,
    quantile: float = 0.99,
    *,
    min_visible_fraction: float = 1 / 256,
) -> np.ndarray:
    """Remove hotspots from a 2D array channel-by-channel.

    `arr` is modified in place (NaN/inf values are replaced) and the same array is returned.

    Parameters
    ----------
    arr : np.ndarray
        Array with shape ``(n_px, n_channels)``.
    quantile : float
        Quantile at which to clip intensities for each channel.
    min_visible_fraction : float
        Fraction of the channel maximum used to define the minimum visible
        intensity. Values below ``max / 256`` are ignored when estimating the
        clipping threshold by default.

    Returns
    -------
    arr : np.ndarray
        Clipped array with original NaN positions preserved.

    """
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array with shape (n_px, n_channels), got {arr.shape}")

    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in the range (0, 1].")

    # Keep original NaN positions
    nan_mask = np.isnan(arr)

    # Replace NaN and inf values for robust calculations
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    n_channels = arr.shape[1]

    for i in range(n_channels):
        channel = arr[:, i]

        max_value = channel.max()
        min_visible = max_value * min_visible_fraction

        if min_visible <= 0:
            continue

        valid = channel > min_visible
        if not np.any(valid):
            continue

        hotspot_threshold = np.quantile(channel[valid], quantile)
        np.clip(channel, None, hotspot_threshold, out=channel)

    # Restore NaNs
    arr[nan_mask] = np.nan
    return arr


def reshape_array(array: np.ndarray, image_shape: tuple[int, int], pixel_index: np.ndarray, fill_value: float = 0):
    """
    Reshape 1D data to 2D heatmap.

    Parameters
    ----------
    array: np.array / list
        1D array of values to be reshaped
    image_shape: tuple
        final shape of the image
    pixel_index: np.array
        array containing positions where pixels should be placed, considering missing values -
        e.g. not acquired pixels
    fill_value : float, optional
        if value is provided, it will be used to fill-in the values

    Returns
    -------
    im_array: np.array
        reshaped heatmap of shape `image_shape`
    """
    if isinstance(array, np.matrix):
        array = np.asarray(array).flatten()
    array = np.asarray(array)
    dtype = np.float32 if isinstance(fill_value, float) else array.dtype

    image_n_pixels = np.prod(image_shape)
    im_array = np.full(image_n_pixels, dtype=dtype, fill_value=fill_value)
    im_array[pixel_index] = array
    return np.reshape(im_array, image_shape)


def unshape_array(image: np.ndarray, pixel_index: np.ndarray) -> np.ndarray:
    """Retrieve original vector of intensities from an image."""
    if image.ndim == 3:  # channels, height, width
        return image.reshape(image.shape[0], -1)[:, pixel_index].T
    return image.reshape(-1)[pixel_index]


def reshape_array_from_coordinates(
    array: np.ndarray,
    image_shape: tuple[int, int],
    coordinates: np.ndarray,
    fill_value: float = 0,
    offset: int = 0,
):
    """Reshape array based on xy coordinates.

    Coordinates are used as-is after subtracting `offset` (default 0).
    """
    dtype = np.float32 if np.isnan(fill_value) else array.dtype
    im = np.full(image_shape, fill_value=fill_value, dtype=dtype)
    try:
        im[coordinates[:, 1] - offset, coordinates[:, 0] - offset] = array
    except IndexError:
        im[coordinates[:, 0] - offset, coordinates[:, 1] - offset] = array
    return im


def flatten_array_from_coordinates(array: np.ndarray, coordinates: np.ndarray, offset: int = 0) -> np.ndarray:
    """Flatten array based on xy coordinates."""
    if array.ndim == 2:
        try:
            return array[coordinates[:, 1] - offset, coordinates[:, 0] - offset]
        except IndexError:
            return array[coordinates[:, 0] - offset, coordinates[:, 1] - offset]
    else:
        try:
            res = array[:, coordinates[:, 1] - offset, coordinates[:, 0] - offset]
        except IndexError:
            res = array[:, coordinates[:, 0] - offset, coordinates[:, 1] - offset]
        # need to swap axes
        return np.swapaxes(res, 0, 1)


def reshape_array_batch(
    array: np.ndarray,
    image_shape: tuple[int, int],
    pixel_index: np.ndarray,
    fill_value: float = 0,
):
    """Reshape many images into a data cube."""
    array = np.asarray(array)
    if array.ndim == 1:
        return reshape_array(array, image_shape, pixel_index, fill_value)
    count = array.shape[1]
    dtype = np.float32 if isinstance(fill_value, float) else array.dtype

    im_array = np.full((count, np.prod(image_shape)), dtype=dtype, fill_value=fill_value)
    im_array[:, pixel_index] = array.T
    # reshape data
    return np.reshape(im_array, (count, *image_shape))


def reshape_array_batch_from_coordinates(
    array: np.ndarray,
    image_shape: tuple[int, int],
    coordinates: np.ndarray,
    fill_value: int = 0,
    offset: int = 0,
):
    """Batch reshape image.

    Coordinates are used as-is after subtracting `offset` (default 0).
    """
    if array.ndim != 2:
        raise ValueError("Expected 2-D array.")
    n_features = array.shape[1]
    dtype = np.float32 if np.isnan(fill_value) else array.dtype
    im = np.full((n_features, *image_shape), fill_value=fill_value, dtype=dtype)
    try:
        im[:, coordinates[:, 1] - offset, coordinates[:, 0] - offset] = array.T
    except IndexError:
        im[:, coordinates[:, 0] - offset, coordinates[:, 1] - offset] = array.T
    return im


def get_coordinates_from_index(index: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert frame index to (y, x) coordinates.

    Returns an array of shape ``(n, 2)`` with ``(y, x)`` pairs, one row per index value.
    """
    index = np.asarray(index)
    # generate image shape
    index_im = reshape_array(index, shape, index)
    if shape[0] != index_im.shape[0]:
        raise ValueError("Image dimension 0 does not match that of the dataset")
    if shape[1] != index_im.shape[1]:
        raise ValueError("Image dimension 1 does not match that of the dataset")

    y_coordinates, x_coordinates = np.indices(index_im.shape)
    return np.c_[np.ravel(y_coordinates), np.ravel(x_coordinates)][index]


def colocalization(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Calculate degree of colocalization between two ion images.

    This implementation is nearly identical to that of METASPACE.

    Citation: Ovchinnikova et al. (2020) ColocML. https://doi.org/10.1093/bioinformatics/btaa085

    Parameters
    ----------
    img_a: np.ndarray
        first image
    img_b : np.ndarray
        second image

    Returns
    -------
    similarity : float
        similarity score between two images
    """
    return float(colocalization_matrix(np.stack([np.asarray(img_a), np.asarray(img_b)]))[0, 1])


def colocalization_matrix(images: np.ndarray, size: tuple[int, ...] = (3, 3)) -> np.ndarray:
    """
    Calculates level of colocalization between all pairs of images in a list of ion images.
    If many checks are needed, it is usually faster to generate the entire matrix than to do
    many separate calls to "colocalization".

    Citation: Ovchinnikova et al. (2020) ColocML. https://doi.org/10.1093/bioinformatics/btaa085

    Parameters
    ----------
    images : np.ndarray
        3D array of ion images with shape (n_images, height, width). Non-finite pixels are treated as zero.
    size : Tuple[int, ...]
        size of the median filter. The default (3, 3) uses a numba kernel, other sizes use scipy.

    Returns
    -------
    similarity_matrix : np.ndarray
        colocalization similarity matrix
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError("Expected 3D array with shape (n_images, height, width).")

    count = images.shape[0]
    if count == 0:
        return np.ones((0, 0))
    if count == 1:
        return np.ones((1, 1))

    if tuple(size) == (3, 3):
        from koyo._image_numba import prepare_colocalization_images

        flat_images = prepare_colocalization_images(np.ascontiguousarray(images, dtype=np.float64))
    else:
        from scipy.ndimage import median_filter

        flat_images = images.reshape((count, -1)).astype(np.float64)
        flat_images[~np.isfinite(flat_images)] = 0
        flat_images[flat_images < np.median(flat_images, axis=1, keepdims=True)] = 0
        flat_images = median_filter(flat_images.reshape(images.shape), (1, *size)).reshape((count, -1))
        norms = np.linalg.norm(flat_images, axis=1, keepdims=True)
        flat_images = np.divide(flat_images, norms, out=np.zeros_like(flat_images), where=norms > 0)
    return np.clip(flat_images @ flat_images.T, -1.0, 1.0)


def pearson_similarity(img_a: np.ndarray, img_b: np.ndarray, size: tuple[int, int] = (3, 3)) -> float:
    """Calculate degree of similarity between two images using Pearson correlation.

    Parameters
    ----------
    img_a : np.ndarray
        First image array.
    img_b : np.ndarray
        Second image array.
    size : tuple
        Size of the median filter.

    Returns
    -------
    score : float
        Result of linear regression after each image had median filter applied to it.

    """
    from scipy.ndimage import median_filter
    from scipy.stats import linregress

    if len(size) != 2:
        raise ValueError("Median filter expected 2-element tuple.")

    img_a = median_filter(img_a, size)
    img_b = median_filter(img_b, size)
    mask = (img_a > 0) & (img_b > 0)
    return linregress(img_a[mask], img_b[mask]).rvalue


def export_binary_png(path: PathLike, array: np.ndarray) -> None:
    """Export a 2D uint8 numpy array as a binary PNG without resizing.

    Parameters
    ----------
    path : PathLike
        Output PNG path.
    array : np.ndarray
        2D uint8 array. Non-zero values are exported as white, zero as black.
    """
    from PIL import Image

    if array.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {array.shape}")
    if array.dtype != np.uint8:
        raise TypeError(f"Expected uint8 array, got {array.dtype}")

    binary = np.where(array > 0, 255, 0).astype(np.uint8)
    img = Image.fromarray(binary, mode="L")
    img.save(path)
