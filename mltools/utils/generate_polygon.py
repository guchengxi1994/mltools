"""This script is used to generate white(255,255,255)
polygons/rectangles in images
------
这个脚本是用来在图形中绘制纯白色多边形的（用于增广中的crop）
"""

import random

import numpy as np
from skimage.draw import polygon
from skimage.morphology import convex_hull_image


def _get_start_coords(img_shape, start_point):
    """Helper function to determine starting coordinates."""
    if start_point is None:
        start_x = random.randint(0, int(0.5 * img_shape[0]))
        start_y = random.randint(0, int(0.5 * img_shape[1]))
    else:
        start_x = (
            start_point[0]
            if start_point[0] < 0.5 * img_shape[0]
            else int(0.5 * img_shape[0])
        )
        start_y = (
            start_point[1]
            if start_point[1] < 0.5 * img_shape[1]
            else int(0.5 * img_shape[1])
        )
    return start_x, start_y


def generate_polygon(
    img_shape: tuple,
    start_point: tuple = None,
    convex_hull: bool = False,
    polygon_point_count: int = None,
):
    """Generate a polygon mask."""
    points = (
        random.randint(4, 10) if polygon_point_count is None else polygon_point_count
    )
    mask = np.zeros(img_shape, dtype=np.uint8)

    start_x, start_y = _get_start_coords(img_shape, start_point)

    # Generate row and column coordinates correctly
    y_coords = np.random.randint(start_y, img_shape[1], points)
    x_coords = np.random.randint(start_x, img_shape[0], points)

    rr, cc = polygon(y_coords, x_coords)  # Correct order: rows, columns
    mask[rr, cc] = 255

    if convex_hull:
        mask = convex_hull_image(mask, tolerance=0.2)
        mask = (mask * 255).astype(np.uint8)

    return mask


def generate_rectangle(img_shape: tuple, start_point: tuple = None):
    """Generate a rectangle mask."""
    mask = np.zeros(img_shape, dtype=np.uint8)

    start_x, start_y = _get_start_coords(img_shape, start_point)

    rect_height = random.randint(1, max(1, int(0.5 * img_shape[0])))  # Avoid 0 height
    rect_width = random.randint(1, max(1, int(0.5 * img_shape[1])))  # Avoid 0 width

    # Ensure the rectangle does not exceed image boundaries
    end_x = min(start_x + rect_height, img_shape[0])
    end_y = min(start_y + rect_width, img_shape[1])

    mask[start_x:end_x, start_y:end_y] = 255

    return mask
