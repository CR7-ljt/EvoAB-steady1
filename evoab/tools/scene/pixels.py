"""Named model pixels at the boundary to row/column geometry arrays."""

from evoab.envs.protocol.contracts import RequestRejected


def image_size(shape) -> dict[str, int]:
    height, width = shape
    return {"width_px": int(width), "height_px": int(height)}


def row_col(pixel: object, shape) -> list[int]:
    """Validate one model pixel and convert once to native array indexing."""
    if not isinstance(pixel, dict) or set(pixel) != {"x_px", "y_px"}:
        raise RequestRejected("Each pixel must be an object with exactly x_px and y_px, not a positional pair")
    x, y = pixel["x_px"], pixel["y_px"]
    if type(x) is not int or type(y) is not int:
        raise RequestRejected("x_px and y_px must be integer pixel coordinates, not normalized coordinates")
    height, width = shape
    if not (0 <= x < width and 0 <= y < height):
        raise RequestRejected(f"Pixel outside image: require 0 <= x_px < {width} and 0 <= y_px < {height}")
    return [y, x]


def geometry_for_model(geometry: dict) -> dict:
    """Keep geometric results intact while naming their pixel coordinates."""
    result = {**geometry, "image_size": image_size(geometry["image_size"])}
    for key in ("input_pixels", "pixels"):
        if key in geometry:
            result[key] = [{"x_px": col, "y_px": row} for row, col in geometry[key]]
    return result
