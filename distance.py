"""
Distance estimation using basic pinhole camera geometry:

    distance = (real_world_size * focal_length_in_pixels) / size_in_pixels

Nothing fancy - no stereo, no depth network, just similar triangles. Good
enough to get a rough "how far away is this" number, which is what the task
asks for. It's not going to be precise to the centimeter, and it assumes the
object isn't occluded/cut off at the edge of the frame.
"""

# roughly how big these things are in real life, in meters
OBJECT_SIZES = {
    "cone": 0.7,
    "barrier": 1.0,
    "stop sign": 0.75,
    "person": 1.7,
    "car": 1.8,       # using width here, cars vary less in width than height across views
    "truck": 2.5,
    "bus": 3.0,
}
# which dimension of the box to use for each class (some are more reliable
# measured by height, others by width depending on typical viewing angle)
USE_WIDTH_FOR = {"car", "truck", "bus", "stop sign"}


def estimate_focal_length(image_width, fov_degrees=70):
    # rough estimate assuming a typical dashcam-ish field of view if we don't
    # have real camera specs. focal_length_px = (width/2) / tan(fov/2)
    import math
    return (image_width / 2) / math.tan(math.radians(fov_degrees) / 2)


def calibrate_focal_length(pixel_size, known_distance_m, known_real_size_m):
    """If you have one reference photo (known object at a known distance),
    this backs out a better focal length estimate than the generic FOV guess.
    """
    return (pixel_size * known_distance_m) / known_real_size_m


def get_distance(class_name, box, focal_length_px):
    """box = (x1, y1, x2, y2) in pixels"""
    class_name = class_name.lower()
    real_size = OBJECT_SIZES.get(class_name, 1.0)  # fallback guess for unknown classes

    x1, y1, x2, y2 = box
    if class_name in USE_WIDTH_FOR:
        pixel_size = max(x2 - x1, 1)
    else:
        pixel_size = max(y2 - y1, 1)

    return round((real_size * focal_length_px) / pixel_size, 2)
