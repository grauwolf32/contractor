"""Format and decode bounds for native model inputs."""

from io import BytesIO

from PIL import Image, UnidentifiedImageError

from contractor_runtime.core.input_errors import ToolInputError

IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg"})
MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 4_000_000
MAX_IMAGE_DIMENSION = 4096


def validate_image(data: bytes, media_type: str) -> tuple[int, int]:
    """Decode off-loop with Pillow's format checks and decompression protections intact."""
    expected = {"image/png": "PNG", "image/jpeg": "JPEG"}[media_type]
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            width, height = image.size
            if (
                image.format != expected
                or width < 1
                or height < 1
                or max(width, height) > MAX_IMAGE_DIMENSION
                or width * height > MAX_IMAGE_PIXELS
                or getattr(image, "n_frames", 1) != 1
            ):
                raise ToolInputError("Image format, dimensions or frame count is unsupported")
            image.verify()
        del image
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as decoded:
            decoded.load()
        return width, height
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        SyntaxError,
        ValueError,
    ):
        raise ToolInputError("Image is invalid or exceeds supported decode bounds") from None
