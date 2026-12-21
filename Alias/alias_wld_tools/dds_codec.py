from __future__ import annotations

"""Small dependency-free DDS/DXT encoder used by the Blender level exporter.

Alias PC level textures use three mip levels and DXT1/DXT3 payloads.  Blender
ships without Pillow in many installations, so the add-on cannot rely on an
external image package merely to export a texture.  The encoder favors
predictability and format correctness over heroic compression quality.
"""

from dataclasses import dataclass
import math
import struct
from typing import Iterable, Sequence


class DdsEncodeError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class EncodedTexture:
    dds: bytes
    format_label: str
    width: int
    height: int
    mip_count: int


def _clamp_byte(value: float | int) -> int:
    return max(0, min(255, int(round(float(value)))))


def _rgb_to_565(rgb: Sequence[int]) -> int:
    red, green, blue = (_clamp_byte(value) for value in rgb[:3])
    return ((red * 31 + 127) // 255) << 11 | ((green * 63 + 127) // 255) << 5 | ((blue * 31 + 127) // 255)


def _rgb_from_565(value: int) -> tuple[int, int, int]:
    red = (value >> 11) & 0x1F
    green = (value >> 5) & 0x3F
    blue = value & 0x1F
    return (
        (red << 3) | (red >> 2),
        (green << 2) | (green >> 4),
        (blue << 3) | (blue >> 2),
    )


def _palette(c0: int, c1: int) -> tuple[tuple[int, int, int], ...]:
    p0 = _rgb_from_565(c0)
    p1 = _rgb_from_565(c1)
    return (
        p0,
        p1,
        tuple((2 * p0[channel] + p1[channel] + 1) // 3 for channel in range(3)),
        tuple((p0[channel] + 2 * p1[channel] + 1) // 3 for channel in range(3)),
    )


def _choose_endpoints(block: Sequence[tuple[int, int, int, int]]) -> tuple[int, int]:
    colors = [pixel[:3] for pixel in block]
    minimum = [min(color[channel] for color in colors) for channel in range(3)]
    maximum = [max(color[channel] for color in colors) for channel in range(3)]

    # Select endpoints along the channel with the widest spread.  This simple
    # range-axis fit is much less noisy than selecting only the darkest and
    # brightest pixels, while remaining quick enough for Blender's Python.
    axis = max(range(3), key=lambda channel: maximum[channel] - minimum[channel])
    low = min(colors, key=lambda color: (color[axis], sum(color)))
    high = max(colors, key=lambda color: (color[axis], sum(color)))
    c0 = _rgb_to_565(high)
    c1 = _rgb_to_565(low)

    if c0 == c1:
        if c0 < 0xFFFF:
            c0 += 1
        elif c1 > 0:
            c1 -= 1
    if c0 < c1:
        c0, c1 = c1, c0
    return c0, c1


def _encode_color_block(block: Sequence[tuple[int, int, int, int]]) -> bytes:
    if len(block) != 16:
        raise DdsEncodeError("a DXT color block must contain sixteen pixels")
    c0, c1 = _choose_endpoints(block)
    palette = _palette(c0, c1)
    selector_bits = 0
    for index, pixel in enumerate(block):
        red, green, blue = pixel[:3]
        selector = min(
            range(4),
            key=lambda item: (
                (red - palette[item][0]) ** 2
                + (green - palette[item][1]) ** 2
                + (blue - palette[item][2]) ** 2
            ),
        )
        selector_bits |= selector << (index * 2)
    return struct.pack("<HHI", c0, c1, selector_bits)


def _encode_alpha_block_dxt3(block: Sequence[tuple[int, int, int, int]]) -> bytes:
    alpha_bits = 0
    for index, pixel in enumerate(block):
        nibble = (_clamp_byte(pixel[3]) * 15 + 127) // 255
        alpha_bits |= nibble << (index * 4)
    return alpha_bits.to_bytes(8, "little")


def _sample_block(
    pixels: Sequence[tuple[int, int, int, int]], width: int, height: int, left: int, top: int
) -> list[tuple[int, int, int, int]]:
    result: list[tuple[int, int, int, int]] = []
    for local_y in range(4):
        y = min(height - 1, top + local_y)
        for local_x in range(4):
            x = min(width - 1, left + local_x)
            result.append(pixels[y * width + x])
    return result


def _encode_level(
    pixels: Sequence[tuple[int, int, int, int]], width: int, height: int, format_label: str
) -> bytes:
    output = bytearray()
    for top in range(0, height, 4):
        for left in range(0, width, 4):
            block = _sample_block(pixels, width, height, left, top)
            if format_label == "DXT3":
                output.extend(_encode_alpha_block_dxt3(block))
            output.extend(_encode_color_block(block))
    return bytes(output)


def _downsample(
    pixels: Sequence[tuple[int, int, int, int]], width: int, height: int
) -> tuple[list[tuple[int, int, int, int]], int, int]:
    new_width = max(1, width // 2)
    new_height = max(1, height // 2)
    result: list[tuple[int, int, int, int]] = []
    for y in range(new_height):
        for x in range(new_width):
            samples = []
            for source_y in (min(height - 1, y * 2), min(height - 1, y * 2 + 1)):
                for source_x in (min(width - 1, x * 2), min(width - 1, x * 2 + 1)):
                    samples.append(pixels[source_y * width + source_x])
            result.append(
                tuple((sum(sample[channel] for sample in samples) + 2) // 4 for channel in range(4))
            )
    return result, new_width, new_height


def _dds_header(width: int, height: int, format_label: str, mip_count: int, linear_size: int) -> bytes:
    if format_label not in {"DXT1", "DXT3"}:
        raise DdsEncodeError(f"unsupported DDS format {format_label}")
    header = bytearray(128)
    header[:4] = b"DDS "
    struct.pack_into("<I", header, 4, 124)
    # CAPS | HEIGHT | WIDTH | PIXELFORMAT | LINEARSIZE | MIPMAPCOUNT
    struct.pack_into("<I", header, 8, 0x000A1007)
    struct.pack_into("<I", header, 12, height)
    struct.pack_into("<I", header, 16, width)
    struct.pack_into("<I", header, 20, linear_size)
    # Retail Alias DDS files store one here even though DDSD_DEPTH is clear.
    struct.pack_into("<I", header, 24, 1)
    struct.pack_into("<I", header, 28, mip_count)
    struct.pack_into("<I", header, 76, 32)
    # Alias uses 0x5 for both DXT1 and DXT3 pixel-format flags.
    struct.pack_into("<I", header, 80, 0x5)
    header[84:88] = format_label.encode("ascii")
    # TEXTURE | COMPLEX | MIPMAP, matching the retail level textures.
    struct.pack_into("<I", header, 108, 0x00401008)
    return bytes(header)


def encode_dds(
    pixels: Sequence[tuple[int, int, int, int]],
    width: int,
    height: int,
    format_label: str,
    *,
    mip_count: int = 3,
) -> EncodedTexture:
    width = int(width)
    height = int(height)
    format_label = str(format_label).upper()
    if width <= 0 or height <= 0:
        raise DdsEncodeError("texture dimensions must be positive")
    if width & (width - 1) or height & (height - 1):
        raise DdsEncodeError("Alias level textures must use power-of-two dimensions")
    if len(pixels) != width * height:
        raise DdsEncodeError("pixel count does not match texture dimensions")
    if format_label not in {"DXT1", "DXT3"}:
        raise DdsEncodeError("custom level textures must use DXT1 or DXT3")

    maximum_mips = int(math.floor(math.log2(max(width, height)))) + 1
    mip_count = max(1, min(int(mip_count), maximum_mips))
    levels: list[bytes] = []
    current_pixels = list(pixels)
    current_width = width
    current_height = height
    for level in range(mip_count):
        levels.append(_encode_level(current_pixels, current_width, current_height, format_label))
        if level + 1 < mip_count:
            current_pixels, current_width, current_height = _downsample(
                current_pixels, current_width, current_height
            )
    dds = _dds_header(width, height, format_label, mip_count, len(levels[0])) + b"".join(levels)
    return EncodedTexture(dds, format_label, width, height, mip_count)


def has_transparency(pixels: Iterable[tuple[int, int, int, int]], threshold: int = 254) -> bool:
    return any(pixel[3] < threshold for pixel in pixels)
