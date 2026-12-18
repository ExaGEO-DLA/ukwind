"""Minimal GRIB2 header parsing, enough to index a remote file without ecCodes.

Only sections 0-4 are read: they hold the message length, reference time, grid size,
parameter, level and lead time, and fit in the first few hundred bytes of a message.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from datetime import datetime

INDICATOR_LENGTH = 16
TIME_UNIT_MINUTES = {0: 1, 1: 60, 2: 1440}


@dataclass(frozen=True)
class Header:
    length: int
    discipline: int
    ref_time: datetime
    nx: int
    ny: int
    category: int
    number: int
    template: int  # product definition template: 0 instantaneous, 8 statistically processed
    surface: int  # type of first fixed surface: 1 ground, 100 isobaric (Pa), 103 height (m)
    level: float  # NaN when the surface has no value
    step: int  # minutes from ref_time to the valid time (the end of the interval for template 8)

    @property
    def key(self) -> tuple[int, int, int, int, int]:
        return (self.discipline, self.category, self.number, self.template, self.surface)


def _signed(data: bytes) -> int:
    """GRIB2 signed integers use sign and magnitude, not two's complement."""
    value = int.from_bytes(data, "big")
    sign_bit = 1 << (8 * len(data) - 1)
    return -(value & ~sign_bit) if value & sign_bit else value


def _level(scale: int, value: bytes) -> float:
    if scale == 0xFF or value == b"\xff" * 4:
        return math.nan
    return _signed(value) / 10.0 ** _signed(bytes([scale]))


def parse_header(buf: bytes) -> Header | None:
    """Parse the message starting at `buf[0]`; None if `buf` stops before section 4 ends."""
    if len(buf) < INDICATOR_LENGTH:
        return None
    if buf[:4] != b"GRIB" or buf[7] != 2:
        raise ValueError(f"not a GRIB2 message: {buf[:8]!r}")
    length = struct.unpack_from(">Q", buf, 8)[0]
    pos = INDICATOR_LENGTH
    ref_time = None
    nx = ny = 0
    while True:
        if pos + 5 > len(buf):
            return None
        size, number = struct.unpack_from(">IB", buf, pos)
        if pos + size > len(buf):
            return None
        section = buf[pos : pos + size]
        if number == 1:
            ref_time = datetime(*struct.unpack_from(">HBBBBB", section, 12))
        elif number == 3:
            nx, ny = struct.unpack_from(">II", section, 30)
        elif number == 4:
            template = struct.unpack_from(">H", section, 7)[0]
            step = _signed(section[18:22]) * TIME_UNIT_MINUTES[section[17]]
            if template == 8:
                step += _signed(section[49:53]) * TIME_UNIT_MINUTES[section[48]]
            return Header(
                length=length,
                discipline=buf[6],
                ref_time=ref_time,
                nx=nx,
                ny=ny,
                category=section[9],
                number=section[10],
                template=template,
                surface=section[22],
                level=_level(section[23], section[24:28]),
                step=step,
            )
        elif number > 4:
            raise ValueError("GRIB2 message has no product definition section")
        pos += size
