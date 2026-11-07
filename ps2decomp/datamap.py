"""The main executable's data sections, for the code that reads tables in them.

The analysis and the lifter see only the executable section's bytes. A
switch's jump table is often not there: GCC puts it in .rodata (Dirge of
Cerberus: all 198 of its switches), and without the table the switch's
cases were never found - each one a stop at run time, as "code no function
covers". ElfFile.load records an executable's allocated sections here, and
analysis.jump_table reads a table outside the code from them.
"""

from __future__ import annotations

import struct

_SEGMENTS: list = []          # [(address, bytes)]


def add(address: int, data: bytes) -> None:
    """Records a data section at `address` (once)."""
    for start, existing in _SEGMENTS:
        if start == address and len(existing) == len(data):
            return
    _SEGMENTS.append((address, data))


def word(address: int):
    """The 32-bit word at `address` in a recorded section, or None."""
    for start, data in _SEGMENTS:
        if start <= address and address + 4 <= start + len(data):
            return struct.unpack_from("<I", data, address - start)[0]
    return None
