"""PMFHL's halfword formats against the hardware's order (PCSX2's MMI.cpp):
in each doubleword two of LO's words, then HI's two. The lifted code's
runtime (ps2rt/lifted.h, MoveFromHiLo) follows the same interpreter, so a
wrong order here passed verification unnoticed."""

import types
import unittest

from ps2decomp.emu import Machine, _HANDLERS, _q_get


def run(fmt_name, lo_words, hi_words):
    machine = Machine(0x00100000, b"\0" * 16, 0x1000)
    machine.lo = lo_words[0] | lo_words[1] << 32
    machine.lo1 = lo_words[2] | lo_words[3] << 32
    machine.hi = hi_words[0] | hi_words[1] << 32
    machine.hi1 = hi_words[2] | hi_words[3] << 32
    _HANDLERS[fmt_name](machine, types.SimpleNamespace(rd=8, rs=0, rt=0))
    value = _q_get(machine, 8)
    return [(value >> (16 * i)) & 0xFFFF for i in range(8)]


class PmfhlTest(unittest.TestCase):
    LO = (0x00000001, 0x00000002, 0x00000005, 0x00000006)
    HI = (0x00000003, 0x00000004, 0x00000007, 0x00000008)

    def test_lh_takes_lo_words_then_hi_words(self):
        self.assertEqual(run("pmfhl.lh", self.LO, self.HI), [1, 2, 3, 4, 5, 6, 7, 8])

    def test_sh_saturates_in_the_same_order(self):
        lo = (0x00012345, 0xFFFF0000, 0x00000005, 0x00000006)       # 74565 -> 7FFF, -65536 -> 8000
        hi = (0x00000003, 0x00000004, 0x00000007, 0xFFFFFFFF)       # -1 -> FFFF
        self.assertEqual(run("pmfhl.sh", lo, hi), [0x7FFF, 0x8000, 3, 4, 5, 6, 7, 0xFFFF])


if __name__ == "__main__":
    unittest.main()
