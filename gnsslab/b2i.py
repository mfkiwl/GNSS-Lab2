"""Stage 22: BeiDou B2I – signal constants.

Not yet checked against its own document (BDS-SIS-ICD-2.1, China Satellite Navigation
Office, November 2016) nor with a real signal. That B2I has the ranging code and the message of
B1I, and that only BeiDou-2 sends it, is general knowledge about the signal; the T_GD2 of the
clock is in the documents of B1I and B3I, the same numbers in the messages.

B2I is sent by the BeiDou-2 satellites (MEO, IGSO and GEO, C01–C18) on 1207.14 MHz, the
carrier of Galileo E5b and BeiDou B2b. BeiDou-3 (from C19 on) sends B2b there instead.
Everything but the carrier is that of B1I: BPSK, 2.046 Mcps, 2046 chips (1 ms), the same
ranging code per satellite, the D1 message (50 bit/s with the 20-bit Neumann-Hoffman
code) from MEO/IGSO and D2 (500 bit/s) from the GEOs.

Clock. a0 refers to B3I; a B2I pseudorange takes off T_GD2 (B1I: T_GD1).

Band. One recording of the E5b band holds E5b, B2b and B2I. The main lobe of B2I is
4 MHz wide and lies in the middle of it.
"""

from __future__ import annotations

from .b1i import (BIT_MS, CODE_LEN, F_CHIP, NH, NH_SIGN, PERIOD_MS, PERIOD_S,  # noqa: F401
                  b1i_code as code, is_geo, replicas, sampled_code)
from .e5b import F_E5B

F_B2I = F_CARRIER = F_E5B       # 1207.14 MHz = 118 · 10.23 MHz
PPM_REF = F_CARRIER
PRNS = tuple(range(1, 19))      # BeiDou-2


def acq_params(fs: float = 10e6, ms: int = 20, **kw):
    """Acquisition settings for B2I: 1 ms blocks summed non-coherently, as B1I."""
    from .acquisition import AcqParams
    kw.setdefault("prns", PRNS)
    return AcqParams(fs=fs, ms=ms, system="b2i", **kw)
