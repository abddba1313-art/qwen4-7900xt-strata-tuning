# -*- coding: utf-8 -*-
"""ring_ab.py - prefill-oriented sweep of STRATA_PREFILL_RING (128/192/256/384) vs base.

Delegates to wmma_ab's harness; 3 seeds x 2 rounds.
usage: python -X utf8 ring_ab.py [--port 8097] [--rounds 2]
"""
import sys
import wmma_ab as W

W.PREFIX = "ringab"
W.SEEDS = [11, 12, 13]
W.ARMS = [
    ("base", W.EXE_PROD, {}),
    ("r128", W.EXE_PROD, {"STRATA_PREFILL_RING": "128"}),
    ("r192", W.EXE_PROD, {"STRATA_PREFILL_RING": "192"}),
    ("r256", W.EXE_PROD, {"STRATA_PREFILL_RING": "256"}),
    ("r384", W.EXE_PROD, {"STRATA_PREFILL_RING": "384"}),
]
W.main()
