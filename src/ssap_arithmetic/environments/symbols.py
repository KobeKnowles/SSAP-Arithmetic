"""The symbols a cell or an utterance holds.

0-127 are the ASCII characters. EMPTY is an empty cell, never stored; PAD pads utterances, and is
never written to a cell. An empty cell, a space (32) and PAD are three different symbols.

The vocabulary (models/vocabulary.py) carries on from here: OBS, UTT, BOS, EOS and ACT at
130-134, and 135-255 reserved for further special tokens, so every token fits in a byte.
"""

EMPTY = 128
PAD = 129
