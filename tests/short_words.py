"""Generate synthetic speech locally with espeakng-loader. No cloud calls."""
import ctypes as c
import sys
import wave
from pathlib import Path

import espeakng_loader as loader

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
lib = loader.load_library()
rate = lib.espeak_Initialize(2, 0, str(loader.get_data_path()).encode(), 0)
samples = bytearray()


@c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
def collect(data, size, _events):
    if data and size:
        samples.extend(c.string_at(data, 2 * size))
    return 0


lib.espeak_SetSynthCallback(collect)
words = {
    "en": "hi yes no okay stop wait two ten bye why help next",
    "hi": "हाँ ना जी ठीक",
    "ta": "ஆம் சரி",
    "te": "సరే కాదు",
}
for lang, items in words.items():
    if lib.espeak_SetVoiceByName(lang.encode()):
        raise RuntimeError(lang)
    for word in items.split():
        for speed in (140, 195, 255):
            lib.espeak_SetParameter(1, speed, 0)
            samples.clear()
            raw = word.encode()
            if lib.espeak_Synth(raw, len(raw) + 1, 0, 1, 0, 1, None, None) or not samples:
                raise RuntimeError(word)
            with wave.open(str(out / f"{lang}-{word}-{speed}.wav"), "wb") as f:
                f.setparams((1, 2, rate, 0, "NONE", ""))
                f.writeframes(samples)
