# Kokoro model code (vendored)

The model definition from [kokoro](https://github.com/hexgrad/kokoro) 0.9.4 by hexgrad, Apache License 2.0 (`LICENSE`). Only the network (`KModel`) is used, by `scripts/speech_worker.py` on the GPU; text-to-phoneme conversion runs in the app with misaki. The package itself is not installed because it requires Python < 3.13 and pulls in misaki's espeak-ng (GPL) fallback.
