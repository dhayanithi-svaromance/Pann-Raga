"""
Standalone CREPE pitch-extraction worker — run as a SUBPROCESS, never imported.

Two reasons this is a separate process invoked by file path (not `-m`):

1. TensorFlow/Keras must be imported *before* numba/sklearn or the interpreter
   aborts (C++ terminate). Importing the `pann_engine` package would pull in
   sklearn first, so we run this file directly with no package import.
2. If CREPE/TF ever crashes, it dies in this child process — the Streamlit app
   stays up and the caller falls back to parselmouth.

Usage:
    python _crepe_worker.py <in_audio> <out_npz> <sr> <step_ms>
Writes an .npz with arrays: times, freqs, confidence (raw CREPE output).
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main():
    if len(sys.argv) != 5:
        sys.stderr.write("usage: _crepe_worker.py <in> <out> <sr> <step_ms>\n")
        return 2
    in_path, out_path, sr, step_ms = sys.argv[1:5]

    import tensorflow  # noqa: F401  — MUST be first
    import crepe
    import numpy as np
    import librosa

    y, _ = librosa.load(in_path, sr=int(sr), mono=True)
    times, freqs, confidence, _ = crepe.predict(
        y, int(sr), viterbi=True, step_size=int(step_ms), verbose=0
    )
    np.savez(out_path, times=times, freqs=freqs, confidence=confidence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
