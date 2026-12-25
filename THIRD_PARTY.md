# Third-party work in SILENT

| Part | Used for | Licence |
|---|---|---|
| Auto-AVSR weights `LRS3_V_WER19.1` and `lm_en_subword` (Ma et al., Imperial College London), downloaded at install | Lip reading | Research and non-commercial use, `licenses/Auto-AVSR-model-terms.txt` |
| ESPnet and Auto-AVSR network code, `engine/espnet`, and the unigram5000 tokenizer | Model definition | Apache 2.0 |
| SilentFlow by Ali Hosseini: `fast_beam.py`, `fast_step.py`, the trimmed `espnet` copy, and parts of `recognizer.py` | Fast beam search | MIT, `licenses/SilentFlow-MIT.txt` |
| lip-reading-lab by Aryan3212 | Training findings followed in `personalize.py`, no code copied | MIT |
| MediaPipe, including the copy in `web/vendor` | Face mesh | Apache 2.0 |
| PyTorch, OpenCV, SentencePiece | Inference and image work | BSD, Apache 2.0, Apache 2.0 |
| Inter, JetBrains Mono | Fonts | SIL Open Font License 1.1 |
| Portrait of astronaut Eileen Collins, NASA | Test image in `engine/tests/assets` | Public domain |
