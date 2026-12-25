# Model research, December 2026

## Choice

SILENT uses the Auto-AVSR video-only model `LRS3_V_WER19.1` with its `lm_en_subword` transformer language model.

| Option | Open vocabulary | Weights to download | Fit for this Mac |
|---|---|---|---|
| **Auto-AVSR, 19.1% WER on LRS3** | Yes | Yes, 1.0 GB + 0.2 GB | Runs in plain PyTorch on the Apple GPU. Other projects report it working on M1, M3 and M5 Macs. **Chosen.** |
| Auto-AVSR 2025 checkpoint, 20.3% WER | Yes | Yes, 1.0 GB | Same network, no matching language model used, slightly weaker score |
| AV-HuBERT, video-only | Yes | Yes | One project reports that the repository is archived and depends on Python 3.8 and an old Fairseq |
| VALLR | Yes | Partly | In one M1 test it did worse than Auto-AVSR on full sentences |
| GRID and LipNet-style models | No, fixed phrases | Yes | Low error rates that apply only to a few dozen words |

WER is word error rate: the share of words that come out wrong. LRS3 is a benchmark made of TED talks.

## What to expect from silent mouthing

The published score comes from people speaking aloud, well lit, at conferences. One developer tested the same model on silent mouthing with an M1 MacBook Air (github.com/Aryan3212/lip-reading-lab):

| Model | Word error rate, 30 words |
|---|---|
| Untouched | 96.7% |
| After training on 101 clips | 13.3% |

That is one person and 30 words, so the exact figures will not carry over to you. The gap is why SILENT includes training. It follows that report's main finding, which was to freeze BatchNorm layers while training small LoRA adapters.

Many sounds look identical on the lips: p, b and m, for example, or f and v. Sentence context resolves some of these. No lip-reading model resolves all of them.

## Pipeline

1. AVFoundation captures 1280 × 720 video. The app keeps each frame until its tracking result returns, then draws both together.
2. MediaPipe Face Mesh finds 478 points. Its model ships inside the library, so tracking needs no download.
3. Eight stable points are matched to the average face the model was trained on. A 96 × 96 mouth patch is cut and resampled to 25 frames a second using real timestamps.
4. Lip movement, with head movement removed, decides when a sentence starts and ends.
5. While you speak, the encoder and a greedy decoder give a live guess. When you stop, a beam search with the language model gives the final sentence.
6. Word confidence combines the decoder's own probability with how far the other candidates agree. It ranks words by doubt and is not a calibrated probability.
7. Optional: a language model in Ollama on your Mac may swap look-alike words. A rewrite is rejected if it changes the sentence length, changes over a third of the words, or picks a word that would look different on the lips.

## Decisions that differ from the brief

- **A private pipe replaces the WebSocket.** Both ends are on one Mac. A pipe opens no port that another program could connect to.
- **Core ML is not used.** Beam search changes shape at every step, and personal training needs PyTorch.
- **OpenCV handles alignment and colour. AVFoundation handles the camera**, because it gives accurate timestamps and native permission handling.

## Licences

The Auto-AVSR network code is Apache 2.0. The model zoo's terms limit use to research, private study and non-commercial comparison. A commercial product would need a differently licensed model or permission from the authors and the dataset owners.

## Sources

- github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages
- github.com/mpc001/auto_avsr
- arxiv.org/abs/2303.14307
- github.com/Aryan3212/lip-reading-lab
- github.com/ahosseini06/silent-flow
- github.com/jzjzzzzzzz/lip-reading-ai
