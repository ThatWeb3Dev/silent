# Test report, 25 December 2026

Unless a section says otherwise, the tests ran in a Linux workspace with two CPU cores. That workspace could not reach the site that hosts the model weights and has no camera or Apple GPU.

## Not measured yet

- **Recognition accuracy.** No accuracy figure exists for SILENT. The real weights load and run, but have not been tried on real lips. CALIBRATION measures it on your own lips.
- **The interface.** The app compiles and opens on the owner's Mac. Its screens have not been checked yet.
- **Camera, permissions, Keychain, typing into other apps, floating window, spoken voice, and live calls to Claude and Gemini.**

## Passed

**Engine, 22 automated tests:**

- 478 points tracked on a face, with mouth opening and head roll measured correctly
- Mouth patches match the Auto-AVSR authors' cropping method to within 2 grey levels out of 255
- The same mouth gives nearly the same patch after the head moves and tilts
- Two seconds of video gives 50 model frames at 15, 24, 30 and 60 camera frames a second
- Speech start and end are found from lip movement; head movement alone triggers nothing; long speech is split
- The network has 250.4 million parameters, as published
- The fast decoder and language model steps give the same numbers as the original ESPnet modules
- Training lowers held-out loss on a small stand-in network, and deleting the personal model restores the original weights
- The local language model cannot rewrite a sentence beyond look-alike words
- The full engine process handles frames, a sentence, a correction, a calibration take and data deletion, and leaves no personal files behind
- No file imports an audio library

**App logic, 18 checks with the real Swift code:** history storage and search, Claude and Gemini request format and streaming, and the app's own engine link driving the real Python engine (60 of 60 frames tracked, one sentence found and decoded).

**Real talking video:** face tracked in 100% of 178 frames and 99.2% of 611 frames.

| Speed in the workspace, CPU only | Time |
|---|---|
| Face tracking and mouth crop, 1280 × 720 | 7 ms per frame |
| Live guess on 2 seconds of video | 486 ms |
| Live guess on 4 seconds of video | 730 ms |

Tests that use the lip-reading network ran with random weights, so they check the machinery and not the words.

## Measured on the owner's MacBook Air (M5, 16 GB, macOS 27.2.1)

The installer's self-test passed with the real weights on the Apple GPU. The input was noise, so these are speeds only.

| Step | Time |
|---|---|
| Load the 250M-parameter model | 2.2 s |
| Face tracking | 3.6 ms per frame |
| Final reading of 2 s of video | 205 ms |
| Final reading of 4 s of video | 293 ms |
| Final reading of 8 s of video | 922 ms |

## Known limits

- The training step's memory use on an 8 GB Mac is unknown. Another project trained the same size of adapter on one.
- English only, one face at a time.
- The app is signed for local use only. Sharing it with others would need an Apple Developer account.
