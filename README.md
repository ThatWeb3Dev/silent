# SILENT

Speak without making a sound. SILENT watches your lips through the Mac's camera and turns what you mouth into English text. It has no microphone code, and lip reading works offline once installed.

**Try the lip tracking in your browser:** https://silent-speech-xi.vercel.app (tracking only; reading words needs the Mac app)

## Before you start

You need a Mac with Apple Silicon, macOS 14 or later, about 5 GB of free space, and an internet connection for the first install.

Expect mistakes at first. The model learned from people speaking aloud, and silent mouthing looks different. Calibration trains it on your own lips, and that step matters more than any other setting.

## Install

1. Open **Terminal** (press ⌘Space, type Terminal, press Return).
2. Paste this line and press Return:

       mkdir -p ~/Applications/SILENT && curl -L https://github.com/ThatWeb3Dev/silent/archive/refs/heads/main.tar.gz | tar xz --strip-components=1 -C ~/Applications/SILENT && bash ~/Applications/SILENT/"Install SILENT.command"

   If you already have the folder, `bash ~/Applications/SILENT/"Install SILENT.command"` is enough.
3. If a window offers to install Apple's command line tools, click Install, wait for it to finish, and repeat step 2.

The installer downloads the AI libraries and a 1.2 GB model, builds the app, tests it, and opens it. If your connection drops, run the same line again and it resumes.

The app is saved as `SILENT.app` in the Applications folder inside your home folder.

## First run

1. Allow the camera when macOS asks.
2. Open **CALIBRATION**. Turn on "Keep my mouth clips on this Mac for training", press Begin, and hold your lips still for three seconds.
3. Mouth each sentence. Press Space to start and Space again when you finish.
4. After the first 25 sentences, press **Train my lips**. Leave the Mac plugged in and open until it finishes.
5. Read the result it shows. It compares word errors before and after on clips it never trained on, and keeps the new model only if it did better.

Add more sentences on other days and train again. Aim for about 100.

**For better reading:** put a light in front of you, face the camera, sit about an arm's length away, and mouth whole sentences at your normal pace. Single words are the hardest thing to lip-read.

## Using it

| You want to | Do this |
|---|---|
| Read your lips | Open LIVE and start mouthing. A sentence ends when your lips rest for 0.8 seconds. |
| Fix a word | Click a cyan word for other readings, or point at the sentence and press Fix. |
| Type into another app | Click into that app, mouth a sentence, press ⌥⌘Return. |
| Start or pause from any app | ⌥⌘S |
| Ask Claude or Gemini | Add a key in SETTINGS, press Ask AI, mouth a question, check the text, press Send. |
| Hide the preview | Invisible. The camera indicator stays on. |
| Keep a small window on top | Float |
| See only lips and text | Focus |
| Inspect what the model sees | Diagnostics |

Confident words are white. Uncertain words are cyan, with other readings in grey beneath them.

Typing into other apps needs Accessibility permission: System Settings > Privacy & Security > Accessibility > SILENT.

Pause turns the camera off completely.

## Privacy

- Video stays in memory and is dropped once a sentence is read.
- If you allow clip saving, SILENT stores small grayscale crops of your mouth with their text. It never stores your whole face.
- Everything lives in `~/Library/Application Support/SILENT`. SETTINGS deletes your clips, lip profile and personal model. HISTORY deletes your transcripts.
- API keys are kept in the macOS Keychain.
- The only thing sent online is text you press Send on, and it goes to the AI service you picked.

## Licence limits

The pretrained weights are for research and non-commercial use. You can use SILENT yourself. You cannot sell it or build a business on it with this model. See [THIRD_PARTY.md](THIRD_PARTY.md).

## For developers

- `App/Sources`: SwiftUI app. Open `SILENT.xcodeproj` in Xcode 16 or later, or run `scripts/build_app.sh`.
- `engine`: Python engine. The app runs it as a child process and talks to it through a pipe, so no network port is opened.
- `web`: the website, a static page with lip tracking in the browser. Deploy it with `web` as the root directory and no build step.
- Run the installer once before building in Xcode, because the app uses the Python environment and model it installs.
- Engine tests: `cd engine && uv run --group dev pytest tests`
- Measure your own accuracy: `"$HOME/Library/Application Support/SILENT/venv/bin/python3" engine/evaluate.py --mine`

More: [troubleshooting](TROUBLESHOOTING.md), [model research](docs/RESEARCH.md), [test report](docs/TEST_REPORT.md).
