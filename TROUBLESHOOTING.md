# Troubleshooting

**The installer stopped.** The last lines say why, and the full log is `install-log.txt` in this folder. Most problems are a lost connection: run the installer again and it resumes.

**"Install SILENT.command" cannot be opened.** macOS blocks scripts it has not seen before. Use the Terminal line in the README instead of double-clicking.

**The camera does not start.** Open System Settings > Privacy & Security > Camera and turn SILENT on, then reopen the app. If another app is using a different camera, choose yours in SETTINGS.

**It reads the wrong words.** Calibrate first. Then check the hints under the video: too far, turned away, poor light. If CAMERA shows fewer than 19 FPS, add light, because the camera slows down in the dark and lip movements blur.

**It starts reading when I am not speaking, or misses the start.** Repeat the "Rest your lips" step in CALIBRATION. It sets the movement level that counts as speech.

**It cuts my sentence in two.** Raise "End a sentence after" in SETTINGS. Sentences longer than 12 seconds are always split.

**Training was discarded.** The new model did not read the held-out clips better, so SILENT kept the old one. Add 20 or more clips in good light and train again.

**Training is slow or the Mac feels slow.** Training uses the GPU and several gigabytes of memory. Close other heavy apps. You can cancel safely and nothing is lost.

**Insert does nothing.** Allow SILENT under Privacy & Security > Accessibility. After reinstalling, macOS treats it as a new app: remove SILENT from that list with the minus button, then add it again.

**macOS asks for my password to use a saved API key.** This happens after a reinstall, for the same reason. Choose Always Allow.

**"The recognition engine stopped."** Reopen the app. If it repeats, open `~/Library/Application Support/SILENT/engine.log`; the last lines name the problem.

**Remove everything.** Run `Uninstall SILENT.command`.
