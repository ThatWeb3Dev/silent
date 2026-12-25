#!/bin/bash
# Removes the app, its models and every piece of personal data. The source folder stays.
echo "This deletes SILENT, its models, your history, clips and personal model."
read -r -p "Type DELETE to continue: " a
[ "$a" = DELETE ] || { echo "Nothing was deleted."; exit 0; }
osascript -e 'tell application id "com.silent.app" to quit' >/dev/null 2>&1
rm -rf "$HOME/Applications/SILENT.app" "$HOME/Library/Application Support/SILENT"
defaults delete com.silent.app 2>/dev/null
for k in anthropic-api-key gemini-api-key; do security delete-generic-password -s com.silent.app -a "$k" >/dev/null 2>&1; done
tccutil reset Camera com.silent.app >/dev/null 2>&1
tccutil reset Accessibility com.silent.app >/dev/null 2>&1
echo "Done."
