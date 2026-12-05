# EASE release notes

## What's new in this version

- Updates come from the EASE page on GitHub (github.com/onbiggerthingsB/ease/releases). Double-click "Update EASE": it downloads the newest version by itself, checks Kerun's signature, and runs the same before/after measurement check before switching. If the laptop cannot reach GitHub, a zip saved in Downloads (from that page or from an email) still works as before.
- First install on a new laptop: the PowerShell block downloads EASE from GitHub by itself.
- New built-in test inputs: a public-domain NASA portrait and synthetic speech replace the earlier sample photo and voice clips, so the public code holds no private photo or recording. They are only used by the checks; your results are not affected.

## Also in this version (since the copy installed on Oct 27)

- One copy in C:\ProgramData\EASE for every account on the laptop, with "Start EASE", "Update EASE" and "Roll back EASE" icons, and one shared results folder (C:\ProgramData\EASE\data). Results from the earlier copy are copied in; nothing is overwritten.
- A cleaner page (participant, recordings, results), early warnings when a recording is too short or the face is not found often enough, and one verdict per channel (face: brow/forehead composite; voice: pitch). The previous scoring is still shown in the details, for comparison only.

## Do any measurements change?

No. Every existing measurement value stays exactly the same; the measurement code is unchanged, and every update checks this itself, on two built-in test clips, before switching to a new version.

For internal study-team research use only: the face (OpenFace 3.0) and voice (openSMILE) tools have non-commercial research licences.
