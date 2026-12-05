# EASE release notes

## What's new in this version

- Stricter quality checks. The report now says a channel is "not evaluable" instead of giving a verdict when:
  - the description clip has almost no speech in it (under 2 seconds, for example a muted microphone). Under 5 seconds gives a warning. Before, a muted microphone produced pitch values of 0 and a normal-looking result.
  - the silent clip is shorter than 15 seconds. Under 18 seconds, or before and after clips of very different length, gives a warning.
  - the face is partly outside the picture in more than a quarter of the frames. Any frame like that gives a warning.
- Combining results with the REDCap self-report now keeps study IDs such as 001 as they are, so they match. Follow-up events and duplicate self-report rows are handled, and any ID that does not match is listed.
- The CSV download now has each channel's verdict from the report and the quality numbers behind the checks. Empty values are blank cells, never "nan".
- Wording: the bands a change is compared with are called rule-of-thumb bands; they are not established measurement-noise limits.
- When MediaPipe cannot read a few frames, the page says so instead of "could not run".
- If the page is refreshed or EASE is closed between the before and after recordings, typing the Participant ID offers the results already saved on this computer; "Load saved results" brings them back, so the before recording is not lost.
- While one recording is analyzed, the page shows which step it is on and for how long, and the other Analyze button and "Start over" wait until it is done.
- Easier to read: stronger text contrast, a visible focus outline for keyboard use, larger click targets, and plainer wording throughout.
- A second pitch tracker (SwiftF0) now also measures pitch on the description clip. It is a second opinion on pitch, not a new verdict: its numbers are in the report details and the CSV, and if it disagrees with the main pitch by more than 1 semitone the report says to read the pitch with care.

## Also new since the copy installed on Oct 27

- Updates come from the EASE page on GitHub (github.com/onbiggerthingsB/ease/releases). Double-click "Update EASE": it downloads the newest version by itself, checks Kerun's signature, and runs the same before/after measurement check before switching. If the laptop cannot reach GitHub, a zip saved in Downloads (from that page or from an email) still works.
- First install on a new laptop: the PowerShell block downloads EASE from GitHub by itself.
- Built-in test inputs: a public-domain NASA portrait and synthetic speech, so the public code holds no private photo or recording. They are only used by the checks.
- One copy in C:\ProgramData\EASE for every account on the laptop, with "Start EASE", "Update EASE" and "Roll back EASE" icons, and one shared results folder (C:\ProgramData\EASE\data). Results from the earlier copy are copied in; nothing is overwritten.
- A cleaner page (participant, recordings, results), early warnings when a recording is too short or the face is not found often enough, and one verdict per channel (face: brow/forehead composite; voice: pitch). The previous scoring is still shown in the details, for comparison only.

## Do any measurements change?

No existing measurement value changes for a normal recording. Every update checks this itself, on two built-in test clips, before switching to a new version. Two things are different:

- A recording with no speech at all now stores its pitch and voice-quality values as empty instead of 0.
- A report made again from earlier results can now say "not evaluable" where it gave a verdict before, if that earlier recording fails one of the new checks (for example a muted microphone). The scoring version shown in the report and the CSV is now v2-2026-12.

For internal study-team research use only: the face (OpenFace 3.0) and voice (openSMILE) tools have non-commercial research licences.
