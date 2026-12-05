#!/usr/bin/env python3
"""EASE RA verbatim script card -> RTF -> .docx (Times New Roman, 13pt body).

Two SEPARATE clips per timepoint: a ~20-s SILENT clip (face) then a DESCRIPTION clip
(describe the 6 OASIS images, voice). FOUR clips per session. Pre -> massage video -> post.
OS-agnostic ("laptop" + "camera app"); recordings done in the participant's own camera app,
Zoom for supervision, uploads to a Dropbox folder. Image instruction = describe BOTH content
and feeling (modeled on Abbas et al. 2021, the OASIS spoken-description + voice-biomarker
precedent). No speech-coaching (it would
bias the voice markers). Massage video ~7:40."""

BLOCKS = [
    ("title", "RA Verbatim Script Card — EASE Affect-Marker Session"),
    ("subtitle", "Pre → massage → post  ·  Laptop camera-app recording, Zoom supervision  ·  4 clips per session"),

    ("instr", "Read bold lines aloud; italics are for YOU. Stay neutral (no “good”/“nice”). Give instructions BEFORE "
              "“hit record.” FOUR clips/session: a ~20-s SILENT clip (→ face) + a DESCRIPTION clip (→ voice) per "
              "timepoint. Same six OASIS images, same order, pre and post."),
    ("instr", "BEFORE the session: send her the Dropbox link; have the video (share WITH SOUND) and the 6 images "
              "(fixed order) ready to screen-share."),
    ("instr", "At a glance: setup → PRE (silent + description clip) → ~7–8 min meditation + massage video → "
              "POST (silent + description clip) → upload all four to Dropbox → close."),
    ("instr", "MIC & CAMERA by step (recordings use her CAMERA APP; her Zoom mic is separate).  "
              "SETUP: her mic ON, yours ON.  SILENT CLIP: her Zoom video + mic OFF, she’s silent; YOUR mic OFF.  "
              "DESCRIPTION CLIP: her Zoom video + mic OFF while she talks; YOUR mic OFF — advance images silently.  "
              "MEDITATION/MASSAGE VIDEO: her Zoom video + mic ON; your camera ON, your mic MUTED (unmute only to help).  "
              "Rule: during any recording, only HER voice should be present."),

    ("heading", "Opening / opt-in"),
    ("spoken", "Hi [name], thanks for being here. Today is the optional recording part of the study. With your "
               "permission, you’ll record a few short videos of yourself on your own laptop and upload them securely. "
               "Your face and voice will be in them. This part is completely optional — you can say no and still stay "
               "fully in the study. Would you like to take part today?"),
    ("instr", "If she declines: note the decline in your study log, then —"),
    ("spoken", "That’s completely fine, thank you. It doesn’t affect anything else in the study."),
    ("instr", "If she agrees, continue."),

    ("heading", "Setup  (verify each on your Zoom screen before recording)"),
    ("spoken", "First, please take out any earbuds or headphones and don’t use them for the rest of the session — "
               "they get in the way of the ear massage and change the sound."),
    ("spoken", "Also, if you wear glasses, please take them off for the session — the frames cover your eyebrows on "
               "camera and get in the way of the ear massage. You’ll still be able to see the pictures and the video; "
               "just let me know if anything looks too blurry without them."),
    ("spoken", "Prop your laptop at about eye level so I can see your head and shoulders, with the light in front of "
               "you rather than behind. If there’s a bright window behind you, let’s turn so it’s facing you."),
    ("spoken", "Now open your laptop’s camera app, and make sure it’s set to VIDEO mode, not photo mode."),
    ("spoken", "In the camera app’s settings, please turn off any filters, effects, “beauty” mode, or background "
               "blur — these smooth out the very expressions we measure. Can you check there are none on? … Perfect."),
    ("spoken", "Let’s put the windows side by side: Zoom on one side and your camera app on the other, so you can "
               "see both."),
    ("spoken", "One important thing: your laptop can’t record in the camera app and run your Zoom video at the same "
               "time, so when you record you’ll TURN YOUR ZOOM VIDEO OFF. You’ll turn it back on for the massage so "
               "I can see you. I’ll tell you each time."),
    ("instr", "Confirm: camera app open in VIDEO mode, effects off, windows side-by-side, Dropbox link received."),

    ("heading", "Task brief"),
    ("spoken", "Here’s how this works. You’ll make two short recordings, then follow a short guided ear massage, then "
               "make the same two recordings again. There are no right or wrong answers — just be yourself and speak "
               "naturally. I’ll guide you through each step."),

    ("heading", "PART 1 — Before the massage"),

    ("heading", "Part 1a — Silent clip  (→ face)"),
    ("spoken", "First a short silent recording. Turn your Zoom video AND microphone off, and switch to your camera "
               "app. After I ask you to hit record, just sit comfortably and look at the camera silently — no talking "
               "— for about twenty seconds. (Your camera app still records, so just stay quiet.) Ready? Go ahead and "
               "hit record now."),
    ("instr", "Time ~20 s. Check her face is lit, centered, steady."),
    ("spoken", "Great — you can hit stop now."),
    ("instr", "Confirm the clip saved. If her face wasn’t visible/steady, redo."),

    ("heading", "Part 1b — Description clip  (→ voice)"),
    ("spoken", "Now a recording where you’ll describe some pictures. Keep your Zoom video and microphone off — your "
               "camera app records your voice directly. After you hit record, I’ll show you six images, one at a time, "
               "about twenty seconds each. For each one, in your own words, tell me what’s happening in it and how it "
               "makes you feel. I’ll stay quiet and just change the picture, so the recording has only your voice — "
               "keep describing each new picture as it appears until they stop. Ready? Hit record now."),
    ("instr", "Mute your mic. Share image 1; advance every ~20 s, silently. If she stalls, briefly unmute for one "
              "nudge (“…and how does it make you feel?”), then re-mute. Stop sharing after image 6."),
    ("spoken", "Perfect — you can hit stop. That’s both recordings before the massage done."),
    ("instr", "Confirm TWO clips saved (silent + description)."),

    ("heading", "PART 2 — Guided video: meditation + ear massage  (~7–8 minutes)"),
    ("spoken", "Now turn your Zoom video AND microphone back on so I can see and hear you. I’m going to play a short "
               "video that guides a meditation and the ear massage step by step — please follow along on both ears, "
               "at the same pace as the video, and do your best to match what you see. It’s about seven and a half "
               "minutes. You can pause or ask me for help at any time. Ready to start?"),
    ("instr", "Your camera ON to supervise; share the video WITH SOUND; keep your mic MUTED (unmute only to help). "
              "Watch she follows on both ears. Stay neutral."),
    ("spoken", "(only if she pauses or looks unsure) Just keep following the video — whatever you can manage is fine."),
    ("instr", "When it ends, go STRAIGHT to Part 3 — don’t chat, so the post state is captured right away."),

    ("heading", "PART 3 — After the massage"),

    ("heading", "Part 3a — Silent clip  (→ face)"),
    ("spoken", "Now the same two recordings again. Turn your Zoom video AND microphone off and switch back to your "
               "camera app. After you hit record, just sit comfortably and look at the camera silently for about "
               "twenty seconds. Ready? Hit record now."),
    ("instr", "Time ~20 s. Watch her face."),
    ("spoken", "Great — hit stop."),

    ("heading", "Part 3b — Description clip  (→ voice)"),
    ("spoken", "And the description recording again — keep your Zoom video and microphone off. After you hit record, "
               "I’ll show you the same six images; for each one, tell me what’s happening and how it makes you feel, "
               "about twenty seconds each. I’ll stay quiet and just change the picture. Ready? Hit record now."),
    ("instr", "Mute your mic. Share the SAME six images, SAME order (~20 s each), silently. Stop sharing after image 6."),
    ("spoken", "Perfect — hit stop. That’s all four recordings done."),
    ("instr", "Confirm FOUR clips total."),

    ("heading", "Upload + close"),
    ("spoken", "Last step — please export your four recordings and upload them to the Dropbox folder I sent you. "
               "Let me know if you’d like help with that; I can walk you through it. I’ll wait here until I can "
               "confirm all four have arrived."),
    ("instr", "Stay until all FOUR files are in Dropbox, each labeled by study ID, timepoint, pre/post, silent/description."),
    ("spoken", "Got all four — thank you. That’s everything for today. Take care."),

    ("instr", "Reminders: no earbuds + glasses off all session  ·  camera app in VIDEO mode, effects OFF  ·  her Zoom video + mic "
              "OFF to record, ON for the video  ·  YOU muted + camera off during recordings (advance slides silently), "
              "muted during the video  ·  same six images, same order, pre and post  ·  describe what’s happening AND "
              "how it feels  ·  share the video WITH SOUND  ·  capture POST right after the massage  ·  all four clips "
              "to Dropbox before she logs off."),
]


def esc(s):
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "{":
            out.append("\\{")
        elif ch == "}":
            out.append("\\}")
        elif o < 128:
            out.append(ch)
        else:
            out.append("\\u%d?" % o)
    return "".join(out)


def para(kind, text):
    t = esc(text)
    if kind == "title":
        return "\\pard\\qc\\sb80\\sa40\\b\\fs30 " + t + "\\b0\\par"
    if kind == "subtitle":
        return "\\pard\\qc\\sa200\\b\\fs26 " + t + "\\b0\\par"
    if kind == "heading":
        return "\\pard\\sb220\\sa80\\b\\fs26 " + t + "\\b0\\par"
    if kind == "spoken":
        return "\\pard\\sa140\\b\\fs26 \\u8220?" + t + "\\u8221?\\b0\\par"
    if kind == "instr":
        return "\\pard\\sa140\\i\\fs26 " + t + "\\i0\\par"
    return "\\pard\\sa140\\fs26 " + t + "\\par"


body = "\n".join(para(k, v) for k, v in BLOCKS)
rtf = ("{\\rtf1\\ansi\\ansicpg1252\\deff0"
       "{\\fonttbl{\\f0\\froman Times New Roman;}}"
       "\\f0\\fs26\n" + body + "\n}")

import os
import subprocess

RTF_PATH = "/tmp/ra_script.rtf"
DOCX_PATH = os.path.expanduser("~/Downloads/RA_Script_Card_EASE_PrePost.docx")

with open(RTF_PATH, "w") as f:
    f.write(rtf)
print("wrote %s  (%d blocks)" % (RTF_PATH, len(BLOCKS)))

# Produce the deliverable .docx directly so this script is the single source of truth
# (textutil is macOS-only; this tool runs on the researcher's Mac).
try:
    subprocess.run(["textutil", "-convert", "docx", RTF_PATH, "-output", DOCX_PATH], check=True)
    print("wrote %s" % DOCX_PATH)
except (FileNotFoundError, subprocess.CalledProcessError) as e:
    print("RTF written; docx conversion skipped (%s). Run on macOS: "
          "textutil -convert docx %s -output '%s'" % (e, RTF_PATH, DOCX_PATH))
