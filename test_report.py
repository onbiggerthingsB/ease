"""Verification for the before → after report (scoring v2 + the honest chart + the new layout).

The report's verdicts, headline and tally come from scoring.score_v2 (one vote per channel:
brow/forehead composite, pitch). Asserts the layout from the UI-cleanup spec — QC banner only
when there are warnings → one plain headline line per channel → the chart → ONE table (no Tier
column, "exploratory" said once) → a CLOSED details section (two-sided voice descriptors,
AU01/AU04/AU09 reference rows, MediaPipe brow geometry, QC numbers, provenance, and the v1
scoring last, kept for comparison during the transition but titled "Previous scoring (v1) —
superseded by the verdicts above, not a result": no bold tally, each v1 row's old label next to
how v2 reads that row, the four two-sided descriptors never shown as a calmer verdict) → one
caveat line — plus the v1 convergence logic that the comparison section still uses, and that the
removed surfaces stay gone (no smile / Duchenne, no circumplex, no HR / linguistic / self-report).

Run:  .venv/bin/python test_report.py
"""

import re
import sys

import numpy as np

import app
import scoring


def _state(sr_done=True,
           f0_b=30.0, f0_p=26.0, f0v_b=0.30, f0v_p=0.15,
           loud_b=0.80, loud_p=0.60, shim_b=1.20, shim_p=0.90, hnr_b=10.0, hnr_p=13.0,
           tension_b=0.30, tension_p=0.10, face_b=0.10, face_p=0.55,
           dur=20.0, dstd=0.05):
    """Build a minimal pre/post state dict mirroring do_analyze's state[label]
    for the reduced channel set (face + voice-eGeMAPS, named features). (Used by other tests
    too: guardrail_checks, test_provenance_qc.)"""
    def tp(f0, f0v, loud, shim, hnr, tension, face):
        return {
            "face": {"duchenne": 0.6, "tension_au": tension, "face_score": face,
                     "AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
                     "n_frames": 20, "duchenne_std": dstd},
            "face_score": face,
            "voice_stress": {"F0_mean_semitone": f0, "F0_variability": f0v,
                             "loudness_mean": loud, "shimmer_dB": shim, "HNR_dB": hnr,
                             "jitter": 0.02, "duration_s": dur},
            "audio_missing": False, "time": "t",
        }
    return {"baseline": tp(f0_b, f0v_b, loud_b, shim_b, hnr_b, tension_b, face_b),
            "post": tp(f0_p, f0v_p, loud_p, shim_p, hnr_p, tension_p, face_p)}


def _by_kind(signals):
    return {s["kind"]: s for s in signals}


def _rows(md, header):
    """{first cell: row line} for the markdown table that starts with `header`."""
    out, on = {}, False
    for line in md.splitlines():
        if line.startswith(header):
            on = True
            continue
        if on:
            if not line.startswith("|"):
                break
            if line.startswith("|---"):
                continue
            out[line.split("|")[1].strip()] = line
    return out


def main() -> int:
    ok = True
    checks = []

    # ── v1 convergence logic (kept for the comparison section) ──
    k = _by_kind(app._convergence_signals(_state()["baseline"], _state()["post"]))
    checks.append(("v1: kinds == 5 voice + 1 face (tension only, smile dropped)",
                   set(k) == {"f0_mean", "f0_var", "loudness", "shimmer", "hnr", "tension"}))
    checks.append(("v1: F0 mean ↓ → green", k["f0_mean"]["status"] == "green"))
    checks.append(("v1: HNR ↑ → green", k["hnr"]["status"] == "green"))
    k_up = _by_kind(app._convergence_signals(_state(tension_b=0.10, tension_p=0.35)["baseline"],
                                             _state(tension_b=0.10, tension_p=0.35)["post"]))
    checks.append(("v1: tension ↑ → amber (away)", k_up["tension"]["status"] == "amber"))
    s_short = app._convergence_signals(_state(dur=6.0)["baseline"], _state(dur=6.0)["post"])
    checks.append(("v1: voice clip < 20 s → short-clip note", "short clip" in (_by_kind(s_short)["f0_var"]["note"] or "")))

    # ── a clean pair: face toward (−0.20), pitch toward (−1.0 st, beyond ±0.5), 60 s clips ──
    clean = _state(f0_b=30.0, f0_p=29.0, dur=60.0)
    md, img = app.report(clean)
    s2 = scoring.score_v2(clean["baseline"], clean["post"])
    pre_details = md.split("<details")[0]
    checks.append(("title, then the headline: one plain line per channel, from score_v2",
                   md.startswith("## Before → after")
                   and all(h.partition(": ")[2] in pre_details for h in s2["headline"])
                   and "**Face:**" in pre_details and "**Voice:**" in pre_details))
    checks.append(("clean pair → no quality banner", "Quality check — read this first" not in md))
    checks.append(("no competing count above the details (no 'k of n' tally line)",
                   " of 6 " not in pre_details and "objective channels" not in pre_details))
    order = [md.index(x) for x in ("**Face:**", "| Marker | Before | After | Change | Verdict |",
                                   "<details>", app.REPORT_CAVEAT)]
    checks.append(("order: headline → table → closed details → caveat", order == sorted(order)))
    rows = _rows(md, "| Marker | Before | After | Change | Verdict |")
    checks.append(("ONE table: brow composite + pitch scored, then descriptive rows",
                   list(rows) == ["Brow/forehead composite", "Pitch", "Pitch variability", "Loudness"]))
    checks.append(("table verdicts: toward calmer ×2, descriptive only ×2",
                   rows["Brow/forehead composite"].rstrip(" |").endswith("toward calmer")
                   and rows["Pitch"].rstrip(" |").endswith("toward calmer")
                   and all(rows[r].rstrip(" |").endswith("descriptive only") for r in ("Pitch variability", "Loudness"))))
    checks.append(("table values: before / after / signed change with the marker's precision",
                   "| 0.300 | 0.100 | -0.200 |" in rows["Brow/forehead composite"]
                   and "| 30.00 st | 29.00 st | -1.00 st |" in rows["Pitch"]))
    checks.append(("no Tier column anywhere", "Tier" not in md and "EXPLORATORY" not in md))
    checks.append(("'exploratory' said once above the details (under the table)",
                   pre_details.lower().count("exploratory") == 1))
    checks.append(("details start CLOSED; show_details=True opens them",
                   "<details>" in md and "<details open>" in app.report(clean, True)[0]))
    checks.append(("one caveat line at the end: signals, not emotions",
                   md.rstrip().endswith(app.REPORT_CAVEAT) and "not emotions" in app.REPORT_CAVEAT))

    details = md[md.index("<details"):]
    v1_at = details.index(f"#### {app.V1_TITLE}")
    v1 = details[v1_at:details.index("</details>")]
    checks.append(("details: v1 comparison present, titled superseded / not a result, after everything v2",
                   v1_at > details.index("#### Provenance") and "superseded by the verdicts above" in app.V1_TITLE
                   and "not a result" in app.V1_TITLE))
    checks.append(("v1 tally lives ONLY in the comparison section, plain (never bold)",
                   "v1's old tally: 6 of 6 rows labelled \"toward\"" in v1
                   and "old tally" not in md[:md.index("<details")]
                   and not re.search(r"\*\*[^*\n]*\bof 6\b", v1)))
    checks.append(("the report never claims v1's 'moved toward relaxation' anymore",
                   "toward relaxation" not in md and "objective channels" not in md))
    v1_rows = _rows(v1, "| v1 row | Change | v1's old label | Read in v2 as |")
    two_sided = ("F0 variability", "Loudness", "Shimmer", "HNR")
    checks.append(("v1 table: v1's signed change + its old label + how v2 reads the row "
                   "(the face row named like scoring's marker: 'Brow/forehead composite')",
                   list(v1_rows) == ["F0 mean", *two_sided, "Brow/forehead composite"]
                   and "| -1.00 st | toward | Pitch: toward calmer |" in v1_rows["F0 mean"]
                   and "| toward | Brow/forehead composite: toward calmer |" in v1_rows["Brow/forehead composite"]
                   and "Facial tension" not in md))
    checks.append(("v1 table: the four two-sided descriptors are not read as calmer in v2",
                   all(v1_rows[r].rstrip(" |").endswith("two-sided descriptor — not read as calmer or not")
                       for r in two_sided)))
    vd = _rows(details, "| Feature | Before | After | Change |")
    checks.append(("details: two-sided voice descriptors (pitch variability, loudness, shimmer, HNR, jitter)",
                   list(vd) == ["Pitch variability", "Loudness", "Voice shimmer", "Voice clarity (HNR)", "Voice jitter"]))
    checks.append(("details: descriptors are values only — before / after / change, no yes/no noise column",
                   "Beyond noise" not in md and "Noise band |" not in md
                   and all(r.count("|") == 5 for r in vd.values())
                   and "| 0.300 | 0.150 | -0.150 |" in vd["Pitch variability"]))
    checks.append(("details: descriptors never get a calmer/away word",
                   not any(("toward" in r or "away" in r or "calmer" in r) for r in vd.values())))
    au = _rows(details, "| Action unit | Before | After | Change | |")
    checks.append(("details: AU01/AU04/AU09 reference rows, not counted, no direction",
                   [k[:4] for k in au] == ["AU01", "AU04", "AU09"]
                   and all("reference only — not counted" in r and "toward" not in r and "away" not in r
                           for r in au.values())))
    checks.append(("details: AU values described as uncalibrated occurrence scores",
                   "Uncalibrated 0–1 occurrence scores" in details and "not intensities" in details))
    checks.append(("details: MediaPipe section (old captures → 'not recorded')",
                   "Brow geometry — MediaPipe (exploratory, not counted)" in details
                   and "predate the brow-geometry update" in details))
    checks.append(("details: QC numbers + provenance + scoring version",
                   "#### Quality checks" in details and "#### Provenance" in details
                   and f"Scoring: {scoring.SCORING_VERSION}" in details))
    low = md.lower()
    checks.append(("no smile / Duchenne / AU06 / AU12 anywhere in the report ('openSMILE' aside)",
                   not re.search(r"(?<![a-z])smil", low)
                   and not any(w in low for w in ("duchenne", "au06", "au12", "au6+"))))
    checks.append(("NO REDCap / self-report / primary-endpoint framing",
                   "redcap" not in low and "self-report" not in low and "primary endpoint" not in low))
    checks.append(("removed surfaces gone: no circumplex / HR / linguistic helpers or sections",
                   not hasattr(app, "_draw_circumplex") and not hasattr(app, "circumplex_plot")
                   and not hasattr(app, "_status_banner") and not hasattr(app, "_primary_section")
                   and "Cardiovascular" not in md and "Linguistic content" not in md))
    checks.append(("old per-marker slopegraph / convergence chart retired",
                   not hasattr(app, "_report_slopegraph") and not hasattr(app, "_convergence_chart")
                   and not hasattr(app, "report_figure")))

    # ── the chart is the honest v2 chart ──
    checks.append(("report image = report_chart output (uint8 RGB, 900 px wide)",
                   isinstance(img, np.ndarray) and img.dtype == np.uint8 and img.ndim == 3 and img.shape[1] == 900))
    checks.append(("… identical to render_change_chart(score_v2(b, p))",
                   np.array_equal(img, app.report_chart.render_change_chart(s2))))
    head, chart, body = app.report_view(clean)
    checks.append(("report_view: headline above the chart, table + details + caveat below",
                   "**Face:**" in head and "| Marker |" not in head and body.startswith("| Marker |")
                   and np.array_equal(chart, img)))

    # ── a QC-blocked pair: the default fixture's pitch jumps 4 st → voice not scored ──
    md_q, _ = app.report(_state())
    banner = md_q[:md_q.index("**Face:**")]
    checks.append(("QC banner BEFORE any result when a check fires",
                   "Quality check — read this first" in banner and "Voice — not scored" in banner
                   and "Pitch jumped 4.00 semitones" in banner))
    rows_q = _rows(md_q, "| Marker | Before | After | Change | Verdict |")
    checks.append(("blocked channel: table says not evaluable (never 'away from calmer')",
                   rows_q["Pitch"].rstrip(" |").endswith("not evaluable")))
    checks.append(("blocked channel: full reasons in the details' quality checks",
                   "**Voice — not evaluable:** pitch jumped 4.00 semitones" in md_q))
    checks.append(("blocked channel: its descriptor values are still shown, with no noise judgement",
                   all(r.count("|") == 5 and "—" not in r for r in _rows(md_q, "| Feature |").values())
                   and "not assessed" not in md_q))
    checks.append(("v1 comparison still shows its 6-of-6 tally for the same pair, plainly",
                   "v1's old tally: 6 of 6 rows labelled \"toward\"" in md_q))
    q_rows = _rows(md_q[md_q.index(f"#### {app.V1_TITLE}"):], "| v1 row |")
    checks.append(("…and its v1 'toward' pitch row sits next to v2's 'Pitch: not evaluable'",
                   "| toward | Pitch: not evaluable |" in q_rows["F0 mean"]))

    # ── face at floor (both < 0.02): verdict + the heuristic named ──
    floor = _state(tension_b=0.010, tension_p=0.012, f0_b=30.0, f0_p=29.0, dur=60.0)
    md_f, _ = app.report(floor)
    checks.append(("face at floor: table 'at floor (heuristic)', reason in the details",
                   _rows(md_f, "| Marker |")["Brow/forehead composite"].rstrip(" |").endswith("at floor (heuristic)")
                   and "**Face — at floor (heuristic):** brow/forehead composite is below 0.02" in md_f))

    # ── a muted microphone before (no voiced speech; the run JSON holds null pitch) ──
    muted = _state(f0_b=30.0, f0_p=29.0, dur=60.0)
    muted["baseline"]["voice_stress"].update(
        F0_mean_semitone=None, F0_variability=None, jitter=None, shimmer_dB=None, HNR_dB=None,
        vocal_arousal_index=None, voiced_s=0.0, no_voiced_speech=True,
        egemaps={"VoicedSegmentsPerSec": 0.0, "MeanVoicedSegmentLengthSec": 0.0})
    muted["baseline"]["voice_status"] = "no voiced speech"
    md_m, _ = app.report(muted)
    banner_m = md_m[:md_m.index("**Face:**")]
    checks.append(("muted before: banner says voice not scored — no voiced speech, check the microphone",
                   "**Voice — not scored:** No voiced speech found before — check the microphone." in banner_m))
    checks.append(("  … the voice headline names the microphone, never a pitch jump or 'unchanged'",
                   "**Voice:** not evaluable — no voiced speech found before — check the microphone." in md_m
                   and "jumped" not in md_m and "pitch unchanged" not in md_m))
    checks.append(("  … table: Pitch '—' before, not evaluable; status shown in the quality checks",
                   _rows(md_m, "| Marker |")["Pitch"].startswith("| Pitch | — | 29.00 st | — | not evaluable")
                   and "voice no voiced speech" in md_m))
    old_mute = _state(f0_b=30.0, f0_p=29.0, dur=60.0)
    old_mute["baseline"]["voice_stress"].update(F0_mean_semitone=0.0, jitter=0.0, shimmer_dB=0.0, HNR_dB=0.0)
    md_o, _ = app.report(old_mute)
    checks.append(("muted before, saved by an older version (pitch 0.0): same block, no '30 semitones' jump",
                   "No voiced speech found before — check the microphone" in md_o and "jumped" not in md_o))

    # ── face QC from the silent clip (length, face at the picture's edge) reaches the banner ──
    st_fq = _state(f0_b=30.0, f0_p=29.0, dur=60.0)
    st_fq["baseline"]["face"].update(duration_s=12.0, face_box_edge_frac=0.0)
    st_fq["post"]["face"].update(duration_s=20.0, face_box_edge_frac=0.1)
    md_fq, _ = app.report(st_fq)
    banner_fq = md_fq[:md_fq.index("**Face:**")]
    checks.append(("banner: a 12 s silent clip → Face not scored; face at the edge in 10% → read with care",
                   "**Face — not scored:** Silent clip too short before (12 s, need at least 15 s)." in banner_fq
                   and "**Face — read with care:** Face partly outside the picture in 10% of frames after" in banner_fq
                   and _rows(md_fq, "| Marker |")["Brow/forehead composite"].rstrip(" |").endswith("not evaluable")))

    # ── MediaPipe card + report: "could not run" only when MediaPipe produced no values ──
    def _mp(n=18, of=20, **extra):
        vals = {"mp_brow_down": 0.1, "mp_brow_inner_up": 0.2, "mp_inner_brow_dist_iod": 0.45,
                "mp_brow_eye_dist_iod": 0.26, "mp_eye_open": 0.8, "mp_head_yaw": -7.0,
                "mp_head_pitch": 3.0, "mp_head_roll": 2.0}
        out = {k: (v if n else None) for k, v in vals.items()}
        return {**out, "mp_n_frames": n, "mp_n_sampled": of, "mp_detect_rate": n / of, **extra}

    face0 = _state()["baseline"]["face"]
    row_part = app.fmt_face_row(dict(face0, **_mp(mp_frame_errors=2)))
    checks.append(("card: 2 frames MediaPipe could not read, values exist → found in 18 of 20 frames + a short note, "
                   "never 'could not run'",
                   "could not run" not in row_part and "face found in 18 of 20 frames" in row_part
                   and "2 frames could not be read" in row_part))
    row_one = app.fmt_face_row(dict(face0, **_mp(mp_frame_errors=1)))
    checks.append(("card: 1 frame → '1 frame could not be read' (singular)", "(1 frame could not be read)" in row_one))
    row_old = app.fmt_face_row(dict(face0, **_mp(mp_error="ValueError")))
    checks.append(("card, older run (mp_error next to real values) → values shown, 'some frames could not be read'",
                   "could not run" not in row_old and "face found in 18 of 20 frames" in row_old
                   and "some frames could not be read" in row_old))
    row_fatal = app.fmt_face_row(dict(face0, **{k: None for k in app.MP_SUMMARY_KEYS}, mp_error="exit -6"))
    row_all = app.fmt_face_row(dict(face0, **_mp(n=0, mp_frame_errors=20, mp_error="ValueError")))
    checks.append(("card: a real failure (no values: crash, or every frame unreadable) → 'could not run'",
                   "brow geometry (MediaPipe) could not run (exit -6)" in row_fatal
                   and "brow geometry (MediaPipe) could not run (ValueError)" in row_all))
    row_clean = app.fmt_face_row(dict(face0, **_mp()))
    checks.append(("card: a clean MediaPipe pass → no note", "face found in 18 of 20 frames" in row_clean
                   and "could not" not in row_clean))
    st_mp = _state(f0_b=30.0, f0_p=29.0, dur=60.0)
    st_mp["baseline"]["face"].update(_mp(mp_frame_errors=2))
    st_mp["post"]["face"].update({k: None for k in app.MP_SUMMARY_KEYS}, mp_error="exit -6")
    md_mp, _ = app.report(st_mp, True)
    sec = md_mp[md_mp.index("#### Brow geometry — MediaPipe"):md_mp.index("#### Quality checks")]
    checks.append(("report: 'could not run' only for the side with no values; the other side's unread frames noted",
                   "could not run before" not in sec and "MediaPipe could not run after (exit -6)" in sec
                   and "MediaPipe could not read 2 of the 20 sampled frames before" in sec
                   and "| Brow lowering (blendshape, 0–1) | 0.100 | — | — |" in sec))
    st_old = _state(f0_b=30.0, f0_p=29.0, dur=60.0)
    st_old["baseline"]["face"].update(_mp(mp_error="ValueError"))
    st_old["post"]["face"].update(_mp())
    sec_old = app.report(st_old, True)[0]
    checks.append(("report, older run (mp_error next to real values) → no 'could not run', a short note instead",
                   "could not run" not in sec_old
                   and "MediaPipe could not read some frames before (ValueError)" in sec_old))

    # ── empty state ──
    checks.append(("no capture yet → the new placeholder", app.report({})[0] == app.UI.REPORT_PLACEHOLDER_MD))

    import marker_meta as MM
    plain = MM.meta("tension_au")["plain"]
    checks.append(("marker_meta (v1 labels, kept for reference): no validated claim",
                   "validated" not in plain and "brow/forehead composite" in plain
                   and MM.join_column("tension_au") == "face_tension_au"))
    # marker_meta agrees with scoring.py (the source of truth): only the two headline markers have
    # a calmer direction, with scoring's labels; every other marker is two-sided (direction None)
    heads = {c["key"]: c for c in scoring.CHANNELS.values()}
    checks.append(("marker_meta: the face marker is labelled 'Brow/forehead composite' (scoring's label)",
                   MM.meta("tension_au")["label"] == "Brow/forehead composite"))
    checks.append(("marker_meta: directional markers == scoring's headline markers, same direction + label",
                   {m["key"] for m in MM.MARKERS if m["direction"] is not None} == set(heads)
                   and all(MM.meta(k)["direction"] == c["direction"] and MM.meta(k)["label"] == c["label"]
                           for k, c in heads.items())))
    two_sided = [m for m in MM.MARKERS if m["key"] not in heads]
    checks.append(("marker_meta: every other voice marker is two-sided, no calmer/steadier claim",
                   len(two_sided) >= 6 and all(m["direction"] is None for m in two_sided)
                   and all("two-sided" in m["plain"] for m in two_sided)
                   and not any(w in m["plain"].lower() for m in two_sided
                               for w in ("lower means", "higher means", "lower is read", "higher is read",
                                         "steadier", "clearer", "feeling calmer", "calmer-sounding"))))
    checks.append(("marker_meta: descriptor labels match scoring's",
                   all(MM.meta(d["key"])["label"] == d["label"] for d in scoring.DESCRIPTORS
                       if d["key"] in {m["key"] for m in MM.MARKERS})))
    checks.append(("marker_meta: calmer_direction_word only for directional markers",
                   MM.calmer_direction_word("F0_mean_semitone") == "lower"
                   and MM.calmer_direction_word("loudness_mean") is None))
    checks.append(("marker_meta: HEADLINE_KEYS == scoring's two headline markers",
                   MM.HEADLINE_KEYS == [scoring.CHANNELS[ch]["key"] for ch in ("face", "voice")]))
    checks.append(("marker_meta: moved_toward_calm removed (no caller; it had no noise band)",
                   not hasattr(MM, "moved_toward_calm")))

    # ── audit leftovers (2026-12) ──
    c_away = {"delta": -0.503, "band": 0.5, "verdict": "toward", "fmt": "{:+.2f}", "unit": " st"}
    checks.append(("main table: a change just past the band keeps its digits (-0.503 st, not -0.50)",
                   app._fmt_headline_change(c_away) == "-0.503 st"
                   and app._fmt_headline_change(dict(c_away, delta=-0.2, verdict="within_noise")) == "-0.20 st"
                   and app._fmt_headline_change(dict(c_away, delta=None)) == "—"))
    vb_ok = {"F0_mean_semitone": 30.0, "duration_s": 30.0}
    vb_muted = {"F0_mean_semitone": 0.0, "duration_s": 30.0}          # an older muted clip
    codes = lambda b, p: {n["code"] for n in app.qc_notes({"voice_stress": b}, {"voice_stress": p})}
    checks.append(("pitch-jump note not raised when one clip has no voiced speech (old 0.0 pitch / flag)",
                   "voice_f0_jump" not in codes(vb_ok, vb_muted)
                   and "voice_f0_jump" not in codes(vb_ok, dict(vb_ok, F0_mean_semitone=40.0,
                                                                  no_voiced_speech=True))
                   and "voice_f0_jump" in codes(vb_ok, dict(vb_ok, F0_mean_semitone=40.0))))
    old_muted = {"F0_mean_semitone": 0.0, "F0_variability": 0.0, "jitter": 0.0, "shimmer_dB": 0.0,
                 "HNR_dB": 0.0, "loudness_mean": 1.0, "duration_s": 30.0, "source_sample_rate_hz": 48000}
    s_m = scoring.score_v2({"voice_stress": old_muted}, {"voice_stress": dict(old_muted, F0_mean_semitone=30.0,
                                                                              HNR_dB=8.0, shimmer_dB=1.2)})
    dm = {d["key"]: d for d in s_m["descriptors"] if d["channel"] == "voice"}
    checks.append(("older muted run: report descriptors show no 0.0 HNR / shimmer and no change from it",
                   dm["HNR_dB"]["pre"] is None and dm["HNR_dB"]["delta"] is None
                   and dm["shimmer_dB"]["delta"] is None and dm["loudness_mean"]["delta"] == 0.0
                   and s_m["channels"]["voice"]["verdict"] == "not_evaluable"))
    import ui_shell
    checks.append(("status line has plain words for 'no voiced speech'",
                   "microphone" in ui_shell._VOICE_STATUS_WORDS.get("no voiced speech", "")))
    h_q, _chart_q, b_q = app.report_view(_state(), show_details=True)
    md_q = h_q + b_q
    checks.append(("report text never says 'heuristic noise band' or 'measurement noise'",
                   "heuristic noise band" not in md_q and "measurement noise" not in md_q))

    print("── before → after report (scoring v2) ──")
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
