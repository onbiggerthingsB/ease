"""EASE participant IDs: ONE rule, shared by the app and the offline scripts (standard library only).

The app files every capture under runs/<id>_<pre|post>/ with the ID cleaned by
normalize_participant, and the self-report comes from REDCap's record_id as typed there. Before this
module the self-report side matched raw text, so "EASE 001" (REDCap) never met "EASE001" (the app's
runs/ folder) and nothing warned. Every join now compares join_key on BOTH sides:

    normalize_participant(s)  keep only letters, digits and . _ -  (exactly the app's rule, so the
                              runs/ folder names of existing captures do not change)
    join_key(s)               normalize_participant(s).casefold()  ("EASE 001" == "ease001")

IDs are text: read "001" as "001", never as the number 1 (pass dtype=str to pandas).
"""


def normalize_participant(s) -> str:
    """The canonical Participant ID: only the path-safe characters _save_run keeps (letters,
    digits, '.', '_', '-'). In-app identity == runs/ folder name; '' for None / blank."""
    return "".join(c for c in (s or "") if c.isalnum() or c in "._-")


def join_key(s) -> str:
    """The key two sources are matched on: the canonical ID, case ignored."""
    return normalize_participant(s).casefold()
