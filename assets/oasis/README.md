# OASIS image-description task — image folder

The app (`load_oasis_images()` in `app.py`) loads whatever image files are here, in
**sorted-filename order**, the same order at pre and post.

## Convention (content-neutral, valence-interleaved)

Six images, **2 positive / 2 negative / 2 neutral**, named so they sort interleaved by
valence and leak nothing about the manipulation:

```
1_P.jpg   positive
2_N.jpg   negative
3_U.jpg   neutral
4_P.jpg   positive
5_N.jpg   negative
6_U.jpg   neutral
```

- **Negatives are moderate SCENES** (not human-figure/graphic) so all three valence
  conditions match on content type (scenes/objects).
- Accepted extensions: `.jpg .jpeg .png .webp .gif .bmp`.
- Empty folder → the app shows a "no images found" message, no crash.
- Images are **gitignored** (not bundled). The private filename→OASIS-ID + valence/arousal
  mapping lives in `docs/oasis_selection.csv` (also gitignored), kept out of this live
  folder for blinding.
- Order is fixed; `load_oasis_images()` marks where a seeded per-participant randomization
  could later be added (kept fixed so pre = post).
