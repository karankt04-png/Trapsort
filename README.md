# trapsort

**Sort camera trap photos and videos in one command. Keep the clips with animals, set aside the empty triggers.**

Anyone who has run camera traps knows the problem: you pull a card after two weeks and 80% of it is grass blowing in the wind, the sun moving, or rain on the lens. trapsort goes through the whole card and splits it into folders so you only watch the footage that matters.

```
trapsort /Volumes/TRAPCAM_07
```

```
Found 1,284 photos and 312 videos in /Volumes/TRAPCAM_07
  analysing 740/740
Done in 96.4s
  motion   418
  empty    1,163
  review   15
Sorted into /Volumes/TRAPCAM_07_sorted
Report: /Volumes/TRAPCAM_07_sorted/trapsort_report.csv
```

Your originals are never touched unless you ask for `--mode move`.

## Install

Needs Python 3.10 or newer.

```
pip install git+https://github.com/karankt04-png/trapsort
```

For the AI detector (animal / person / vehicle labels via [MegaDetector](https://github.com/agentmorris/MegaDetector)):

```
pip install "trapsort[ai] @ git+https://github.com/karankt04-png/trapsort"
```

## Two detectors

| | `motion` (default) | `ai` |
|---|---|---|
| What it tells you | something moved / nothing moved | animal, person, vehicle, empty |
| Speed | very fast, any laptop | slower on CPU, fast on a GPU |
| Setup | nothing to download | downloads MegaDetector (~280 MB) once |
| Single photos | sent to `review/` (nothing to compare to) | classified on their own |
| Best for | video traps, triaging a card in the field | photo traps, people/vehicle screening, research |

**Motion detector.** For each video, or each burst of photos from one trigger, trapsort builds a background from the frames, normalises brightness (so IR switching, clouds and auto exposure don't count), ignores the burned-in date/temperature bar, removes speckle like rain and fluttering leaves, and only calls it motion when a solid blob shows up in at least two frames.

**AI detector.** Runs MegaDetector on every photo and on one frame per second of video. Clips with a person or vehicle are filed under `person/` or `vehicle/` even if an animal is in frame too, which is what you want for privacy and anti-poaching review.

```
trapsort footage/ --detector ai
```

## Output

```
TRAPCAM_07_sorted/
  motion/   (or animal/, person/, vehicle/ with --detector ai)
  empty/
  review/   single photos the motion detector cannot judge
  error/    corrupt or unreadable files
  trapsort_report.csv
```

Folder structure from the card (`DCIM/100MEDIA/...`) is kept inside each category, so file names from different cards never clash.

`trapsort_report.csv` has one row per file: label, score, detector, burst number, timestamp, and where it was sorted to. Open it in Excel or Sheets, or import it into Timelapse, Camelot or your own database.

## Options

| Option | What it does |
|---|---|
| `-o, --out DIR` | output folder (default: `SOURCE_sorted` next to the source) |
| `-m, --mode` | `copy` (default), `move`, `link` (hard link, no extra disk space), `none` (report only) |
| `-d, --detector` | `motion` (default) or `ai` |
| `--sensitivity` | `low`, `normal`, `high`. Use `high` for rodents, birds and small mammals; use `low` for windy sites or big game only |
| `--burst-gap SEC` | photos in a folder taken within this many seconds count as one trigger (default 10) |
| `--threshold` | AI detector confidence cutoff (default 0.2) |
| `--cpu` | AI detector: don't use the GPU |
| `-j, --workers` | parallel workers for the motion detector |

## Tips from the field

- **Run `--mode none` first** on a new site to see the report before anything is copied.
- **Hard links (`--mode link`)** sort a 64 GB card in seconds without using any extra space, as long as the output is on the same drive.
- **Windy sites:** if lots of vegetation clips land in `motion/`, try `--sensitivity low`, or switch to `--detector ai`, which doesn't care about moving grass.
- **Small or fast animals:** use `--sensitivity high`. When in doubt, skim `empty/` at high speed before deleting anything.
- **Never delete `empty/` on the first pass.** No detector is perfect. A tail at the edge of the frame or a bird in the corner can be missed.

## Supported files

Photos: JPG, PNG, TIFF, BMP. Videos: MP4, AVI, MOV, MTS, M4V, MKV, WMV, 3GP. Works with Browning, Bushnell, Reconyx, Spypoint, Stealth Cam and other traps that write standard files.

## Development

```
pip install -e ".[dev]"
pytest
```

The tests build synthetic camera trap footage (moving animal, wind in the grass, exposure shifts, burned-in timestamp bar) so they run anywhere without real data. Real-world sample clips that trapsort gets wrong are the most useful contribution you can make: please open an issue.

## License

MIT
