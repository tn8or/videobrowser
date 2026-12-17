# videobrowser

Local highlight extraction **and** RaceBox telemetry overlays for motorcycle
track-day GoPro footage.

Work happens in steps, each its own command:

1. `videobrowser scan` analyses GoPro recordings: it detects interesting
   moments (nearby riders, approaching/receding riders, kneepuck), places each
   recording on the RaceBox log where it can, and stores everything in
   `scan.sqlite`. It cuts no clips.
2. `videobrowser horizontals` cuts landscape highlight clips and the RaceBox
   telemetry overlays (lap timer, track map, speed, lean).
3. `videobrowser verticals` cuts 1080x1920 follow-cam clips.
4. `videobrowser shorts` lays out per-day shorts as folders of clips.

Steps 2-4 read only the scan, so each can be re-run on its own.

Design criteria and product decisions live in [INSTRUCTIONS.md](INSTRUCTIONS.md).

---

## Requirements

- Python 3.11–3.14
- `ffmpeg` and `ffprobe` on your `PATH`
  - macOS: VideoToolbox decode/encode when available
  - Windows/Linux with NVIDIA: CUDA decode + NVENC encode (`h264_nvenc` / `hevc_nvenc`).
    Scan scales frames on the GPU (`scale_cuda`, in the gyan.dev and BtbN
    Windows builds) and logs `decode cuda`; `decode cuda-copy` means the build
    lacks it and frames are scaled on the CPU instead.
  - otherwise software (`libx264` / `libx265`)
- Python packages (installed with the project):
  - `ultralytics`, `torch`, `opencv-python-headless`, `numpy`, `tqdm`, `lap` — detection
  - `pycairo` — overlay rendering
  - `playwright` (optional, `fetch` extra) — auto-downloading RaceBox sessions

videobrowser is AGPL-3.0-only (see [License](#license)). `ultralytics`
(AGPLv3+) installs `ultralytics-thop` (AGPLv3+) and `ultralytics-platform`
(AGPL-3.0-only); those match this license. On Linux, current PyTorch wheels
also install the proprietary NVIDIA CUDA runtime `nvidia-nvshmem-cu13`,
accepted as a redistributable runtime.

### Install

```bash
python -m venv .venv
source .venv/bin/activate

# core + overlay rendering
pip install -e .

# optional: picture embeddings for the learned score (see "Pictures")
pip install -e ".[pictures]"

# optional: RaceBox session auto-download
pip install -e ".[fetch]"
playwright install chromium
```

On Windows/Linux with an NVIDIA card, pip installs a CPU-only `torch`. Swap it
for a CUDA build so the detector runs on the GPU (`cu128` covers RTX 50-series):

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

`scan --tensorrt` then runs the detector as a TensorRT FP16 engine, usually
2-3x faster than PyTorch on RTX cards. The first run builds
`yolo11n-640-fp16.engine` next to the model, which takes a few minutes, and
ultralytics installs `tensorrt` and `onnx` itself if they are missing. Delete
the `.engine` file after a driver or TensorRT update. If the build fails, scan
falls back to PyTorch.

`scan` then logs `detector: yolo11n.pt on cuda`.

Log in to racebox.pro once for auto-fetch: `videobrowser racebox-login`
opens Chrome, you log in (and solve the captcha), and the session is saved to
`~/.videobrowser/racebox_auth.json`. Set `CHROME_BIN` if Chrome isn't found.
A login saved by older versions in `racebox/fetcher/auth_state.json` is copied
there automatically on the first fetch; after that the old `racebox/` folder
can be deleted.

---

## Quick start

```bash
# Analyse footage (a whole library: folders are searched recursively)
videobrowser scan ~/Movies/GoPro -o output

# Then cut what you want from it (-o is always the same scan folder)
videobrowser horizontals -o output            # landscape clips + RaceBox overlays
videobrowser verticals -o output              # 9:16 follow-cam clips, no overlay (--overlay adds it)
videobrowser shorts -o output                 # per-day shorts (folders of clips)
videobrowser facing -o output                 # re-read front/rear per camera, if a short has them swapped
```

`videobrowser` is the installed console script. You can also run:

```bash
python -m videobrowser scan inputclips -o output
```

---

## What each step produces

Everything is written under the `-o/--out` directory:

```
output/
  scan.sqlite                # scan: events, clip windows, rider boxes, motion, RaceBox placement
  events.json                # scan: events from the last run
  previews/YYYY-MM-DD/       # scan: annotated JPEG previews of detected events
  sessions/                  # scan: downloaded .vbo files (default location)
  clips/YYYY-MM-DD/          # horizontals: rotation-corrected highlight cuts (no overlay)
  highlights/YYYY-MM-DD/     # horizontals: highlight clips with a COMPACT telemetry overlay
  full_sessions/YYYY-MM-DD/  # horizontals: one clip per RaceBox session, out-lap -> in-lap (FULL overlay)
  fastest_laps/YYYY-MM-DD/   # horizontals: fastest timed lap per session, +/-10s (FULL overlay)
  stats.sqlite               # horizontals: lap bests used for green/purple lap colouring
  vertical/YYYY-MM-DD/       # verticals: 1080x1920 follow-cam copy of each highlight (no overlay; --overlay adds the VERTICAL one)
  shorts/YYYY-MM-DD/         # shorts: folders of clips per day + index.html overview (see "Shorts")
```

`horizontals` and `verticals` keep clips and overlay renders whose file
already exists, and only make the missing ones (re-cut all with `--force`) and remove files of clip windows a re-scan dropped. Both
take `--date` (repeatable). `horizontals` puts overlays on unless you pass
`--no-overlay`; `verticals` only does with `--overlay`, and shorts and reels
follow the vertical clips they are made from. Clips already cut stay as they
are until `--force`. Overlays only go on recordings
whose start time is sure: GoPro GPS time, or a clear RaceBox match from the
scan. Rider following on verticals needs a scan from this version (the rider
boxes are stored by `scan`); older scans get the corner-looking crop only. Scans from before this version
also have no stored RaceBox placement, so footage with GoPro telemetry counts
as sure and the rest gets no overlay; run `scan --force` once after upgrading.

Date folders use the clip's GoPro creation timestamp in `Europe/Copenhagen`
(e.g. `highlights/2026-08-01/`). Full-session and fastest-lap clips use the
RaceBox session date. Recordings with no timestamp go under `unknown/`.

### Overlay variants

- **Compact** (`highlights/`): date/time, track map, speed, lean.
- **Full** (`full_sessions/`, `fastest_laps/`): date/time, lap number + running
  lap timer with ON TRACK / BEHIND, last four laps with sector times, track map,
  speed, lean.

- **Vertical** (`vertical/`, with `verticals --overlay`): the compact elements laid out for 9:16 phone
  video, kept clear of the Reels / TikTok / Shorts UI. The 9:16 crop pans to
  follow the rider that triggered the clip (else any bike in view; a person
  only when no bike is, so a marshal does not pull it away), and
  keeps that rider as they get smaller. Boxes that sit still on the frame
  edge (the camera's own exhaust or fairing) are never followed, nor scored
  as riders. Only after nobody has been in view
  for 3 s does it look into the corner like a rider would, from the GoPro
  GPS turn rate (left in a left-hander on a front camera, mirrored on a rear
  one). A helmet camera (no part of the bike in view) never does: the head
  already looks into the corner. It opens centred unless the subject is already in view. Without RaceBox sessions the overlay uses GoPro telemetry or
  date/time.

Corner entry/exit speeds are disabled in all variants.

### Overlay data source per clip

For each clip the overlay data is chosen in this order:

1. A RaceBox `.vbo` session whose UTC time range overlaps the clip.
2. The clip's own GoPro GPMD telemetry (speed + lean, no track map/laps).
3. Date/time only (from the clip's creation timestamp).

`full_sessions/` and `fastest_laps/` require a matched `.vbo` (laps come from the
session's start/finish line), so they are only produced for sessions that overlap
your footage. Clips with no telemetry are still exported to `highlights/` — just
without an overlay.

---

## Modes / common workflows

### 1. Full run with auto-fetch (default)

`scan` downloads any new RaceBox sessions and analyses the footage;
`horizontals` imports lap stats and writes all three overlay sets.

```bash
videobrowser scan inputclips -o output
videobrowser horizontals -o output
```

Auto-fetch needs a saved login (`videobrowser racebox-login`) plus
`playwright install chromium`. If there is no login, fetching is skipped with a
message and the scan continues using whatever `.vbo` files are already present.

### 2. Use local sessions, no download

```bash
videobrowser scan inputclips -o output --no-fetch --sessions-dir /path/to/vbos
```

`--sessions-dir` defaults to `<out>/sessions`. Drop your `.vbo` files there (or
point at another folder) and skip the network with `--no-fetch`.

### 3. Clips without overlays

```bash
videobrowser horizontals -o output --no-overlay
videobrowser verticals -o output                 # never has them unless you pass --overlay
```

### 4. Custom font / stats location

```bash
videobrowser horizontals -o output \
  --font /System/Library/Fonts/Supplemental/Arial.ttf \
  --stats /path/to/stats.sqlite
```

`--stats` defaults to `<out>/stats.sqlite`. Point multiple runs at the same file
so day-best (green) and overall-best (purple) lap colouring accumulates across
track days.

---

## Useful flags (scan)

| Flag | Default | Purpose |
|------|---------|---------|
| `-o, --out` | required | Output directory |
| `--fps` | 5 | Analysis frame rate |
| `--size` | 640 | Max analysis side (px) |
| `--pad` | 10 | Seconds padded around each detected peak |
| `--profile` | `auto` | Camera mount profile (`auto`, `cockpit`, `side`, `rear`, `ground`, ...) |
| `--map` | none | `cameras.json` mount override |
| `--model` | `yolo11n.pt` | Ultralytics model |
| `--device` | `auto` | `auto` / `cuda` / `mps` / `cpu` / `coreml` |
| `--conf` | 0.25 | YOLO confidence threshold |
| `--exclude` | none | Repeatable; skip files/folders whose path contains the text |
| `--date YYYY-MM-DD` | all days | Repeatable; only scan recordings from that day |
| `--only TEXT` | all files | Repeatable; only files whose path contains the text (rescan some files under the same input folder, so they keep their ids) |
| `--follow-links` | off | Include linked files that point outside the input folders (skipped links are listed in the output) |
| `--previews` | 8 | Annotated preview JPEGs per recording |
| `--max-clip-seconds` | 24 | Max clip window length |
| `--max-clips` | 12 | Max clip windows per recording |
| `--no-fetch` | off | Do not auto-download RaceBox sessions |
| `--sessions-dir` | `<out>/sessions` | Folder of `.vbo` sessions |
| `--min-speed` | 10 | Drop events below this GoPro GPS speed in km/h (standing still); 0 disables |

The clip options scan used to take (`--no-overlay`, `--no-vertical`,
`--no-landscape`, `--no-clips`, `--no-shorts`) are still accepted and ignored.
`horizontals` and `verticals` take `--date`, `--no-overlay` (alias
`--no-racebox`; already the default for `verticals`, where `--overlay` turns them on), `--force`, `--sessions-dir`, `--font` and `--jobs` (clips cut
at once, default CPU threads / 4, at most 4), plus `--min-speed` (40) and
`--max-vehicle-share` (0.4), which leave out clips standing still or in the
paddock, as the shorts do; `horizontals` also
`--stats` (default `<out>/stats.sqlite`). Run `videobrowser <command> --help`
for the complete list.

---

## Shorts

`scan` works through the recordings oldest first (by file creation time).
A file whose metadata has no date (a Final Cut export) goes by the date and
time in its name, as local time: "RaceBox Track Sessionon 24-05-2025
11-20.csv.mov" starts 24 May 2025 11:20 in Denmark, where the RaceBox
session of that name starts; scan then lays it on the RaceBox log as it does
any recording without GPS. Without either it lands on the day `unknown`.
Files whose picture has an alpha channel are skipped: those are graphics
made to lay over footage (RaceBox's data overlay rendered to ProRes 4444 for
Final Cut, named like the session), not camera footage.
Copies of the same recording in several folders (same start time, length and
file sizes) are scanned once. A file scan cannot read is listed and skipped;
a 1067-byte "macOS symlink to ..." is a link a Mac wrote on the share (for
instance into a Final Cut library's `__AsyncCopying`), not a damaged video:
the footage is wherever it points, or in a copy elsewhere. `videobrowser shorts -o output` then builds the
shorts of every scanned day (`--date` for one). Run `verticals` first so the
shorts can copy whole vertical clips; without them every piece is cut from
the source. Each short is a folder of the day's 9:16
source clips, numbered in order, to put together in an editor (joining them
with ffmpeg gives clicks in the sound):

```
shorts/2026-08-01/
  action-01/ ...           # the day's best moments, several shorts of <= 50 s
    01_103112_action_front_<clip>.mp4
    02a_104501_overtake_front_<clip>.mp4   # one moment, two cameras
    02b_104501_overtake_rear.mp4
    klip.txt               # each file, its moment and the part to use
    action-01.mp4          # with --render: the finished short
    action-01.fcpxml       # with --render: the same cut for Final Cut Pro
  overhalinger-01/         # one series per theme (needs at least 2 moments)
  overhalet-01/
  indhentninger-01/
  knae-01/
  styrt-01/                # own crash, from GoPro telemetry
  mulige-styrt-01/         # other riders: possible crashes to check
  grus-01/                 # riders out on grass or gravel
  afkoersler-01/           # own bike over the edge of the track
  index.html               # the shorts + every clip of the day, by type
  moments.json             # what was found and how each camera was synced
```

**Look-alikes.** With pictures (`videobrowser pictures`), a moment that looks
like a better-scored one of the same day is left out (`klip.txt` /
`moments.json` say "dropped: looks like ..."). The test is the cosine of the
two moments' picture vectors after taking away the day's mean vector: raw
CLIP vectors of one day's track footage are all alike (median 0.93 between
moments on the first 531 moments), so raw cosine cannot tell a repeat, while
day-centred the median pair is about 0. `--dedup` sets the threshold (default
0.9, `0` keeps them all). On those 531 moments 0.9 left out 64 (12%): 27 of
them the same recording under 30 s from the kept one, 13 voted up, 11
down, only 1 with the opposite vote to the moment it looks like; 0.8 would
leave out 159 and 0.95 only 22. Moments without a picture, own crashes and
off-tracks, and days with fewer than 5 pictured moments are never touched.

**The same footage in several folders.** `videobrowser copies -o output`
finds recordings that hold another recording's footage (Final Cut's re-wrapped
copies, trimmed exports, a card dumped twice), from the pictures: 40 seconds
spread over the recording must match (cosine 0.97+) seconds of another
recording of the same day, at least 80% of them at one and the same offset.
It lists them and the folders that hold nothing but copies, and stores them:
`scan` then skips the copies, `shorts` leaves them out, the rating page hides
their moments, and a vote on a copy's moment is passed on to the same seconds
of the original. Of two copies the one best placed in time is kept (GoPro
GPS, then RaceBox), then the longest, then a camera's own file over a Final
Cut one. Nothing is deleted; `--dry-run` only lists.

**Finished cuts.** `shorts --render` also writes each short as one 1080x1920
`.mp4` (NVENC when the machine has it, else x264). Every piece's sound is
re-encoded and faded in and out over 30 ms before the pieces are joined, so
there is no click where a piece starts or ends mid-wave, and each piece's
sound is cut or padded to its picture so they stay together. Beside it,
`<short>.fcpxml` (FCPXML 1.9) is the same cut as a Final Cut Pro timeline
on the original GoPro files, with their in and out points on the files' own
timecode. Final Cut centres the 9:16 crop (`fill`); reframe it there. When
Final Cut runs on another machine, `--fcp-path-map FROM=TO` rewrites where
the files are, e.g.
`--fcp-path-map "\\192.168.50.2\FinalCutDump=/Volumes/FinalCutDump"`.

**Shorts of the best clips.** `reels` joins clips that are already cut into
finished shorts, one series per theme, best clip first:

```bash
videobrowser reels -o OUT --dry-run              # what would go in, and how many clips at other thresholds
videobrowser reels -o OUT                        # clips scored 50% or more
videobrowser reels -o OUT --threshold 70         # pickier
videobrowser reels -o OUT --theme overhalinger --date 2026-08-15
videobrowser reels -o OUT --date 2026            # a whole year, or a month: 2026-08
```

They land in `OUT/reels/over-50/` (one folder per threshold, and one of
its own for a run with `--theme` or `--date`; a rerun replaces the shorts in
its folder): `bedste-01.mp4` with the best of each theme in turn, then `overhalinger`, `taet-paa`,
`grupper`, `kurver`, `styrt-og-skred` and `blandet`, up to three of each
(`--per-theme`) and 50 s long (`--seconds`). `klip.txt` lists each short's
clips. The score is the mean of the learned score and Claude's (`judge`). A
down vote always leaves a clip out, an up vote lifts it into the upper half
and a "great" is always in. The theme is what Claude saw, else the
detector's. At most 10 s of each clip is used (`--clip-seconds`), and HDR
clips are left out.

Every short has a caption on the tarmac below the middle, clear of the apps'
own buttons: a suggestion for its theme (`CAPTIONS` in `captions.py`), or your own.

```bash
videobrowser reels -o OUT --theme kurver --caption "All this effort to end up where I started"
videobrowser reels -o OUT --claude              # Claude writes new ones
videobrowser reels -o OUT --no-captions
videobrowser reels -o OUT --clip f3f49b7d --clip 630665204e --name slower --caption "..."
```

`--caption` can be repeated; a theme's shorts then take turns. `--clip` makes
one short of clips you pick, in that order, as `OUT/reels/udvalgt/NAME.mp4`.
The keys are in the list from `--dry-run` and in `klip.txt`. A short of picked
clips has no text without `--caption` or `--claude`.

With `--claude`, Claude looks at three frames of every clip and writes the
captions, some with a punchline that comes in after three seconds, and picks
the lettering, the place and the colours so the shorts do not all look alike.
Beside each short, `<short>.md` has the same caption and a text to post it with. It does not repeat
captions from earlier runs (`OUT/reels/tekster.json`). Needs the `judge` extra
and key. Read the texts before posting: they are written from a few stills.

**Cameras on one clock.** Every recording of a day starts from its GoPro GPS
time. Overlapping recordings (front, rear, helmet) are then laid on top of
each other by matching their GPS tracks, or on the RaceBox log when a session
overlaps. Engine sound refines the result when both cameras' loudness
envelopes match clearly; otherwise GPS stands. Turn the audio step off with
`--no-audio-sync`.

**Themes.** Event meaning depends on which way the camera faces. The scan
reads it from the picture: at 101 moments spread over each recording it
compares two consecutive frames, and the scene grows towards a camera looking
ahead and shrinks into one looking back (`facing by scene flow: ...` in the
log, with the votes). Without a clear reading the mount guess decides (`rear`,
`rear_right`, `rear_rotated` look back, everything else ahead).
`videobrowser facing -o output` (optionally `--date`) re-reads it for an
existing scan without a full `scan --force`. When a camera stays unclear,
fix it by hand: `videobrowser facing -o output --set GX=front --set GH=rear`
applies to every recording whose id contains that text, now and in later
scans. `videobrowser facing -o output --clear` forgets those and measures
again:

| Theme | Rule | Reliability |
|-------|------|-------------|
| Overhaling | front `approaching` ends, rear `receding` starts within -1.5..+5 s | good with front + rear |
| Bliver overhalet | rear `approaching` ends, front `receding` starts within -1.5..+5 s | good with front + rear |
| Indhenter | front `approaching` for 1.5 s+ that is not an overtake | good |
| Duel | `rider_pass`: two other riders' bike boxes in view swap which one is nearer (box height, 15%+ apart, each order held 0.6 s, swap within 3 s); scores higher when they also swap left/right. Boxes that jump between frames (tracker swapped ids) do not count | needs tuning on real footage |
| Knæ i asfalten | `kneepuck_visible` | as the puck detector |
| Styrt (own) | accelerometer jolt >= 3x gravity, moving >= 30 km/h before, stopped after (GPS samples without a fix do not count, and the picture must stop moving too) | needs real crash data to tune |
| Muligt styrt (others) | `rider_down`: a bike box loses its rider while a person box appears beside it, or the bike box turns low and wide while out on grass/gravel | candidates to check by hand |
| Ude i gruset | `off_track`: the ground under a rider's box turns from asphalt to green grass or pale gravel for 0.6 s+; ground the colour of the road under the camera's own bike never counts (sunlit asphalt can look like gravel) | candidates to check by hand |
| Afkørsel (own) | `own_off_track`, front camera only: the middle of the picture (the ground the bike rides onto) turns from asphalt to grass or gravel for 0.8 s+ after 3 s+ on asphalt; asphalt the colour of the last road frames never counts. Judged on the pace of the 6 s before it, since it slows the bike | needs tuning on real footage |
| Action | any other event, for the mixed shorts; also `kerb_close` (a red-and-white kerb covers 4%+ of the lower frame for 4+ frames) | |

`rider_down`, `off_track` and `own_off_track` are found during the scan (`incidents.py`), so
footage scanned before they existed needs `scan --force` to get them; the
same goes for `rider_pass`. Each piece is the whole vertical clip that covers it (with its
overlay, if it has one), copied; `klip.txt` says which part the moment is. A piece no clip covers
(e.g. the rear half of an overtake) is cut from the source with a crop that
looks into the corner, and never has the overlay.
The scan drops events where the bike stands still (below 10 km/h GoPro GPS
speed, `scan --min-speed`). `horizontals`, `verticals` and the shorts then
all leave out clips and moments where the bike stands still or rides below
40 km/h (paddock, pit lane; `--min-speed` on each), by the same rule; the
shorts only cut tighter. Only own crashes skip this check. `--min-speed 0`
turns the checks off.

Footage without GoPro GPS (e.g. `.mov` files re-wrapped by Final Cut, trimmed
or exported clips, other riders' clips) is judged by the picture: does the
camera ride on a moving bike? Scene motion alone cannot tell, since a camera
waved about in the paddock moves the picture as much as the track streaming
past. What a camera on a bike has, and one in the hand lacks, is a part of
the picture that stays put while the rest moves (fairing, dash, tail). The
scan finds those blocks per recording (still and textured in most moving
frames) and stores, per second, the share of frames where the scene streams
past while they hold still (`riding` in `scan.sqlite`). A moment is on track
when half its frames ride. This beats RaceBox speed laid on by scene motion,
whose timing can be off. Change is measured at 320 px against each block's
own texture, so soft, low-contrast scenes stream too. The scan log says how
close each recording came (`riding: ... streaming median ..., N bike blocks
holding still`). When a recording shows no part of a bike (helmet camera,
all in the hand), RaceBox speed decides where the recording is placed on the
log. Scene motion alone never makes a moment track, since a camera in the
hand moves as much; with another rider (a person on a bike) in view while
the scene streams past at track pace it does, which is what keeps helmet
camera moments without RaceBox speed. Without any of these the moment is
left out. Rescan
with `--force` to get it.

**Something to see.** Every moment (and every clip in `horizontals` and
`verticals`) needs another rider in view (a bike box 3%+ of the frame
height with a person on it, so not a parked bike or the camera's own bike
filmed by hand) or a red-and-white kerb close by; own
crashes and own off-tracks are exempt. Moments are ranked by how much there
is to see per second: each rider in view (up to four) counts fully when its
box is 15%+ of the frame height and less the farther off it is, and a kerb
close by counts half. Overtakes and duels weigh 1.5x, a knee down adds one;
own crashes and off-tracks keep their own score. The scan stores this per
second (`action` in `scan.sqlite`, with the nearest rider's height); days
scanned before it need `scan --force` to get the check.

**Session over.** When a session ends the marshal posts blink a red lamp
and everyone rides into the pit lane. The scan looks for a small, bright red
spot above the track (not on a rider) that comes, goes and comes back within
a few seconds, and stores it per second (`action` in `scan.sqlite`). Leaving
moments and clips with it out is switched off for now (`shorts.RED_LAMP_GATE`):
on real footage it fired all through the sessions on the rear cameras. Every piece of a short is at least 8 s long,
widened around its middle; a moment on a recording shorter than that is
left out. Days scanned before need `scan --force`.

**Why a moment is in.** `klip.txt` ends each line with why the moment was
kept (riders in view, kerb, and where the pace came from: `GPS 87 km/h`,
`RaceBox 74 km/h` or `riding 92% of the time`). `moments.json` has the same
under `why`, and lists the moments left out under `left_out`, with the
reason last.

**Recordings without a date** (no creation time, or a placeholder such as
1904 or 1970 written by an editor) go to `shorts/unknown/`. Each gets a
timeline of its own there, so they never pair up as overtakes or push each
other's moments out; file names and `klip.txt` show the time into the
recording instead of the clock.

Cars, vans and trucks mark the paddock: there are none on track. The scan
asks the detector for them beside the riders (they never become rider
tracks) and drops events with a vehicle in view at least 40% of the time
(`scan --max-vehicle-share`), so they never become clip windows for
`horizontals`, `verticals` or the shorts. The shorts check their moments
again from the per-second share stored in the scan (`shorts
--max-vehicle-share`). Only boxes at least 8% of the frame high count, so a
car far off behind the fence does not, and riding past a marshal's car for a
second or two stays under the share. `0` turns the check off; days scanned
before this need `scan --force`.

With RaceBox sessions in `--sessions-dir` (default `<out>/sessions`), footage without GoPro GPS is laid on the RaceBox log by
matching its scene motion against the RaceBox speed (pit stops and out-laps
make the pattern), searched within a few minutes of the camera clock. A clear
match gives it RaceBox speed and turn rate, so the speed checks and the
look-into-the-corner crop work as with GoPro GPS, and its start time is
corrected for the shorts. The scan log says why a recording was not matched
(e.g. `weak match r=0.31`, `ambiguous r=0.62 vs 0.58 elsewhere`, `no RaceBox
log near the camera clock ...`). Scene motion is median-filtered over a
minute and capped first, so a camera picked up in the paddock does not look
like a session.

Scene motion lands within seconds at best, and sometimes half a lap off.
At a venue with bridges over the track, the scan then looks for them:
Knutstorp's "Porsche Center Malmö" and "Förenade Bil" bridges, and
Anderstorp's "PORSCHE" bridge. A bridge's underside is a long, nearly level
edge (12°, 20° from a side mount), dark above with sky below, rising up the picture and leaving over the
top edge. Every mount sees it, shadow and fairing don't hide it, and
nothing else on the lap looks like it. RaceBox gives the time the bike is
under each bridge from the distance along the track past the start line:
56 m and 666 m at Knutstorp (where the underside leaves the picture), and
0 m at Anderstorp (RaceBox's line taken as the painted line under the
bridge, the second of two 18 m apart). The picture is searched at 12.5 fps ±40 s around three
of those times, and the start most bridge passes agree with (two or more;
one alone lines up with some bridge near almost any start) wins. Where scene motion found nothing,
or nothing with a bridge near, a recording of 250 s or more is searched
whole and laid on
every bridge pass within a day and a half of the camera clock (camera clocks
set to local time are hours off); that needs six bridge passes on RaceBox's
and 1.5 times the next best start. It is skipped (it decodes the whole
recording) when RaceBox has fewer than six bridge passes in any stretch as
long as the recording, or when the camera is pitched so far down that under
2 % of the picture is sky.

The painted finish line then sets the start to the frame: every frame is
decoded ±0.35 s around each crossing (where the bridge leaves the picture
depends on the camera's height and pitch), and the finish line is the last line
with 30 m of clear track after it (grid and start lines lie 13-50 m before
it). Two crossings or more must agree; otherwise, as where the line is in
shadow, the bridge start stands. The scan log says `laid on RaceBox by the
bridge (bridge: 8 of 8 landmark passes ...; finish line 3 of 4 crossings,
-0.04 s, ...)` or why not.

The bridges also tell the shorts when a recording without GPS is on track:
the pit lane does not pass under them, so from the first bridge pass until
100 s without one the bike is on track, and moments outside count as
paddock. A recording placed on RaceBox goes by RaceBox's bridge times; one
the scan searched whole by the passes it saw (one missed pass tolerated).

Venues without a bridge (Padborg Park) go by the finish line alone: every
frame ±40 s around the fastest crossing, then ±0.5 s around each other
crossing for every start that gives. The start most crossings agree with
(two or more) wins; a recording with one crossing only is placed by it
within 10 s of scene motion. The scan log says `laid on RaceBox by the
finish line (4 of 5 crossings on the line, spread 0.02 s, ...)` or why
not. Either way the start source is then `racebox-line`, and overlays and
shorts use it. Days scanned before this need `scan --force`.

To check one recording by hand, `videobrowser finish-line VIDEO [VIDEO ...]
--sessions-dir output/sessions --near START_UTC --frames passes/` prints the
bridge passes and lines found in each window searched, the placement, and
saves the three frames before each pass with the edges or lines it saw
drawn. `START_UTC` is the scan's `start_utc` (epoch s) for the recording;
`--no-bridge` goes by the finish line alone.

The shorts then match each camera's remaining recordings of the day at once
(one clock error per camera): hours of footage with pit stops between
sessions match where a single recording does not, paddock-only recordings
included. That placement is only good to a minute or so at session edges, so
it supplies speed (paddock or track) but not start time or turn rate. A
recording still unplaced is checked against the RaceBox log at both readings
of its camera clock: a moment with the bike in under both is dropped as
standing still, and one where it may be riding counts as slow and is
left out too, since it is not sure.

Overlays (RaceBox and telemetry HUD) only go on footage whose link to the
RaceBox log is sure: GoPro GPS time, or a clear scene-motion match. Other
footage is exported without overlay rather than with one that may be off.

Outputs scanned before this feature have no per-recording metadata yet; pass
the source folders once: `videobrowser shorts -o output inputclips`.

| Flag | Default | Purpose |
|------|---------|---------|
| `--date` | all | Only this day (repeatable) |
| `--short-seconds` | 50 | Max length of each short |
| `--max-action` | 0 | Max mixed action shorts per day (0: no limit, one for every moment) |
| `--no-audio-sync` | off | Sync cameras by GPS only |
| `--no-crash` | off | Skip crash detection |
| `--min-speed` | 40 | Track speed (km/h): slower moments (standing still, paddock) are left out |
| `--dry-run` | off | Only write `moments.json` and `index.html` |
| `--jobs` | CPU threads / 4, max 4 | Clips cut from the GoPro files at once |
| `--no-ratings` | off | Don't register the moments in the ratings database |

---

## Ratings database

`shorts`, `horizontals` and `verticals` register every moment they cut in a
local SQLite file, `~/.videobrowser/ratings.sqlite` (set
`VIDEOBROWSER_RATINGS` to use another file; `--no-ratings` skips it). It is
kept apart from `scan.sqlite`, so votes outlive a rescan, and one file covers
every output folder. Per moment it stores the day, recording, theme, the
detector features behind it (riders in view, kerb, speed and pace, riding
and car share, event types, ...), the hand-tuned score, and where this
machine keeps its files.

Votes (up, down, cleared, plus tags) are append-only; the latest counts. A
vote also goes to the same footage in the other outputs (the vertical and
landscape clips of a short's moment), and a moment a rescan moved a little
keeps the vote of the old one it overlaps.

### Rating

```bash
videobrowser rate                 # opens http://127.0.0.1:8765/ in the browser
videobrowser rate -o ~/scan-out   # only moments with files in that output folder
videobrowser vote path/to/clip.mp4 down --tag boring
videobrowser ratings stats
```

`rate` runs a small web server on this machine and serves the clips straight
from disk; it needs no network. One moment at a time plays on a loop (a
short's moment shows all its cameras side by side). Keys: `↑`/`K` up,
`↓`/`J` down, `0` clear, `→`/space next, `←` back, `1`-`9` toggle the quick
tags, which can also be clicked (add your own with `--tag`).

By default it goes in rounds of 15 unrated moments, in random order. The
score is learned from how moments rank *within a day*, so a round goes
mostly to the days where a vote teaches it most: days with no votes, or few
of the rarer kind (an up and a down on the same day make a pair). No day
takes the whole round; within a day the picks are spread across its score,
and a day with far more downs than ups draws from its better-scoring part
(and the other way round). Each moment shows its day's count, like
"2026-07-31: 5 up, 27 down (needs ups)". At the end of a round the score is
re-weighed from the votes and the next round drawn (until the learned score
exists, the hand-tuned score draws the rounds). The order menu also offers
time order, best score first and most uncertain first. `--host 0.0.0.0`
opens it to other devices on the network (a phone on the same Wi-Fi).

**Tag rounds.** "Tag rounds" in the order menu asks about the quick tags the
picture cannot tell yet (`tags.py`): for each tag with 3 or more tagged
moments a provisional picture model is fitted, and the round shows the 15
unrated moments those models are least sure of (probability nearest 50%),
the tags with the fewest examples first and taking turns. Each shows the tag
it asks about, e.g. "great? 48%": tag it if it is, and vote either way. On
the first votes that means "great" (24 tags) and "bad picture" (6), which
the picture models cannot use yet.

**A vs B.** The order menu's "A vs B" shows two moments of one day side by
side: `←` the left one is better, `→` the right one, `↓` or `=` as good,
space skips. An up/down vote says nothing about which of two good moments
is better; this does. The pairs are the ones the model is least sure how to
order: close scores, and pictures unlike any voted moment's (the moments'
mean picture vectors, after `videobrowser pictures`). Pairs the votes
already order (one up, one down), the same seconds twice, pairs skipped while
the page runs and pairs already answered are not asked. Rounds are 10 pairs, then the score is re-weighed.
The answers are stored in the ratings database (`comparisons`), travel with
`ratings sync` like the votes, and train the score with them: a
Bradley-Terry term on the score difference is added to the logistic loss,
one comparison weighing as much as a vote. `train` reports how many
held-out comparisons on unseen days it orders right.

### Learned score

```bash
videobrowser train             # learn from the votes, score every moment
videobrowser train --explain   # what the votes say, in plain words
videobrowser train --list      # trained models; * is the one in use
videobrowser train --use 3     # go back to model v3
```

A logistic regression (plain numpy, L2 10) on each voted moment's features:
riders in view and the nearest one's size, action per second, scene motion,
length, cars in view; the bike's own riding (speed, top and lowest speed,
speeding up or slowing, sharpest turn, time in corners); and the other riders
(time with one or a group in view, how fast the nearest one grows in the
frame). A number a moment lacks (no GPS, say) counts as an average one.

Which features: a rule fixed beforehand, not tuned on the held-out score. A
number must be there for at least half the voted moments, and nothing that
mostly tells the day or camera setup apart is used (time of day, cameras,
GoPro GPS, theme, event types, "no X stored" flags). The rest (kerb, braking
and acceleration in g, deepest lean, ...) are in `learn.HELD_BACK` until
enough votes carry them. On the first 148 votes this gave an AUC of ~0.74 on
unseen days, against ~0.55-0.63 with everything in; it is the best of a small
search, so read it as hopeful, not proven. It needs at least 6 votes, some up
and some down. The rating page re-trains between rounds and when it stops. A
vote a moment only got from the same footage elsewhere counts once; a
"great" tag counts twice.

The held-out AUC is measured with whole days held out and each day's
moments compared only with each other (clips from one day look alike and get
the same vote, so random folds flatter the model, and a day's own mix of ups
and downs would look like signal).

`shorts` then ranks moments by a blend: the learned score counts 0% below 30
votes, rising to 100% at 200, against the hand-tuned score's rank, and scaled
by how well it predicts unseen days: 0% at AUC 0.5 (a coin toss), full at 0.8.
With votes from fewer than 3 days there is no honest estimate and it counts
0%. Your own
crash and off-track moments always come first. Each moment's `why` says what
the model gave it.

### Pictures

With the `pictures` extra installed, `scan` also embeds one frame a second
with a CLIP image model (open_clip `ViT-B-16`, DataComp-XL weights, about
600 MB downloaded on first use) and stores the vectors in `scan.sqlite`.
It runs on one frame a second, next to the detector's five; `--no-pictures` leaves it out.
Recordings scanned before this get their pictures without a rescan:

```bash
videobrowser pictures -o OUT            # every recording without pictures yet
videobrowser shorts -o OUT              # puts them in each moment's features
videobrowser train --explain
```

`pictures` is mostly limited by reading the files (from a NAS, say). GoPro
files have a keyframe about every second, so only those are read, about
half the file. Files where every frame is a keyframe (ProRes exports from
Final Cut) are read one frame a second by seeking, with PyAV (in the
`pictures` extra); without PyAV they are read whole.

`pictures` also gives the moments in the ratings database that have no
picture yet theirs (those only `verticals` or an older `shorts` run
registered), so every vote can use them; `--no-ratings` leaves that out.

Each moment then gets two kinds of inputs for the learned score:

- **Looks**: how much the picture matches one plain description against
  another, 0..1, with no votes needed: racing on track vs parked in the
  paddock (`look_track`), leaning into a corner, a rider right ahead, a
  group racing, kerbs beside the bike, grass or gravel, the dash filling
  the view, sharp vs blurry or dark (`pictures.LOOKS`).
- **Looks like your up votes** (`looks_liked`): the votes of the 15 voted
  moments whose picture is most alike, from other days only, so it is judged
  the way a new day will be. It counts from 20 voted moments with a picture.

Both join the model once half the votes carry them, by the same rule as the
other features. The model then stores the voted moments' vectors (about 1 KB
each) with its weights.

### The clip judge (Claude)

```bash
pip install -e ".[judge]"                 # the anthropic package
videobrowser judge --dry-run              # what it would cost, no key needed
videobrowser judge --voted                # the moments you voted on first
videobrowser judge --budget 10            # every moment, for at most $10
videobrowser judge --evaluate             # does it help the learned score?
```

`judge.py` sends 4 frames spread over each moment's cut file (the short or
vertical the rating page plays, long side 640 px) to Claude (Sonnet 5.5 by
default) and asks for a score from 0 to 10, one word for what happens
(overtaking, following close, cornering lean, empty track, ...), five fixed
yes/no labels (a rider close by, a pass, deep lean, an incident, nothing
happening) and a one-line reason. The prompt knows nothing of your votes.
The key comes from `ANTHROPIC_API_KEY` or the file
`~/.videobrowser/anthropic_key`.

Answers are kept in the ratings database (table `judgments`) per moment,
model and prompt version, so a moment is judged once and a rescan keeps the
answer. `--budget` (default $5) stops a run before it spends more than that.
With Sonnet a moment costs about $0.006, so 100 new ones are about $0.60;
Haiku (`--model claude-haiku-5-5`) is about a twentieth of that. Only one
model's answers are used, the one that judged the most moments, so stay with
one. Moments whose files are gone from this machine are skipped.

`train` uses Claude's score as a stand-in vote on every moment you have not
voted on (8 of 10 counts as 80% up); your own vote always wins. So after a
track day, `judge` and `train` teach the score without any rating, and a
short round now and then keeps it to your taste. The score is not an input
of the model, so `shorts` can rank new moments before they are judged.

Rounds, tag rounds and A vs B on the rating page leave out moments Claude
gave 0 or 1 (your own crashes and off-track moments are still asked), and
rounds prefer moments where Claude and the learned score disagree. The other
orders show everything. The page shows what Claude said under "why".

`--evaluate` prints the raw score's AUC within days (no training) and the
learned score's AUC on unseen days, trained on your votes alone and with
Claude's scores added. On 434 votes that was 0.695 and 0.698: the same,
within the noise. On the 317 voted moments Claude had judged it was 0.618
and 0.640, and Claude's score alone 0.699.

### Searching the pictures

```bash
videobrowser search "a motorcycle lying on its side in the gravel" -o OUT
videobrowser search "two motorcycles side by side in a corner" -o OUT --date 2025-06-29 --top 10
```

The picture model also reads text, so a description is compared with every
stored second of footage (`search.py`). Each hit is one stretch of footage
(hits closer than 8 s count once), with its day, recording, time and the
moment it lies in when there is one (and your vote on it). Copies
(`videobrowser copies`) are not searched. Describe what the picture shows,
not what it means: "a motorcycle lying in the grass by the barrier" finds a
crash, "a great overtake" finds little. The rating page has the same search
in its header: Enter ranks the page's moments by how well their picture
matches, empty goes back.

### Laps from the picture

```bash
videobrowser laps -o OUT                 # laps.json, and the laps tables in scan.sqlite
videobrowser laps -o OUT --date 2026-08-14 --cut   # also cut the day's best lap from every camera
```

No GPS needed: a lap is the same track seen again, so a recording's
pictures (`videobrowser pictures`) repeat with the lap time (`laps.py`).
Each on-track second is matched to a place on one reference lap of that
recording, and a lap ends where the place wraps round. Parked and pit-lane
stretches (pictures that do not change) are left out.

- **Track per day**: days whose lap times agree and whose reference laps
  look alike are one track. RaceBox `.vbo` sessions (`--sessions-dir`) name
  it (their `Venue`); without them the tracks are "track 1", "track 2".
- **Finish line and corners**: where a recording has GoPro GPS and the
  track's RaceBox start line is known, the finish line is put on its laps,
  and from there on every recording of the track whose reference lap lines
  up with it. Corners are where the GPS heading turns fastest. Without GPS
  on a track, laps start at a lap mark shared by its recordings and are
  split in thirds. `--no-gps` skips reading GPS.
- **Best lap**: per day the fastest lap within 12 % of its recording's
  median, timed by every camera that filmed it (their clocks lined up by the
  lap times they share). `--cut` writes it to `OUT/best_laps/<day>/`.
- **Overtakes per lap**: the shorts' overtake and overtaken moments
  (front camera hands a rider to the rear one) counted per lap.

Checked on 20 recordings with GoPro GPS at Knutstorp (2025-2026): 69 of 74
laps found, lap time 0.56 s off in the median and under 1.8 s for 9 in 10.
Against RaceBox's best lap of the day: within 0.2 s on 5 of 10 days, 0.6 s
quicker on 2 (an error here, or a session RaceBox did not log), and 1-3 s
slower on 3 (RaceBox's best lap is likely not on video). All 10 days with laps landed on the right track (Knutstorp,
Anderstorp).

### Leftover rows

`videobrowser cleanup -o OUT --dry-run` lists the rows in `scan.sqlite` left
over from earlier scans, with how many rows each has per table: overlays
(RaceBox's data overlay rendered with an alpha channel, which scan now skips,
but whose picture vectors are still stored) and "unknown" recordings whose
file was scanned again on its real day. It deletes nothing; there is no
option for that yet.

### Local proxies

```bash
videobrowser proxies -o OUT            # every recording; --date for one day, --jobs N at once
```

Scan and `pictures` look at 640-pixel frames but read every 4K file whole,
often from a NAS at ~100 MB/s. `proxies` makes, once per chapter file, a copy
at most 640 px on its long side under `OUT/proxies` (H.264, NVENC when there
is one, a keyframe a second, no sound; about 1/30 of the original). From then
on scan and `pictures` decode the proxy where there is one. GoPro telemetry
and sound are still read from the original, and everything a person watches
(verticals, horizontals, shorts, `--render`) is still cut from the original.
Copies (`videobrowser copies`) and overlays with an alpha channel get none.

### Checking the camera profiles

`videobrowser profiles -o OUT` compares each recording's camera profile with
its pictures: the "dash fills the view" look averaged over its seconds on
track. A recording not called cockpit where that is 45% or more is listed as
clearly wrong (all 4 looked at were onboard cameras), and a band below that
as worth a look; the look does not tell every mount apart (cockpit cameras
sit at 25% median, "ground" at 14%). `--write-map FILE` writes a camera map
that keeps each recording's rotation ("cockpit@180"; `--set ID=PROFILE` adds
one by hand), for

```bash
videobrowser scan INPUTS -o OUT --map FILE --force --only GX011399 ...
```

Which way up a picture is cannot be read from the stored vectors (CLIP's
"upside-down photo" scores upright footage high too), so that is not checked.

### Quick tags from the picture

`train` also learns the quick tags from the pictures (`tags.py`): for each tag
with at least 20 tagged moments, a small logistic regression on the moments'
picture vectors tells the tagged ones from the voted moments with no tag. A
tag is used only when it scores an AUC of 0.75 or more on days it has not
seen (whole days held out, as for the learned score); `train --explain`
lists every tag with its counts and AUC. On the first 325 votes: paddock
0.97, wrong theme 0.90, boring 0.83 (used); great 0.42 (not); bad picture,
wrong camera and not together have too few tags yet.

The tags that are used then:

- are inputs of the learned score (`tag_paddock`, ...), a voted moment's own
  value coming from a tag model that did not see its day;
- make `shorts` leave out a moment the picture calls the paddock (or a bad
  picture) with 90% or more, and move one it calls the wrong theme with 90%
  or more to the mixed action shorts, with the reason in `klip.txt`
  ("left out: probably paddock 96% (picture)"). Own crashes and off-tracks
  are never touched. `--no-picture-tags` turns this off;
- show on the rating page under "why", e.g. "probably paddock 87% (picture)".

The picture tells that a theme is wrong, not which one is right (the tags do
not say that either), so a wrong theme is never turned into another theme.

### Skipping low scorers

`shorts`, `horizontals` and `verticals` take:

| Flag | Default | Purpose |
|------|---------|---------|
| `--min-score P` | 0 (off) | Leave out what the learned score rates below P (0..1) |
| `--top PCT` | 0 (off) | Keep only the best PCT percent per day |
| `--explore SHARE` | 0.1 | Keep this share of the left-out ones anyway, marked "explore" on the rating page |

Exploring keeps the model seeing what it rates low; without it a threshold
only ever confirms its first guesses. The same moments are explored on every
run. Your own crash and off-track moments are never left out, and without a
trained model nothing is. Left-out moments are listed in `moments.json`
(`left_out`) with the score that dropped them.

### Sharing ratings between machines (Dropbox)

Put a `sync_dir` in `~/.videobrowser/config.toml` on each machine, pointing
at the same Dropbox folder:

```toml
# macOS
sync_dir = "~/Dropbox/videobrowser-ratings"
```

```toml
# Windows (forward slashes, or doubled backslashes)
sync_dir = "C:/Users/tommy/Dropbox/videobrowser-ratings"
```

`rate` then syncs when it starts and stops, and `train` before it trains;
`videobrowser ratings sync [DIR]` syncs by hand. Each machine appends what it
registered and voted to its own `<machine id>.jsonl` in that folder and
reads the others'; the SQLite file itself stays out of Dropbox (two machines
writing one live database through Dropbox would corrupt it). It works
offline: at the track nothing is lost, and the next sync catches up once
Dropbox has. The latest vote on a moment counts, wherever it was cast. File
paths stay per machine, and each machine trains its own model from the
merged votes.

---

## How clips are matched to sessions

Video files carry a UTC creation timestamp (`com.apple.quicktime.creationdate`,
treated as `Europe/Copenhagen`). Each RaceBox `.vbo` stores UTC sample times.
A clip is matched to a session when their UTC time ranges overlap, so one session
can map to several clips (multiple GoPro chapters / camera angles) or a single
clip, automatically.

---

## Project layout

```
src/videobrowser/          # CLI, scan pipeline, clip cutting, RaceBox stage
src/videobrowser/racebox/  # VBO parser, lap timing, stats, Cairo overlay renderer, racebox.pro fetcher
tests/                     # pytest suite
```

---

## Manual RaceBox download

`videobrowser scan` fetches new sessions itself. To download them on their own:

```bash
videobrowser racebox-fetch output/sessions
# add --headful to watch the browser (e.g. if Bike Mode needs a manual click)
```

---

## License

videobrowser is free software under the GNU Affero General Public License,
version 3 only (SPDX `AGPL-3.0-only`). The full text is [LICENSE](LICENSE).
`pyproject.toml` sets `license = "AGPL-3.0-only"`.

`ultralytics` and `ultralytics-thop` are AGPLv3+, and `ultralytics-platform`
is AGPL-3.0-only. Those are compatible with this license.
`nvidia-nvshmem-cu13` is a proprietary NVIDIA CUDA runtime pulled in by
Linux PyTorch wheels and is accepted as an unmodified redistributable.
Details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Development

```bash
pip install -e ".[dev]"
pytest
```
