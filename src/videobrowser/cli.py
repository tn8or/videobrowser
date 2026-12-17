from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from videobrowser.db import ScanDB
from videobrowser.events import write_events_json
from videobrowser.gopro import (
    drop_duplicates,
    group_recordings,
    iter_video_paths,
    recording_day,
    sort_by_start,
    whole_recordings,
)
from videobrowser.motion import DEFAULT_THRESHOLD
from videobrowser.pipeline import ScanConfig, pick_device, scan_recording
from videobrowser.profiles import CameraMap
from videobrowser.riders import RiderTracker
from videobrowser.telemetry import DEFAULT_MIN_TRACK_KMH, STOPPED_KMH
from videobrowser.pictures import DEFAULT_DEDUP
from videobrowser.vehicles import DEFAULT_MAX_SHARE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="videobrowser",
        description="Find nearby riders, overtakes, and kneepuck moments in GoPro track-day video.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    scan = sub.add_parser(
        "scan",
        help="Analyse video files (events, clip windows, rider boxes) into scan.sqlite; cuts nothing",
    )
    scan.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Video files or folders (folders are searched recursively)",
    )
    scan.add_argument("-o", "--out", type=Path, required=True, help="Output directory")
    scan.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="TEXT",
        help=(
            "Skip any file or folder whose relative path contains TEXT "
            "(repeatable, case-insensitive substring)"
        ),
    )
    scan.add_argument(
        "--follow-links",
        action="store_true",
        help="Include linked files that point outside the input folders",
    )
    scan.add_argument(
        "--date",
        action="append",
        default=[],
        metavar="YYYY-MM-DD",
        help="Only recordings from this day (repeatable)",
    )
    scan.add_argument("--fps", type=float, default=5.0, help="Analysis frame rate (default 5)")
    scan.add_argument("--size", type=int, default=640, help="Max analysis side in pixels")
    scan.add_argument("--pad", type=float, default=10.0, help="Seconds of pad around each event")
    scan.add_argument(
        "--profile",
        default="auto",
        help="auto (classify from frames) | cockpit | side | side_left | rear | rear_right | ground | unknown",
    )
    scan.add_argument(
        "--map",
        type=Path,
        default=None,
        help="Optional cameras.json override. Not inferred from GoPro filenames.",
    )
    scan.add_argument("--model", default="yolo11n.pt", help="Ultralytics model path or name")
    scan.add_argument("--device", default="auto", help="auto | cuda | mps | cpu | coreml")
    scan.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    scan.add_argument(
        "--tensorrt",
        action="store_true",
        help="On cuda: run the detector as a TensorRT FP16 engine (built once next to the model)",
    )
    scan.add_argument("--force", action="store_true", help="Reprocess recordings already in the SQLite log")
    scan.add_argument(
        "--no-pictures",
        action="store_true",
        help="Don't embed one frame a second for the learned score (needs the pictures extra)",
    )
    scan.add_argument("--picture-model", default=None, help="open_clip MODEL:WEIGHTS for pictures")
    scan.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="TEXT",
        help="Only files whose path contains TEXT (repeatable), e.g. to rescan some files under the same input folder",
    )
    scan.add_argument("--previews", type=int, default=8, help="Annotated preview JPEGs per recording")
    scan.add_argument(
        "--lean-gate",
        type=float,
        default=20.0,
        help="Min IMU lean degrees to run kneepuck (ignored if no GPMF)",
    )
    scan.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Only analyze the first N seconds of each recording (debug)",
    )
    scan.add_argument(
        "--min-motion",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Drop events while the camera is parked (0 disables). Default 4.",
    )
    scan.add_argument(
        "--min-speed",
        type=float,
        default=STOPPED_KMH,
        help="Drop events below this GoPro GPS speed in km/h, i.e. standing still (0 disables). Default 10.",
    )
    scan.add_argument(
        "--max-vehicle-share",
        type=float,
        default=DEFAULT_MAX_SHARE,
        help="Drop events with a car, van or truck in view this share of the time, i.e. the paddock (0 disables). Default 0.4.",
    )
    scan.add_argument(
        "--max-clip-seconds",
        type=float,
        default=24.0,
        help="Max length of each clip window (default 24)",
    )
    scan.add_argument(
        "--max-clips",
        type=int,
        default=12,
        help="Max clip windows per recording (highest-scoring peaks, default 12)",
    )
    scan.add_argument(
        "--no-fetch",
        action="store_true",
        help="Do not auto-download RaceBox sessions before scanning",
    )
    scan.add_argument(
        "--sessions-dir",
        type=Path,
        default=None,
        help="Directory of RaceBox .vbo sessions (default: <out>/sessions)",
    )
    # Clip options from when scan also cut clips; accepted so old command
    # lines keep working, and ignored.
    for flag in ("--no-clips", "--no-overlay", "--no-racebox", "--no-vertical", "--no-landscape", "--no-shorts"):
        scan.add_argument(flag, action="store_true", dest=f"old_{flag[2:].replace('-', '_')}", help=argparse.SUPPRESS)

    for name, what in (
        ("horizontals", "landscape clips under <out>/clips plus the RaceBox overlay renders"),
        ("verticals", "1080x1920 follow-cam clips under <out>/vertical"),
    ):
        cmd = sub.add_parser(name, help=f"Cut {what} from a finished scan")
        cmd.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
        cmd.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
        cmd.add_argument(
            "--jobs",
            type=int,
            default=None,
            help="Clips cut at once (default: CPU threads / 4, at most 4)",
        )
        if name == "verticals":
            cmd.add_argument(
                "--no-corners",
                action="store_true",
                help="Leave out the front cameras' sharpest corners (cut from GPS turn rate)",
            )
        cmd.add_argument(
            "--overlay-shift",
            type=float,
            default=0.0,
            metavar="SECONDS",
            help="Experiment: let the overlay's speed and lean run this many seconds ahead of the picture "
            "(negative: behind). Use with --force to render again. Default 0.",
        )
        cmd.add_argument(
            "--no-overlay",
            "--no-racebox",
            dest="no_overlay",
            action="store_true",
            default=name == "verticals",
            help="No overlays at all (RaceBox, telemetry, date/time)"
            + ("; the default" if name == "verticals" else ""),
        )
        if name == "verticals":
            cmd.add_argument(
                "--overlay",
                dest="no_overlay",
                action="store_false",
                help="Put the telemetry overlay on the clips (shorts and reels made from them get it too)",
            )
        cmd.add_argument("--force", action="store_true", help="Cut clips again even if the file exists")
        cmd.add_argument(
            "--min-score",
            type=float,
            default=0.0,
            help="Leave out clips the learned score (videobrowser train) rates below this, 0..1 (0: off)",
        )
        cmd.add_argument(
            "--top", type=float, default=0.0, metavar="PCT",
            help="Keep only the best PCT percent per day by the learned score (0: off)",
        )
        cmd.add_argument(
            "--explore", type=float, default=0.1,
            help="Share of the left-out clips kept anyway, so the model sees its low picks too (default 0.1)",
        )
        cmd.add_argument(
            "--no-ratings",
            action="store_true",
            help="Don't register the clips in the ratings database (~/.videobrowser/ratings.sqlite)",
        )
        cmd.add_argument(
            "--min-speed",
            type=float,
            default=DEFAULT_MIN_TRACK_KMH,
            help="Leave out clips below this speed in km/h (standing still, paddock, pit lane), "
            "as the shorts do (0 disables). Default 40.",
        )
        cmd.add_argument(
            "--max-vehicle-share",
            type=float,
            default=DEFAULT_MAX_SHARE,
            help="Leave out clips with a car, van or truck in view this share of the time (0 disables). Default 0.4.",
        )
        cmd.add_argument(
            "--sessions-dir",
            type=Path,
            default=None,
            help="Directory of RaceBox .vbo sessions (default: <out>/sessions)",
        )
        cmd.add_argument(
            "--font",
            default="/System/Library/Fonts/Supplemental/Arial.ttf",
            help="TTF font used for overlay text",
        )
        if name == "horizontals":
            cmd.add_argument(
                "--stats",
                type=Path,
                default=None,
                help="Stats SQLite for lap bests (default: <out>/stats.sqlite)",
            )

    facing_cmd_p = sub.add_parser(
        "facing",
        help="Re-read which way each scanned camera looks (front/rear) from the picture, without a full scan",
    )
    facing_cmd_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    facing_cmd_p.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
    facing_cmd_p.add_argument("--size", type=int, default=640, help="Max analysis side in pixels")
    facing_cmd_p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMERA=front|rear|side",
        help="Fix the facing by hand for every recording whose id contains CAMERA, e.g. GX=front "
        "(repeatable; kept for later scans)",
    )
    facing_cmd_p.add_argument(
        "--clear",
        action="store_true",
        help="Forget every hand-set facing (for all days, also with --date) and measure again; "
        "combine with --set to start over",
    )

    search_p = sub.add_parser(
        "search", help="Find footage by describing it, e.g. \"two motorcycles side by side in a corner\""
    )
    search_p.add_argument("text", help="What the picture shows, in plain English")
    search_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    search_p.add_argument("--top", type=int, default=20, help="How many hits (default 20)")
    search_p.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
    search_p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")

    profiles_p = sub.add_parser(
        "profiles", help="List recordings whose camera profile does not fit what their pictures show"
    )
    profiles_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    profiles_p.add_argument(
        "--write-map", type=Path, default=None, metavar="FILE",
        help="Write a camera map with the profiles the pictures suggest, for scan --map FILE --force",
    )
    profiles_p.add_argument(
        "--set", action="append", default=[], metavar="RECORDING=PROFILE",
        help="Add a map entry by hand, e.g. trackday_GX-1434=cockpit@0 (repeatable)",
    )
    profiles_p.add_argument(
        "--write-roles", action="store_true",
        help="Make the cameras your \"wrong camera\" tags single out side cameras (not front): "
        "no extra angles, no corner moments (scan.sqlite is backed up first)",
    )

    proxies_p = sub.add_parser(
        "proxies", help="Make small local copies of the footage that scan and pictures read instead"
    )
    proxies_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    proxies_p.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
    proxies_p.add_argument("--jobs", type=int, default=2, help="Files made at once (default 2)")

    cleanup_p = sub.add_parser(
        "cleanup", help="List rows in scan.sqlite left over from earlier scans (overlays, old unknown copies)"
    )
    cleanup_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    cleanup_p.add_argument("--dry-run", action="store_true", help="Only list them (the only mode for now)")

    copies_p = sub.add_parser(
        "copies",
        help="Find recordings that are copies of another (same footage in another folder) from the pictures",
    )
    copies_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    copies_p.add_argument(
        "--dry-run", action="store_true", help="Only list them; store nothing and pass no votes on"
    )

    pictures_p = sub.add_parser(
        "pictures",
        help="Embed one frame a second of already scanned recordings (what the picture looks like), "
        "for the learned score; new scans do this themselves",
    )
    pictures_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    pictures_p.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
    pictures_p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    pictures_p.add_argument("--picture-model", default=None, help="open_clip MODEL:WEIGHTS (default ViT-B-16:datacomp_xl_s13b_b90k)")
    pictures_p.add_argument("--force", action="store_true", help="Embed again recordings that already have pictures")
    pictures_p.add_argument(
        "--no-ratings",
        action="store_true",
        help="Don't give the rated moments without a picture theirs (ratings database)",
    )

    laps_p = sub.add_parser(
        "laps",
        help="Laps from the picture alone (no GPS needed): track per day, lap times, sectors or corners, "
        "the day's best lap and overtakes per lap",
    )
    laps_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    laps_p.add_argument(
        "--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only report and cut this day (repeatable)"
    )
    laps_p.add_argument(
        "--sessions-dir",
        type=Path,
        default=None,
        help="RaceBox .vbo sessions: track names and the finish line (default: <out>/sessions)",
    )
    laps_p.add_argument(
        "--no-gps",
        action="store_true",
        help="Don't read GoPro GPS for the finish line and corners (laps then run from a lap mark of their own)",
    )
    laps_p.add_argument("--cut", action="store_true", help="Cut each day's best lap from every camera to <out>/best_laps")

    shorts = sub.add_parser(
        "shorts",
        help="Build per-day vertical shorts (mixed action + themes) from a finished scan",
    )
    shorts.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    shorts.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Source folders; only needed for outputs scanned before shorts existed",
    )
    shorts.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
    shorts.add_argument("--short-seconds", type=float, default=50.0, help="Max length of each short (default 50)")
    shorts.add_argument(
        "--max-action", type=int, default=0, help="Max mixed action shorts per day (default 0: no limit)"
    )
    shorts.add_argument("--no-audio-sync", action="store_true", help="Sync cameras by GPS only")
    shorts.add_argument("--no-crash", action="store_true", help="Skip crash detection from telemetry")
    shorts.add_argument(
        "--min-speed",
        type=float,
        default=DEFAULT_MIN_TRACK_KMH,
        help="Track speed in km/h: slower moments (standing still, paddock, pit lane) are left out (0 disables). Default 40.",
    )
    shorts.add_argument(
        "--max-vehicle-share",
        type=float,
        default=DEFAULT_MAX_SHARE,
        help="Drop moments with a car, van or truck in view this share of the time, i.e. the paddock (0 disables). Default 0.4.",
    )
    shorts.add_argument("--dry-run", action="store_true", help="Write moments.json and index.html only")
    shorts.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Leave out moments the learned score (videobrowser train) rates below this, 0..1 (0: off)",
    )
    shorts.add_argument(
        "--top", type=float, default=0.0, metavar="PCT",
        help="Keep only the best PCT percent per day by the learned score (0: off)",
    )
    shorts.add_argument(
        "--explore", type=float, default=0.1,
        help="Share of the left-out moments kept anyway, so the model sees its low picks too (default 0.1)",
    )
    shorts.add_argument(
        "--no-picture-tags",
        action="store_true",
        help="Don't leave out moments the picture says are the paddock, or move ones it says have the wrong theme",
    )
    shorts.add_argument(
        "--dedup",
        type=float,
        default=DEFAULT_DEDUP,
        metavar="SIM",
        help=(
            "Leave out a moment whose picture looks like a better one of the same day this much or more "
            f"(similarity of the day-centred picture vectors, -1..1; default {DEFAULT_DEDUP}, 0 keeps them)"
        ),
    )
    shorts.add_argument(
        "--no-extra-angle",
        action="store_true",
        help="Don't add a front camera's view of the same seconds to moments only a rear camera saw",
    )
    shorts.add_argument(
        "--no-corners",
        action="store_true",
        help="Leave out the front cameras' sharpest corners (cut from GPS turn rate as their own shorts)",
    )
    shorts.add_argument(
        "--no-ratings",
        action="store_true",
        help="Don't register the moments in the ratings database (~/.videobrowser/ratings.sqlite)",
    )
    shorts.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Clips cut from the GoPro files at once (default: CPU threads / 4, at most 4)",
    )
    shorts.add_argument(
        "--render",
        action="store_true",
        help="Also write each short as one finished 9:16 .mp4 and a Final Cut timeline (.fcpxml)",
    )
    shorts.add_argument(
        "--fcp-path-map",
        action="append",
        default=[],
        metavar="FROM=TO",
        help=r"Rewrite a path prefix in the .fcpxml, e.g. '\\nas\share=/Volumes/share' (repeatable)",
    )
    shorts.add_argument(
        "--sessions-dir",
        type=Path,
        default=None,
        help="RaceBox .vbo sessions for absolute time (default: <out>/sessions)",
    )

    rate = sub.add_parser(
        "rate",
        help="Vote on the cut moments in a local page in the browser (offline; ~/.videobrowser/ratings.sqlite)",
    )
    rate.add_argument(
        "-o", "--out", type=Path, default=None, help="Only moments with files in this output directory"
    )
    rate.add_argument("--host", default="127.0.0.1", help="Address to listen on (0.0.0.0: also other devices)")
    rate.add_argument("--port", type=int, default=8765, help="Port (default 8765; a free one if busy)")
    rate.add_argument(
        "--tag", action="append", default=[], metavar="TEXT", help="Extra quick tag on the page (repeatable)"
    )
    rate.add_argument("--no-browser", action="store_true", help="Don't open the browser")

    nudge_p = sub.add_parser(
        "sync-nudge",
        help="Move a recording's start on the day's clock by hand; the next shorts run uses it",
    )
    nudge_p.add_argument("day", help="Date label, e.g. 2026-07-31")
    nudge_p.add_argument("recording", help="Recording id, e.g. inputclips_GX-0005")
    nudge_p.add_argument(
        "seconds", type=float, nargs="?", default=0.0,
        help="Seconds later (negative: earlier) than its current start",
    )
    nudge_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    nudge_p.add_argument(
        "--to", metavar="RECORDING", default=None,
        help="Keep it this far from that recording's start, should its sync change",
    )
    nudge_p.add_argument("--clear", action="store_true", help="Forget the hand-set start: back to the automatic sync")

    reels_p = sub.add_parser("reels", help="Finished 9:16 shorts of the best clips, one series per theme")
    reels_p.add_argument("-o", "--out", type=Path, required=True, help="Scan output directory")
    reels_p.add_argument("--threshold", type=float, default=50.0, metavar="PCT", help="Only clips scored at least this, 0-100 (default 50)")
    reels_p.add_argument("--seconds", type=float, default=50.0, help="Max length of each short (default 50)")
    reels_p.add_argument("--clip-seconds", type=float, default=10.0, help="Longest part of one clip to use, from its middle (default 10)")
    reels_p.add_argument("--per-theme", type=int, default=3, metavar="N", help="At most this many shorts per theme, best first (default 3, 0: all)")
    reels_p.add_argument(
        "--theme", action="append", default=[],
        choices=("bedste", "overhalinger", "taet-paa", "grupper", "kurver", "styrt-og-skred", "blandet"),
        help="Only this theme (repeatable)",
    )
    reels_p.add_argument("--date", action="append", default=[], metavar="YYYY[-MM[-DD]]", help="Only clips from this day, month or year (repeatable)")
    reels_p.add_argument("--caption", action="append", default=[], metavar="TEXT", help="Text on the shorts instead of the suggested ones (repeatable: the shorts of a theme take turns)")
    reels_p.add_argument("--claude", action="store_true", help="Claude writes the captions and a text to post from the clips, and picks each short's look (about $0.10-0.20 a run; same key as judge)")
    reels_p.add_argument("--no-captions", action="store_true", help="No text on the shorts")
    reels_p.add_argument("--clip", action="append", default=[], metavar="KEY", help="One short of these clips, in this order (repeatable; KEY as --dry-run lists it)")
    reels_p.add_argument("--name", default="udvalgt", help="File name of the --clip short (default udvalgt)")
    reels_p.add_argument("--dry-run", action="store_true", help="List the shorts and their clips; make nothing")

    vote = sub.add_parser("vote", help="Vote on the moment a cut file belongs to")
    vote.add_argument("path", type=Path, help="A short piece, vertical or landscape clip")
    vote.add_argument("vote", choices=("up", "down", "clear"))
    vote.add_argument("--tag", action="append", default=[], metavar="TEXT", help="Tag (repeatable)")

    train = sub.add_parser("train", help="Learn a score from your votes (rate) and score every moment with it")
    train.add_argument("--explain", action="store_true", help="Print what the model weighs, in plain words")
    train.add_argument("--list", action="store_true", help="List the trained models and stop")
    train.add_argument("--use", type=int, metavar="VERSION", help="Go back to an earlier model instead of training")

    judge_p = sub.add_parser(
        "judge", help="Have Claude look at a few frames of each moment and score it (a learned-score input)"
    )
    judge_p.add_argument("--model", default=None, help="claude-sonnet-5-5 (default) or claude-haiku-5-5")
    judge_p.add_argument("--dry-run", action="store_true", help="Read a few moments' frames and print the cost; call nothing")
    judge_p.add_argument("--voted", action="store_true", help="Only moments you voted on")
    judge_p.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD", help="Only this day (repeatable)")
    judge_p.add_argument("--limit", type=int, default=0, help="Judge at most this many moments")
    judge_p.add_argument("--budget", type=float, default=5.0, metavar="USD", help="Stop before this run spends more than this (default 5)")
    judge_p.add_argument("--workers", type=int, default=4, help="Calls at a time")
    judge_p.add_argument("--force", action="store_true", help="Judge again moments that already have an answer")
    judge_p.add_argument(
        "--evaluate", action="store_true",
        help="Call nothing: how well the answers predict your votes, and the learned score with and without them",
    )

    ratings_p = sub.add_parser("ratings", help="The ratings database")
    ratings_p.add_argument("action", choices=("stats", "sync"))
    ratings_p.add_argument(
        "dir", type=Path, nargs="?", default=None,
        help="sync: the shared folder (e.g. in Dropbox); default sync_dir in ~/.videobrowser/config.toml",
    )

    sub.add_parser(
        "racebox-login",
        help="Log in to racebox.pro in Chrome (solve the captcha) and save the session for fetches",
    )
    rb_fetch = sub.add_parser(
        "racebox-fetch",
        help="Download new RaceBox .vbo sessions without scanning (scan does this itself)",
    )
    rb_fetch.add_argument("sessions_dir", type=Path, help="Folder to save .vbo files in")
    rb_fetch.add_argument("--headful", action="store_true", help="Show the browser window")

    line = sub.add_parser(
        "finish-line",
        help="Lay one recording on RaceBox by the bridge and the painted finish line, around a start (for tuning)",
    )
    line.add_argument("video", type=Path, nargs="+", help="The recording's video file(s), all chapters")
    line.add_argument(
        "--sessions-dir", type=Path, default=None, help="RaceBox .vbo sessions (default: output/sessions)"
    )
    line.add_argument(
        "--near",
        type=float,
        default=None,
        help="UTC start (epoch s) to search around, e.g. the scan's scene-motion start_utc; "
        "default: the camera clock",
    )
    line.add_argument(
        "--frames", type=Path, default=None, help="Save the three frames before each pass, lines drawn, here"
    )
    line.add_argument(
        "--no-bridge", action="store_true", help="Go by the finish line alone, also at venues with a bridge"
    )
    line.add_argument(
        "--side", action="store_true", help="The camera is on the side of the bike: bridges may show tilted more"
    )
    return parser


def shorts_cmd(args: argparse.Namespace) -> int:
    from videobrowser.exports import default_jobs
    from videobrowser.cuts import parse_path_map
    from videobrowser.shorts import build_shorts

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    build_shorts(
        out,
        inputs=[p.expanduser() for p in args.inputs],
        sessions_dir=(args.sessions_dir or (out / "sessions")).expanduser(),
        dates=args.date or None,
        max_seconds=args.short_seconds,
        max_action_shorts=args.max_action,
        audio_sync=not args.no_audio_sync,
        crashes=not args.no_crash,
        render=not args.dry_run,
        min_speed=args.min_speed,
        max_vehicle_share=args.max_vehicle_share,
        jobs=max(1, args.jobs) if args.jobs else default_jobs(),
        ratings=not args.no_ratings,
        min_score=args.min_score,
        top=args.top,
        explore=args.explore,
        corners=not args.no_corners,
        extra_angle=not args.no_extra_angle,
        finished=args.render,
        path_map=parse_path_map(args.fcp_path_map),
        picture_tags=not args.no_picture_tags,
        dedup=args.dedup,
    )
    return 0


def reels_cmd(args: argparse.Namespace) -> int:
    from videobrowser import reels
    from videobrowser.ratings import RatingsDB

    out = args.out.expanduser().resolve()
    if not out.is_dir():
        print(f"no folder {out}", file=sys.stderr)
        return 1
    if bad := [d for d in args.date if not re.fullmatch(r"\d{4}(-\d{2}){0,2}", d)]:
        print(f"--date is a year, month or day, like 2026, 2026-08 or 2026-08-15, not {bad[0]}", file=sys.stderr)
        return 2
    if not 0 <= args.threshold <= 100 or args.seconds <= 0 or args.clip_seconds <= 0:
        print("--threshold is 0-100; --seconds and --clip-seconds must be over 0", file=sys.stderr)
        return 2
    if args.clip and (args.theme or args.date):
        print("--clip picks the clips itself: leave out --theme and --date", file=sys.stderr)
        return 2
    if args.no_captions and (args.caption or args.claude):
        print("--no-captions goes with neither --caption nor --claude", file=sys.stderr)
        return 2
    if not re.fullmatch(r"[\w-]+", args.name):
        print("--name is letters, digits, - and _ only", file=sys.stderr)
        return 2
    db = RatingsDB.open()
    try:
        reels.build(
            db, out, threshold=args.threshold / 100, seconds=args.seconds, per_theme=args.per_theme,
            themes=args.theme or None, days=args.date or None, clip_seconds=args.clip_seconds, dry_run=args.dry_run,
            captions=[] if args.no_captions else args.caption or None, picked=args.clip or None, name=args.name,
            claude=args.claude,
        )
    except (ValueError, RuntimeError) as e:
        if isinstance(e, ValueError) and not args.clip:
            raise
        print(e, file=sys.stderr)
        return 1
    finally:
        db.close()
    return 0


def facing_cmd(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from videobrowser.exports import recording_from_meta
    from videobrowser.pipeline import facing_for_recording
    from videobrowser.probe import ProbeError
    from videobrowser.profiles import PROFILES, UNKNOWN

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    overrides = []
    for item in args.set:
        camera, _, way = item.partition("=")
        if not camera or way not in ("front", "rear", "side"):
            print(f"--set wants CAMERA=front, CAMERA=rear or CAMERA=side, got {item!r}", file=sys.stderr)
            return 2
        overrides.append((camera, way))
    db = ScanDB.open(out / "scan.sqlite")
    try:
        if args.clear:
            db.clear_facing_overrides()
        for camera, way in overrides:
            db.set_facing_override(camera, way)
        metas = [m for m in db.recording_metas() if not args.date or m["date_label"] in args.date]
        for i, meta in enumerate(metas, 1):
            rid = meta["recording_id"]
            at = f"[file {i} of {len(metas)}]"
            fixed = db.facing_override(rid)
            if fixed:
                print(f"{at} {rid}: {fixed} (set by hand)")
                db.set_facing(rid, fixed)
                continue
            try:
                recording = recording_from_meta(meta)
            except (ProbeError, OSError) as exc:
                print(f"{at} {rid}: source unavailable ({exc}); skipped")
                continue
            print(f"{at} {rid}")
            profile = replace(PROFILES.get(meta["profile"], UNKNOWN), rotation=int(meta["rotation"]))
            db.set_facing(rid, facing_for_recording(recording, args.size, profile))
    finally:
        db.close()
    print("next: videobrowser verticals --force / shorts -o " + str(out))
    return 0


def search_cmd(args: argparse.Namespace) -> int:
    from videobrowser.pictures import DEFAULT_MODEL, load_model, model_in_use
    from videobrowser.ratings import RatingsDB
    from videobrowser.search import search

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    db = ScanDB.open(out / "scan.sqlite")
    ratings = RatingsDB.open()
    try:
        spec = model_in_use(db.picture_models())
        if spec is None:
            print("no pictures yet: run videobrowser pictures -o " + str(out), file=sys.stderr)
            return 1
        model = load_model(spec or DEFAULT_MODEL, pick_device(args.device))
        if model is None:
            return 1
        text = model.encode_text([args.text])[0]
        hits = search(db, ratings, text, spec, top=args.top, dates=args.date or None)
    finally:
        db.close()
        ratings.close()
    print(f'search: "{args.text}", {len(hits)} hit(s), best first')
    for i, h in enumerate(hits, 1):
        m = h.moment
        where = ""
        if m:
            vote = {1: ", voted up", -1: ", voted down"}.get(m["vote"], "")
            where = f"  [{m['theme']} moment {m['t_start']:.0f}-{m['t_end']:.0f} s{vote}]"
        print(f"{i:3d}. {h.score:.3f}  {h.date_label}  {h.recording_id} @ {h.t:.0f} s{where}")
    return 0


def profiles_cmd(args: argparse.Namespace) -> int:
    from videobrowser.profile_check import COCKPIT_FROM, camera_map, check

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    db = ScanDB.open(out / "scan.sqlite")
    try:
        mismatches, rows = check(db)
    finally:
        db.close()
    print(f"profiles: {len(rows)} recording(s) judged from their pictures, {len(mismatches)} clearly wrong")
    for m in mismatches:
        print(f"  {m.date_label}  {m.recording_id}: {m.why} -> {m.suggest}")
    near = [r for r in rows if r["profile"] != "cockpit" and 0.3 <= r["cockpit"] < COCKPIT_FROM]
    if near:
        print(f"worth a look (dash in view {0.3:.0%}-{COCKPIT_FROM:.0%} on track, not called cockpit):")
        for r in sorted(near, key=lambda r: -r["cockpit"]):
            print(f"  {r['date_label']}  {r['recording_id']} ({r['profile']}, {r['cockpit']:.0%})")
    extra = {}
    for item in args.set:
        rid, sep, prof = item.partition("=")
        if not sep:
            print(f"--set wants RECORDING=PROFILE, got {item!r}", file=sys.stderr)
            return 1
        extra[rid] = prof
    from videobrowser.profile_check import SIDE_MIN_WRONG, side_cameras
    from videobrowser.ratings import RatingsDB

    ratings = RatingsDB.open()
    db = ScanDB.open(out / "scan.sqlite")
    try:
        sides = side_cameras(db, ratings)
        if sides:
            print(f"side cameras by your \"wrong camera\" tags (at least {SIDE_MIN_WRONG}, half the votes or more):")
            for r in sides:
                print(f"  {r['date_label']}  {r['recording_id']} ({r['profile']}): {r['facing']} -> side, "
                      f"wrong camera on {r['wrong']} of {r['voted']} voted moment(s)")
        else:
            print("side cameras by your \"wrong camera\" tags: none to change")
        if args.write_roles and sides:
            import shutil
            from datetime import datetime

            backup = out / "backups" / f"scan-before-roles-{datetime.now():%Y-%m-%d-%H%M%S}.sqlite"
            backup.parent.mkdir(parents=True, exist_ok=True)
            db.conn.commit()
            shutil.copy2(out / "scan.sqlite", backup)
            for r in sides:
                # By its whole id, so a rescan keeps it (``facing``'s hand-set roles).
                db.set_facing_override(r["recording_id"], "side")
                db.set_facing(r["recording_id"], "side")
            print(f"wrote {len(sides)} role(s); backup: {backup}; run shorts again to use them")
    finally:
        db.close()
        ratings.close()
    if args.write_map:
        data = camera_map(mismatches, extra)
        args.write_map.write_text(json.dumps(data, indent=2), encoding="utf-8")
        ids = sorted(data["recordings"])
        print(f"wrote {args.write_map} ({len(ids)} recording(s)); scan them again with:")
        print(f"  videobrowser scan INPUTS -o {out} --map {args.write_map} --force --only <file name> ...")
    return 0


def proxies_cmd(args: argparse.Namespace) -> int:
    import time
    from concurrent.futures import ThreadPoolExecutor

    from videobrowser import proxies
    from videobrowser.exports import recording_from_meta
    from videobrowser.probe import ProbeError

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    folder = out / proxies.FOLDER
    db = ScanDB.open(out / "scan.sqlite")
    try:
        copied = db.copies()
        metas = [
            m for m in db.recording_metas()
            if m["recording_id"] not in copied and (not args.date or m["date_label"] in args.date)
        ]
    finally:
        db.close()
    todo = []
    for meta in metas:
        try:
            recording = recording_from_meta(meta)
        except (ProbeError, OSError) as exc:
            print(f"proxies: {meta['recording_id']}: source unavailable ({exc}); skipped")
            continue
        for chapter in recording.chapters:
            if getattr(chapter.info, "has_alpha", False):
                continue  # an overlay, not footage
            todo.append((meta["recording_id"], chapter))
    have = sum(1 for _, ch in todo if (folder / proxies.name_for(ch.path)).is_file())
    minutes = sum(ch.duration for _, ch in todo) / 60
    print(f"proxies: {len(todo)} file(s), {minutes:.0f} min of footage, {have} already made, in {folder}")
    done = [have]
    start = time.time()

    def one(item):
        rid, chapter = item
        if (folder / proxies.name_for(chapter.path)).is_file():
            return
        made = proxies.make(chapter.path, chapter.info, folder)
        done[0] += 1
        size = made.stat().st_size / 1e6 if made else 0.0
        state = f"{size:.0f} MB" if made else "failed"
        print(f"[{done[0]} of {len(todo)}] {rid} {chapter.path.name}: {state} ({time.time() - start:.0f} s so far)", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(one, todo))
    total = sum(p.stat().st_size for p in folder.glob("*.mp4")) / 1e9 if folder.is_dir() else 0.0
    print(f"proxies: done, {total:.1f} GB in {folder}; scan and pictures read them from now on")
    return 0


def cleanup_cmd(args: argparse.Namespace) -> int:
    from videobrowser.cleanup import find_stale

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    db = ScanDB.open(out / "scan.sqlite")
    try:
        stale = find_stale(db)
    finally:
        db.close()
    for kind in ("overlay", "old unknown"):
        group = [s for s in stale if s.kind == kind]
        total: dict[str, int] = {}
        for s in group:
            for table, n in s.rows.items():
                total[table] = total.get(table, 0) + n
        print(f"{kind}: {len(group)} recording(s); rows " + ", ".join(f"{t} {n}" for t, n in sorted(total.items())))
        for s in group:
            print(f"  {s.date_label}  {s.recording_id}: {s.why}")
    print("nothing deleted" + ("" if args.dry_run else " (deleting is not offered yet; --dry-run lists the same)"))
    return 0


def copies_cmd(args: argparse.Namespace) -> int:
    from videobrowser.copies import copy_folders, find_copies
    from videobrowser.ratings import RatingsDB

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    db = ScanDB.open(out / "scan.sqlite")
    try:
        found = find_copies(db)
        metas = {m["recording_id"]: m for m in db.recording_metas()}
        minutes = sum(float(metas[c.recording]["duration"]) for c in found) / 60
        print(f"copies: {len(found)} recording(s), {minutes:.0f} min, hold another recording's footage")
        for c in sorted(found, key=lambda c: (metas[c.recording]["date_label"], c.recording)):
            print(
                f"  {metas[c.recording]['date_label']}  {c.recording}  =  {c.canonical}"
                f"  ({c.offset:+.1f} s, {c.share:.0%} of samples)"
            )
        folders = copy_folders(db, found)
        if folders:
            print("folders with copies (copies / recordings; nothing is deleted):")
            for folder, n, k in folders:
                print(f"  {k}/{n}  {folder}" + ("  <- nothing but copies" if k == n else ""))
        if args.dry_run:
            print("dry run: nothing stored")
            return 0
        db.save_copies(found)
    finally:
        db.close()
    copied = {c.recording: (c.canonical, c.offset) for c in found}
    ratings = RatingsDB.open()
    try:
        ratings.set_copies(copied)
        n = ratings.pass_votes_to_originals(copied)
    finally:
        ratings.close()
    print(f"stored: scan and shorts now leave the copies out; {n} vote(s) passed on to the originals")
    return 0


def laps_cmd(args: argparse.Namespace) -> int:
    from videobrowser import laps

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    db = ScanDB.open(out / "scan.sqlite")
    try:
        tracks, results = laps.analyse(db, (args.sessions_dir or (out / "sessions")).expanduser(), gps=not args.no_gps)
        if args.date:
            results = [r for r in results if r.day in args.date]
        report = laps.report(tracks, results)
        (out / "laps.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        for day in report["days"]:
            best = day.get("best_lap")
            counted = sum(lap["counted"] for r in day["recordings"] for lap in r["laps"])
            text = f"{day['day']} {day['track']}: {counted} lap(s) counted"
            if best:
                text += f", best {laps.lap_time_text(best['time'])} ({len(best['cameras'])} camera(s))"
            print(text)
        print(f"laps: {out / 'laps.json'}")
        if args.cut:
            laps.cut_best_laps(db, results, out / "best_laps")
    finally:
        db.close()
    return 0


def pictures_cmd(args: argparse.Namespace) -> int:
    from videobrowser.exports import recording_from_meta
    from videobrowser.pictures import DEFAULT_MODEL, embed_recording, load_model
    from videobrowser.pipeline import pick_device
    from videobrowser.probe import ProbeError

    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    spec = args.picture_model or DEFAULT_MODEL
    device = pick_device(args.device)
    from videobrowser import proxies

    proxies.use(out / proxies.FOLDER)
    db = ScanDB.open(out / "scan.sqlite")
    try:
        metas = [m for m in db.recording_metas() if not args.date or m["date_label"] in args.date]
        todo = [m for m in metas if args.force or not db.pictures_done(m["recording_id"], spec)]
        print(f"pictures: {len(todo)} of {len(metas)} recording(s) to embed with {spec} on {device}")
        model = load_model(spec, device) if todo else None
        if todo and model is None:
            return 1
        for i, meta in enumerate(todo, 1):
            rid = meta["recording_id"]
            at = f"[file {i} of {len(todo)}]"
            try:
                recording = recording_from_meta(meta)
            except (ProbeError, OSError) as exc:
                print(f"{at} {rid}: source unavailable ({exc}); skipped")
                continue
            rows = embed_recording(recording, int(meta["rotation"]), model)
            db.save_pictures(rid, spec, rows)
            print(f"{at} {rid}: {len(rows)} frame(s)")
        if not args.no_ratings:
            from videobrowser.pictures import fill_ratings
            from videobrowser.ratings import RatingsDB

            ratings = RatingsDB.open()
            try:
                n = fill_ratings(db, ratings)
            finally:
                ratings.close()
            if n:
                print(f"ratings: {n} moment(s) without a picture got theirs")
    finally:
        db.close()
    print("next: videobrowser shorts -o " + str(out) + " (fills the moments' picture features), then train")
    return 0


def exports_cmd(args: argparse.Namespace) -> int:
    from videobrowser import racebox_stage
    from videobrowser.exports import default_jobs, export_horizontals, export_verticals

    racebox_stage.OVERLAY_SHIFT_S = args.overlay_shift
    out = args.out.expanduser().resolve()
    if not (out / "scan.sqlite").exists():
        print(f"no scan.sqlite in {out}", file=sys.stderr)
        return 1
    common = dict(
        dates=args.date or None,
        overlay=not args.no_overlay,
        sessions_dir=(args.sessions_dir or (out / "sessions")).expanduser(),
        font_path=args.font,
        force=args.force,
        jobs=max(1, args.jobs) if args.jobs else default_jobs(),
        min_speed=args.min_speed,
        max_vehicle_share=args.max_vehicle_share,
        ratings=not args.no_ratings,
        min_score=args.min_score,
        top=args.top,
        explore=args.explore,
    )
    if args.cmd == "horizontals":
        export_horizontals(out, stats_path=args.stats, **common)
    else:
        export_verticals(out, corners=not args.no_corners, **common)
    return 0


def scan_cmd(args: argparse.Namespace) -> int:
    inputs = [p.expanduser() for p in args.inputs]
    out = args.out.expanduser().resolve()
    paths = iter_video_paths(
        inputs,
        exclude_roots=[out],
        exclude_substrings=args.exclude,
        follow_links=args.follow_links,
    )
    if args.exclude:
        print("exclude: " + ", ".join(args.exclude))
    if args.only:
        needles = [t.lower() for t in args.only]
        chosen = [p for p in paths if any(t in str(p).lower() for t in needles)]
        # A recording's other chapters come along: a scan replaces all of
        # its rows, so one chapter alone would lose the rest.
        paths = whole_recordings(chosen, paths)
        print("only: " + ", ".join(args.only))
    if not paths:
        print("no video files found", file=sys.stderr)
        return 1
    recordings = drop_duplicates(sort_by_start(group_recordings(paths, input_roots=inputs)))
    if args.date:
        recordings = [r for r in recordings if recording_day(r) in args.date]
        print("date: " + ", ".join(args.date))
        if not recordings:
            print("no recordings on " + ", ".join(args.date), file=sys.stderr)
            return 1
    camera_map = CameraMap.load(args.map) if args.map else CameraMap({}, {})
    if args.map:
        print(f"camera map override: {args.map}")

    days = {recording_day(r) for r in recordings}
    print(
        f"found {len(paths)} video(s) in {len(recordings)} recording(s) "
        f"over {len(days)} day(s), oldest first"
    )
    out.mkdir(parents=True, exist_ok=True)
    from videobrowser import proxies

    proxies.use(out / proxies.FOLDER)
    db = ScanDB.open(out / "scan.sqlite")
    device = pick_device(args.device)
    tracker = RiderTracker(
        model_path=args.model, device=device, conf=args.conf, imgsz=args.size, tensorrt=args.tensorrt
    )
    if args.tensorrt and device == "cuda":
        tracker.load()
    print(f"detector: {args.model} on {device}{' (TensorRT)' if getattr(tracker, 'engine', False) else ''}")

    pictures = None
    if not args.no_pictures:
        from videobrowser.pictures import DEFAULT_MODEL, load_model

        pictures = load_model(args.picture_model or DEFAULT_MODEL, device)
        if pictures is not None:
            print(f"pictures: {pictures.spec} on {device}")

    config = ScanConfig(
        out_dir=out,
        fps=args.fps,
        max_side=args.size,
        pad=args.pad,
        profile=args.profile,
        camera_map=camera_map,
        model=args.model,
        device=device,
        conf=args.conf,
        force=args.force,
        preview_limit=args.previews,
        lean_gate=args.lean_gate,
        max_seconds=args.max_seconds,
        min_motion=args.min_motion,
        min_speed=args.min_speed,
        max_vehicle_share=args.max_vehicle_share,
        max_clip_seconds=args.max_clip_seconds,
        max_clips=args.max_clips,
    )
    if any(v for k, v in vars(args).items() if k.startswith("old_")):
        print("note: scan no longer cuts clips; use horizontals, verticals and shorts")

    # RaceBox speed and turns stand in for footage without GoPro GPS.
    sessions_dir = (args.sessions_dir or (out / "sessions")).expanduser()
    if not args.no_fetch:
        try:
            from videobrowser.racebox_stage import fetch_sessions

            fetch_sessions(sessions_dir)
        except Exception as exc:
            print(f"racebox: fetch failed ({exc})")
    from videobrowser.racebox_align import load_track

    config.racebox_track = load_track(sessions_dir)

    copied = db.copies()
    if copied:
        kept = [r for r in recordings if r.recording_id not in copied]
        for r in recordings:
            if r.recording_id in copied:
                print(f"skip {r.recording_id}: a copy of {copied[r.recording_id][0]} (videobrowser copies)")
        recordings = kept
    all_events = []
    try:
        for i, recording in enumerate(recordings, 1):
            position = f"[file {i} of {len(recordings)}] "
            all_events.extend(scan_recording(recording, config, db, tracker, position, pictures))
        # From the database: a scan of some recordings (--date, --only) must
        # not leave events.json with only theirs.
        total = write_events_json(db, out / "events.json")
    finally:
        db.close()

    print(f"wrote {out / 'events.json'}  ({total} events, {len(all_events)} from this run)")
    print("next: videobrowser horizontals / verticals / shorts -o " + str(out))
    return 0


def racebox_login_cmd(args: argparse.Namespace) -> int:
    from videobrowser.racebox import fetch

    fetch.interactive_login()
    return 0


def racebox_fetch_cmd(args: argparse.Namespace) -> int:
    from videobrowser.racebox_stage import fetch_sessions

    fetch_sessions(args.sessions_dir.expanduser().resolve(), headful=args.headful)
    return 0


def finish_line_cmd(args: argparse.Namespace) -> int:
    import time

    import cv2
    import numpy as np

    from videobrowser.bridge import BridgeFinder, find_edges
    from videobrowser.decode import decode_one_frame
    from videobrowser.finish_line import PassFinder, find_lines
    from videobrowser.gopro import chapter_at, group_recordings
    from videobrowser.racebox_align import bridge_place, bridge_place_anywhere, line_place, load_track
    from videobrowser.telemetry import creation_utc_prefer_gps

    recordings = group_recordings([v.expanduser() for v in args.video])
    if not recordings:
        print("cannot read " + ", ".join(map(str, args.video)), file=sys.stderr)
        return 1
    recording = recordings[0]
    info = recording.chapters[0].info
    rotation = info.rotation or 0
    track = load_track((args.sessions_dir or Path("output/sessions")).expanduser())
    if track is None or not len(track.crossings):
        print("no RaceBox finish-line crossings in the sessions", file=sys.stderr)
        return 1
    near = args.near if args.near is not None else creation_utc_prefer_gps(info)
    if near is None:
        print("no start to search around: pass --near", file=sys.stderr)
        return 1
    finder = PassFinder(recording, 640, rotation)
    bridges = BridgeFinder(recording, 640, rotation, side=args.side)

    def logged(t0: float, t1: float):
        passes = finder(t0, t1)
        print(f"  line   {t0:8.2f}-{t1:8.2f} s: " + (", ".join(f"{p.t:.2f}" for p in passes) or "none"))
        return passes

    def logged_bridges(t0: float, t1: float):
        passes = bridges(t0, t1)
        print(f"  bridge {t0:8.2f}-{t1:8.2f} s: " + (", ".join(f"{t:.2f}" for t in passes) or "none"))
        return passes

    began = time.perf_counter()
    match, by_bridge = None, False
    if len(track.landmarks) and not args.no_bridge:
        match = bridge_place(near, recording.duration, track, logged_bridges, logged)
        print(f"RaceBox by the bridge: {match.reason}")
        if match.start_utc is None:
            clock = creation_utc_prefer_gps(info) or near
            match = bridge_place_anywhere(clock, recording.duration, track, logged_bridges, logged)
            print(f"RaceBox by the bridge, whole recording: {match.reason}")
        by_bridge = match.start_utc is not None
    if match is None or match.start_utc is None:
        match = line_place(near, recording.duration, track, logged)
        print(f"RaceBox by the finish line: {match.reason}")
    decoded = finder.decoded_s + bridges.decoded_s
    print(f"decoded {decoded:.0f} s of video in {time.perf_counter() - began:.0f} s")
    for t, utc in match.passes:
        print(f"  {'bridge' if by_bridge else 'line'} {t:9.3f} s  RaceBox {utc:.3f}")
        if args.frames:
            args.frames.mkdir(parents=True, exist_ok=True)
            chapter = chapter_at(recording, t)
            fps = chapter.info.fps or 25.0
            tiles = []
            for k in (3, 2, 1):
                image = decode_one_frame(
                    chapter.path, t - k / fps - chapter.offset, 640, chapter.info.width, chapter.info.height, rotation
                )
                if image is None:
                    continue
                h, w = image.shape[:2]
                for hit in (find_edges if by_bridge else find_lines)(image):
                    y = hit.row * h
                    dy = np.tan(np.radians(hit.angle)) * w / 2
                    cv2.line(image, (0, int(y - dy)), (w, int(y + dy)), (0, 0, 255), 1)
                tiles.append(image)
            if tiles:
                cv2.imwrite(str(args.frames / f"pass_{t:09.3f}.jpg"), np.hstack(tiles))
    if match.start_utc is None:
        return 1
    print(f"start {match.start_utc:.3f} (UTC epoch s), {match.start_utc - near:+.2f} s from --near")
    return 0


def rate_cmd(args: argparse.Namespace) -> int:
    from videobrowser.rate import serve

    under = args.out.expanduser().resolve() if args.out else None
    serve(args.host, args.port, tags=args.tag, under=under, open_browser=not args.no_browser)
    return 0


def vote_cmd(args: argparse.Namespace) -> int:
    from videobrowser.ratings import RatingsDB

    db = RatingsDB.open()
    try:
        path = args.path.expanduser()
        key = db.key_for_path(path.resolve()) or db.key_for_path(path.absolute())
        if key is None:
            print(f"{args.path}: not in the ratings database (cut it with shorts/verticals/horizontals first)",
                  file=sys.stderr)
            return 1
        value = {"up": 1, "down": -1, "clear": 0}[args.vote]
        keys = db.vote(key, value, args.tag)
        also = f" (and {len(keys) - 1} clip(s) of the same footage)" if len(keys) > 1 else ""
        print(f"{args.vote}: {args.path.name}{also}")
    finally:
        db.close()
    return 0


def train_cmd(args: argparse.Namespace) -> int:
    import json

    from videobrowser import learn
    from videobrowser.ratings import RatingsDB

    db = RatingsDB.open()
    try:
        if args.list:
            found = learn.current(db)
            for row in db.conn.execute("SELECT version, trained_at, metrics FROM models ORDER BY version"):
                m = json.loads(row["metrics"])
                mark = "*" if found and found[0] == row["version"] else " "
                print(f"{mark} v{row['version']}  {row['trained_at']}  {m.get('n')} votes  "
                      f"accuracy {m.get('cv_accuracy')}  AUC {m.get('cv_auc')} ({m.get('cv_by', 'random')})")
            return 0
        if args.use is not None:
            try:
                learn.use(db, args.use)
            except KeyError:
                print(f"no model v{args.use}", file=sys.stderr)
                return 1
            print(f"using model v{args.use}")
        else:
            from videobrowser.rate import reweigh
            from videobrowser.sync_ratings import sync_if_configured

            db.close()
            sync_if_configured()  # learn from the other machine's votes too
            db = RatingsDB.open()
            print(reweigh(db))
        found = learn.current(db)
        if args.explain and found is not None:
            print("What the votes say (per standard deviation; + pulls a moment up):")
            for line in learn.explain(found[1]):
                print("  " + line)
            report = found[2].get("tags")
            if report:
                from videobrowser.tags import MIN_AUC

                print(f"Quick tags from the picture (AUC on unseen days; used from {MIN_AUC}):")
                for tag, r in report.items():
                    auc = "too few to tell" if r.get("auc") is None else f"AUC {r['auc']:.2f}"
                    used = " - used" if r.get("auc") is not None and r["auc"] >= MIN_AUC else ""
                    print(f"  {tag}: {r['positives']} tagged vs {r['negatives']} untagged, {auc}{used}")
    finally:
        db.close()
    return 0


def judge_cmd(args: argparse.Namespace) -> int:
    from videobrowser import judge
    from videobrowser.ratings import RatingsDB

    model = args.model or judge.DEFAULT_MODEL
    db = RatingsDB.open()
    try:
        if args.evaluate:
            for line in judge.evaluate(db, args.model):
                print(line)
            return 0
        items, missing = judge.todo(db, model, voted_only=args.voted, days=args.date or None, force=args.force)
        if args.limit > 0:
            items = items[: args.limit]
        est = judge.estimate(items, model)
        voted = sum(1 for i in items if i.voted)
        print(
            f"judge: {len(items)} moment(s) to judge with {model} ({voted} voted), "
            f"{missing} without a file on this machine skipped"
        )
        print(
            f"judge: about {est['input_tokens_each']} input + {est['output_tokens_each']} output tokens each, "
            f"about ${est['usd']:.2f} in all"
        )
        if args.dry_run or not items:
            return 0
        try:
            client = judge.make_client()
        except RuntimeError as exc:
            print(f"judge: {exc}", file=sys.stderr)
            return 1
        result = judge.run(db, client, model, items, workers=args.workers, budget_usd=args.budget)
        print(
            f"judge: {result['judged']} judged, {result['failed']} failed, "
            f"{result['input_tokens']} + {result['output_tokens']} tokens, ${result['usd']:.3f}"
        )
    finally:
        db.close()
    return 0


def ratings_cmd(args: argparse.Namespace) -> int:
    from videobrowser.ratings import RatingsDB

    if args.action == "sync":
        from videobrowser.sync_ratings import configured_dir, sync

        folder = args.dir.expanduser() if args.dir else configured_dir()
        if folder is None:
            print("ratings sync: give a folder, or set sync_dir in ~/.videobrowser/config.toml", file=sys.stderr)
            return 1
        print(f"ratings sync {folder}: {sync(folder)}")
        return 0
    db = RatingsDB.open()
    try:
        s = db.stats()
        print(f"{db.path}: {s['moments']} moments, {s['up']} up, {s['down']} down")
        from videobrowser.ratings import PADDOCK, WRONG_THEME

        from videobrowser.ratings import CRASH_SEEN

        missed = {t: c for t, c in db.tag_by_theme(CRASH_SEEN).items() if c[0]}
        if missed:
            print(f'tagged "{CRASH_SEEN}" (a crash the scan did not call one), by the theme it got:')
            for theme, (hit, rated) in sorted(missed.items(), key=lambda kv: -kv[1][0]):
                print(f"  {theme}: {hit} of {rated}")
        wrong = {t: c for t, c in db.tag_by_theme(WRONG_THEME, without=PADDOCK).items() if c[0]}
        if wrong:
            print(f'tagged "{WRONG_THEME}" (not also "{PADDOCK}"), by the theme the detector gave (of the rated moments):')
            for theme, (hit, rated) in sorted(wrong.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
                print(f"  {theme}: {hit} of {rated} ({hit / rated:.0%})")
    finally:
        db.close()
    return 0


def sync_nudge_cmd(args: argparse.Namespace) -> int:
    from videobrowser.sync_nudge import clear, nudge

    if args.clear:
        found = clear(args.out, args.day, args.recording)
        print(f"sync-nudge: {args.recording} on {args.day} " + ("back to the automatic sync" if found else "was not set by hand"))
        return 0
    try:
        done = nudge(args.out, args.day, args.recording, args.seconds, relative_to=args.to)
    except KeyError as exc:
        print(f"sync-nudge: {exc.args[0]}")
        return 1
    rel = f", {done['relative_s']:+.3f} s from {done['relative_to']}" if done["relative_to"] else ""
    print(
        f"sync-nudge: {args.recording} on {args.day} starts {done['after'] - done['before']:+.3f} s "
        f"from before (UTC {done['after']:.3f}{rel}); run shorts again to cut with it"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "scan":
        return scan_cmd(args)
    if args.cmd == "shorts":
        return shorts_cmd(args)
    if args.cmd == "reels":
        return reels_cmd(args)
    if args.cmd == "facing":
        return facing_cmd(args)
    if args.cmd == "search":
        return search_cmd(args)
    if args.cmd == "profiles":
        return profiles_cmd(args)
    if args.cmd == "proxies":
        return proxies_cmd(args)
    if args.cmd == "cleanup":
        return cleanup_cmd(args)
    if args.cmd == "copies":
        return copies_cmd(args)
    if args.cmd == "pictures":
        return pictures_cmd(args)
    if args.cmd == "laps":
        return laps_cmd(args)
    if args.cmd in ("horizontals", "verticals"):
        return exports_cmd(args)
    if args.cmd == "racebox-login":
        return racebox_login_cmd(args)
    if args.cmd == "racebox-fetch":
        return racebox_fetch_cmd(args)
    if args.cmd == "finish-line":
        return finish_line_cmd(args)
    if args.cmd == "rate":
        return rate_cmd(args)
    if args.cmd == "vote":
        return vote_cmd(args)
    if args.cmd == "sync-nudge":
        return sync_nudge_cmd(args)
    if args.cmd == "ratings":
        return ratings_cmd(args)
    if args.cmd == "train":
        return train_cmd(args)
    if args.cmd == "judge":
        return judge_cmd(args)
    parser.error(f"unknown command {args.cmd}")
    return 2
