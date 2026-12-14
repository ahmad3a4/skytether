"""Command line entry point: `skytether <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import capture, evaluation
from .config import Config
from .models import DEFAULT_DIR, ensure_models
from .overlay import FpsMeter, Overlay
from .pipeline import TetherPipeline
from .recognition import FaceEngine
from .sources import SourceError, find_cameras, open_source
from .tracking import TRACKERS

REFERENCES = Path("data/references")


def build_parser() -> argparse.ArgumentParser:
    defaults = Config()
    parser = argparse.ArgumentParser(
        prog="skytether",
        description="Recognise one enrolled person on a drone camera and stay locked on them.")
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models-dir", type=Path, default=DEFAULT_DIR, metavar="DIR")
    common.add_argument("--references", type=Path, default=REFERENCES, metavar="DIR",
                        help="folder of enrolled photos (default: %(default)s)")
    camera = argparse.ArgumentParser(add_help=False)
    camera.add_argument("--camera", type=int, metavar="N", help="camera number (default: auto)")
    threshold = argparse.ArgumentParser(add_help=False)
    threshold.add_argument("--threshold", type=float, default=defaults.match_threshold,
                           help="match threshold, higher is stricter (default: %(default)s)")

    run = commands.add_parser("run", parents=[common, threshold], help="track the enrolled person")
    run.add_argument("--source", default="auto",
                     help='"auto", a camera number, a video file or "airsim" (default: auto)')
    run.add_argument("--tracker", choices=TRACKERS, default=defaults.tracker)
    run.add_argument("--save", type=Path, metavar="FILE", help="write the annotated video (.mp4)")
    run.add_argument("--no-display", action="store_true", help="run without a window")
    run.add_argument("--no-mirror", action="store_true", help="do not mirror the webcam image")
    run.set_defaults(handler=cmd_run)

    enroll = commands.add_parser("enroll", parents=[common, camera],
                                 help="photograph the person to follow")
    enroll.set_defaults(handler=cmd_enroll)

    cameras = commands.add_parser("cameras", help="list available cameras")
    cameras.set_defaults(handler=cmd_cameras)

    record = commands.add_parser("record", parents=[camera], help="record a test clip")
    record.add_argument("--output", type=Path, default=Path("data/videos/clip.mp4"))
    record.add_argument("--seconds", type=float, default=30)
    record.set_defaults(handler=cmd_record)

    video = commands.add_parser("test-video", parents=[common, threshold],
                                help="detection rate, match rate and speed on a video")
    video.add_argument("video", type=Path)
    video.add_argument("--max-frames", type=int)
    video.add_argument("--step", type=int, default=1, help="use every Nth frame")
    video.add_argument("--json", type=Path, metavar="FILE", help="also save the results")
    video.set_defaults(handler=cmd_test_video)

    live = commands.add_parser("test-live", parents=[common, camera, threshold],
                               help="measure accuracy with people in front of the camera")
    live.set_defaults(handler=cmd_test_live)

    bench = commands.add_parser("benchmark", parents=[common],
                                help="compare thresholds against photos of strangers")
    bench.add_argument("--genuine", type=Path, required=True,
                       help="video or photo folder of the enrolled person")
    bench.add_argument("--impostors", type=Path, required=True, help="photo folder of other people")
    bench.set_defaults(handler=cmd_benchmark)

    models = commands.add_parser("download-models", help="fetch the model weights")
    models.add_argument("--models-dir", type=Path, default=DEFAULT_DIR, metavar="DIR")
    models.set_defaults(handler=cmd_download)
    return parser


def load_engine(args) -> FaceEngine:
    engine = FaceEngine(args.models_dir)
    count = engine.enroll_folder(args.references)
    if not count:
        raise SourceError(f"Nobody is enrolled: no usable photo in {args.references}. "
                          "Run: skytether enroll")
    print(f"Loaded {count} reference photo(s)")
    return engine


def cmd_run(args) -> int:
    config = Config(match_threshold=args.threshold, tracker=args.tracker)
    pipeline = TetherPipeline(load_engine(args), config)
    overlay = Overlay(config)
    meter = FpsMeter()
    writer = None
    try:
        with open_source(args.source, mirror=not args.no_mirror) as source:
            for frame, now in source:
                result = pipeline.process(frame, now)
                if result.event:
                    print(f"[{now:8.2f}s] {result.event}")
                overlay.draw(frame, result, meter.tick())
                if args.save:
                    if writer is None:
                        args.save.parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(
                            str(args.save), cv2.VideoWriter_fourcc(*"mp4v"),
                            getattr(source, "fps", 25.0), (frame.shape[1], frame.shape[0]))
                    writer.write(frame)
                if not args.no_display:
                    cv2.imshow("SkyTether", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("r"):
                        pipeline.release()
                        print("Lock released by hand")
    finally:
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    return 0


def cmd_enroll(args) -> int:
    saved = capture.enroll(FaceEngine(args.models_dir), args.references, args.camera)
    print(f"{saved} photo(s) saved to {args.references}. Next: skytether run")
    return 0 if saved else 1


def cmd_cameras(_args) -> int:
    cameras = find_cameras()
    for index, width, height in cameras:
        print(f"Camera {index}: {width}x{height}")
    if not cameras:
        print("No camera found.")
    return 0 if cameras else 1


def cmd_record(args) -> int:
    frames = capture.record(args.output, args.seconds, args.camera)
    if not frames:
        print("Nothing was saved: record for at least a second.")
        return 1
    print(f"{frames} frames saved to {args.output}")
    return 0


def cmd_test_video(args) -> int:
    results = evaluation.evaluate_video(load_engine(args), args.video, args.threshold,
                                        args.max_frames, args.step)
    print(f"Frames with a face: {results['frames_with_faces']} of {results['frames']}")
    print(f"Faces matched:      {results['matched']} of {results['faces']} "
          f"({100 * results['match_rate']:.1f}%)")
    print(f"Mean score:         {results['score']['mean']:.3f}")
    print(f"Time per frame:     {results['ms_per_frame']:.1f} ms")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def cmd_test_live(args) -> int:
    data = evaluation.live_test(load_engine(args), args.threshold, args.camera)
    print(evaluation.format_table(data, sorted({*evaluation.THRESHOLDS, args.threshold})))
    return 0


def cmd_benchmark(args) -> int:
    print(evaluation.format_table(
        evaluation.benchmark(load_engine(args), args.genuine, args.impostors)))
    return 0


def cmd_download(args) -> int:
    for path in ensure_models(args.models_dir):
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except SourceError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
