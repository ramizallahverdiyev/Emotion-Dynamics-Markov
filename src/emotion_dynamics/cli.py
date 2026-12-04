"""Command-line interface: ``emotion-dynamics <command>`` or ``python -m emotion_dynamics``."""
from __future__ import annotations

import argparse
import sys

from emotion_dynamics.config import load_config


def _actors(cfg, args):
    return [a.zfill(2) for a in args.actors] if getattr(args, "actors", None) else cfg.actors


def cmd_download_models(cfg, args):
    from emotion_dynamics.download import download_models
    download_models(cfg.models_dir)


def cmd_download_data(cfg, args):
    from emotion_dynamics.download import download_ravdess
    download_ravdess(cfg.data_dir, _actors(cfg, args), keep_zip=not args.delete_zip)


def cmd_extract(cfg, args):
    from emotion_dynamics.features import extract_actor, make_recognizer
    rec = make_recognizer(cfg)
    for actor in _actors(cfg, args):
        clips, frames, missed = extract_actor(cfg, actor, rec)
        print(f"actor {actor}: {clips} clips, {frames} frames, face found in "
              f"{100 * (1 - missed / frames):.1f}%", flush=True)


def cmd_train(cfg, args):
    from emotion_dynamics.adapter import train_excluding
    for held_out in _actors(cfg, args) + [None]:
        train_excluding(cfg, held_out)
        print("saved", cfg.adapter_file(held_out))


def cmd_evaluate(cfg, args):
    import pandas as pd

    from emotion_dynamics import evaluate
    df = evaluate.run(cfg)
    pd.set_option("display.width", 200)
    print("\nMean over actors (leave-one-actor-out):")
    print(evaluate.summary(df).to_string())


def cmd_figures(cfg, args):
    from emotion_dynamics.figures import run
    run(cfg, args.actor.zfill(2) if args.actor else None)


def cmd_demo_video(cfg, args):
    from emotion_dynamics.demo_video import make_demo_video
    make_demo_video(cfg, (args.actor or str(cfg["demo"]["actor"])).zfill(2))


def cmd_web_export(cfg, args):
    from emotion_dynamics.web_export import export
    export(cfg, (args.actor or str(cfg["demo"]["actor"])).zfill(2))


def cmd_serve(cfg, args):
    from emotion_dynamics.serve import serve
    serve(cfg.web_dir, args.port, not args.no_browser)


def cmd_live(cfg, args):
    from emotion_dynamics import live
    if args.video:
        if not args.calib:
            sys.exit("--video needs --calib (a short clip of the same person with a neutral face)")
        live.run(cfg, args.video, args.calib, args.truth, None, args.lag, args.save)
    else:
        actor = (args.actor or str(cfg["demo"]["actor"])).zfill(2)
        video, calib, truth = live.default_inputs(cfg, actor)
        live.run(cfg, video, calib, truth, actor, args.lag, args.save)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="emotion-dynamics", description=__doc__)
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    add("download-models", cmd_download_models, "download YuNet and HSEmotion ONNX weights")
    p = add("download-data", cmd_download_data, "download RAVDESS clips from Zenodo")
    p.add_argument("--actors", nargs="+")
    p.add_argument("--delete-zip", action="store_true", help="remove each zip after extraction")
    p = add("extract", cmd_extract, "cache per-frame emotion logits of every clip")
    p.add_argument("--actors", nargs="+")
    p = add("train", cmd_train, "train the leave-one-actor-out adapters (+ one on all actors)")
    p.add_argument("--actors", nargs="+")
    add("evaluate", cmd_evaluate, "leave-one-actor-out evaluation on synthetic videos")
    p = add("figures", cmd_figures, "plot the results of one actor")
    p.add_argument("--actor")
    p = add("demo-video", cmd_demo_video, "render an actor's synthetic sequence as a video")
    p.add_argument("--actor")
    p = add("web-export", cmd_web_export, "precompute the web demo")
    p.add_argument("--actor")
    p = add("serve", cmd_serve, "serve the web demo on 127.0.0.1")
    p.add_argument("--port", type=int, default=8611)
    p.add_argument("--no-browser", action="store_true")
    p = add("live", cmd_live, "desktop live demo (OpenCV window)")
    p.add_argument("--actor", help="RAVDESS actor (default: demo actor)")
    p.add_argument("--video", help="any video of one person")
    p.add_argument("--calib", help="neutral-face clip of the same person")
    p.add_argument("--truth", help="optional per-frame ground-truth CSV (frame,emotion)")
    p.add_argument("--lag", type=float, help="decision lag in seconds")
    p.add_argument("--save", help="save the last dashboard frame to this PNG")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.fn(load_config(args.config), args)


if __name__ == "__main__":
    main()
