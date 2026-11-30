"""Decode selected annotation boundaries at exact episode-local frame indices.

Creates CPU contact sheets for manual inspection, not physical-state proof.
Output directory must already be allocated by Workbench; never mutates videos.
"""
import argparse
import json
from pathlib import Path

from benchmarks.b1k2026.data.manifest import digest


def decode(path, frame_indices, fps=30):
    import av

    result = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for index in sorted(set(frame_indices)):
            target = index / fps
            container.seek(int(target / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError("video frame lacks PTS")
                actual = float(frame.pts * stream.time_base)
                if actual + 1e-6 < target:
                    continue
                if abs(actual-target) > 1e-5:
                    raise ValueError(f"inexact video seek: {path}/{index}/{actual}")
                result[index] = frame.to_image()
                break
            if index not in result:
                raise ValueError(f"video frame absent: {path}/{index}")
    return result


def main():
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", type=int, action="append", required=True)
    args = parser.parse_args()
    if not args.output.is_dir():
        parser.error("output directory must already exist")
    payload = json.loads(args.registry.read_text())
    source = Path(payload["provenance"]["source"])
    evidence = []
    for eid in args.episode:
        ep, = [e for e in payload["episodes"] if e["source_episode_id"] == eid]
        skills = ep["raw_annotation"]["skill_annotation"]
        frames = sorted({f for s in skills for f in
                         (max(0, s["frame_duration"][0]-1), s["frame_duration"][0],
                          s["frame_duration"][1]-1, min(ep["length"]-1, s["frame_duration"][1]))})
        cameras = {}
        for camera, span in ep["video_spans"].items():
            offset = span["source_frame_to_video_frame_offset"]
            images = decode(source/span["path"], [f+offset for f in frames])
            cameras[camera] = {f: images[f+offset] for f in frames}
        sheet = Image.new("RGB", (1280, len(skills)*200), "white")
        draw = ImageDraw.Draw(sheet)
        for row, skill in enumerate(skills):
            lo, hi = skill["frame_duration"]
            # One row per skill, two endpoints, all three cameras.
            for i, local in enumerate((lo, hi-1)):
                for col, (camera, images) in enumerate(cameras.items()):
                    image = images[local].copy()
                    image.thumbnail((200, 165))
                    x = (i*3+col)*210
                    sheet.paste(image, (x, row*200+28))
                    draw.text((x, row*200+14), f"frame {local} {camera.split('.')[2]}", fill="black")
            draw.text((0, row*200), f"ep{eid} skill{skill['skill_idx']} {skill['skill_description']} [{lo},{hi})", fill="black")
        target = args.output/f"episode_{eid}_boundaries.jpg"
        if target.exists():
            raise ValueError("refusing to overwrite contact sheet")
        sheet.save(target, quality=88)
        evidence.append(dict(source_episode_id=eid, raw_episode_id=ep["raw_episode_id"],
                             decoded_local_frames=frames, cameras=list(cameras),
                             exact_pts_verified=True, image=str(target), sha256=digest(target)))
    target = args.output/"boundary_checks.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
