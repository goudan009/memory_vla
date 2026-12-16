import base64
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from workbench.mcp.media_export import export_media, _registered, _selector


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
class MediaExportTest(unittest.TestCase):
    def test_plain_query_selector(self):
        meta = dict(duration_seconds=10, frame_count=100)
        self.assertEqual(_selector("mode=clip&start_seconds=1.5&end_seconds=3&width=320&fps=10", meta),
                         dict(mode="clip", start_seconds=1.5, end_seconds=3.0, width=320, fps=10))
        self.assertEqual(_selector("mode=frame&frame_index=3&format=png&width=320", meta),
                         dict(mode="frame", frame_index=3, format="png", width=320))
        self.assertEqual(_selector("mode=original", meta), dict(mode="original"))
        for value in ("mode=clip&start_seconds=0&end_seconds=1&width=320&width=640",
                      "mode=frame&at_seconds=nan", "mode=frame&frame_index=-1",
                      "mode=original&path=foo", "mode=clip&start_seconds=0&end_seconds=99"):
            with self.assertRaises(ValueError):
                _selector(value, meta)

    def test_full_task_registered_sibling_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            result = run / "env02/json/make_microwave_popcorn_302_2.json"
            video = run / "env02/videos/make_microwave_popcorn_302_2.mp4"
            result.parent.mkdir(parents=True)
            video.parent.mkdir(parents=True)
            result.write_text("{}")
            video.write_bytes(b"test")
            key = "native:env02/json/make_microwave_popcorn_302_2.json"
            row = dict(output=str(run), native_episode_keys=[key.removeprefix("native:")],
                       native_metrics=[dict(success=False)])
            self.assertEqual(_registered(root, row, key)[0], video)
            with self.assertRaises(ValueError):
                _registered(root, row, key.replace("_2", "_3"))
            result.unlink()
            with self.assertRaises(ValueError):
                _registered(root, row, key)
            result.write_text("{}")
            video.unlink()
            outside = root / "outside.mp4"
            outside.write_bytes(b"test")
            video.symlink_to(outside)
            with self.assertRaises(ValueError):
                _registered(root, row, key)

    def test_registered_video_clip_and_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root/"run"
            video = directory/"videos"/"unit.mp4"
            video.parent.mkdir(parents=True)
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=c=blue:s=320x240:r=10:d=2",
                            "-c:v","libx264","-threads","1","-pix_fmt","yuv420p",str(video)],check=True)
            row = dict(output=str(directory),stage_protocol="diagnostic-stage-v1",
                       stage_records=[dict(unit_id="unit",source_episode_id=1,video_ref="videos/unit.mp4")])
            meta = export_media(root,row,"native:unit")
            self.assertAlmostEqual(meta["metadata"]["duration_seconds"],2,places=1)
            for field,mime,magic in [
                ('{"mode":"frame","frame_index":3,"format":"png","width":320}',"image/png",b"\x89PNG"),
                ('{"mode":"frame","at_seconds":0.5,"format":"jpg","width":320}',"image/jpeg",b"\xff\xd8"),
                ('{"mode":"clip","start_seconds":0.2,"end_seconds":1.2,"width":320}',"video/mp4",None),
                ("mode=clip&start_seconds=0.2&end_seconds=1.2&width=320","video/mp4",None),
                ("mode=frame&at_seconds=0.5&width=320&format=jpg","image/jpeg",b"\xff\xd8"),
                ('{"mode":"original"}',"video/mp4",None)]:
                offset=0
                chunks=[]
                while offset is not None:
                    result=export_media(root,row,"native:unit",field,offset,1)
                    chunks.append(base64.b64decode(result["content_base64"]))
                    offset=result["next_offset"]
                data=b"".join(chunks)
                self.assertEqual(len(data),result["total_bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(),result["sha256"])
                self.assertEqual(result["mime_type"],mime)
                if magic:
                    self.assertTrue(data.startswith(magic))
                else:
                    self.assertEqual(data[4:8],b"ftyp")
            with self.assertRaises(ValueError):
                export_media(root,row,"native:wrong")
            with self.assertRaises(ValueError):
                export_media(root,row,"native:unit",'{"mode":"clip","start_seconds":0,"end_seconds":40}')
            row["stage_records"][0]["video_ref"]="../outside.mp4"
            with self.assertRaises(ValueError):
                _registered(root,row,"native:unit")
