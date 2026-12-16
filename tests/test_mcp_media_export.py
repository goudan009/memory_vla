import base64
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from workbench.mcp.media_export import export_media, _registered


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
class MediaExportTest(unittest.TestCase):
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
