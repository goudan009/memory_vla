"""Generic output transport smoke; no model, task or dataset dependencies."""
import os
from pathlib import Path
import struct
import zlib

def chunk(kind,body):
    return struct.pack(">I",len(body))+kind+body+struct.pack(">I",zlib.crc32(kind+body)&0xffffffff)

def main():
    out=Path(os.environ["MEMORY_VLA_RESULT_DIR"])
    (out/"transport.txt").write_text("通用 MCP result page\n"*6000,encoding="utf-8")
    w=h=256
    # Uncompressed valid PNG intentionally exceeds old inline limit.
    pixels=b"".join(b"\x00"+bytes((i+j)%256 for j in range(w*3)) for i in range(h))
    image=b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(pixels,0))+chunk(b"IEND",b"")
    (out/"transport.png").write_bytes(image)
    print("generic output transport smoke complete")

if __name__=="__main__":
    main()
