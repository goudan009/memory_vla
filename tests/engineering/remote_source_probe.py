"""Generic multi-file source bundle verification."""
import json
import os
from pathlib import Path
from workbench.mcp import remote_source
value={"module_imported":remote_source.valid_source_name("src/package/module.py"),"module_in_source":remote_source.__file__.startswith("/source/"),"cuda_visible":os.environ.get("CUDA_VISIBLE_DEVICES")}
assert value["module_imported"] and value["module_in_source"]
(Path(os.environ["MEMORY_VLA_RESULT_DIR"])/"bundle.json").write_text(json.dumps(value))
print(json.dumps(value))
