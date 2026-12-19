"""Trusted fixed entry point for an independent, isolated CPU engineering job."""
import argparse
from pathlib import Path
from workbench.mcp import isolated_tests as runner


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--request-id",required=True)
    request=parser.parse_args().request_id
    root=Path(__file__).resolve().parents[2]
    row=runner.read_receipt(root,request)
    if not row or row.get("status")!="scheduled" or not row.get("plan",{}).get("background"):
        return 2
    try:
        if row["worker_digest"] != runner.worker_digest():
            raise ValueError("trusted worker changed since submission")
        p=row["plan"]
        script=p["test_files"][0] if p.get("mode")=="script" else None
        result=runner.execute(root,request,p["branch"],p["expected_commit"],
            None if script else p["test_files"],row["preview_sha256"],p["runtime_profile"],
            script,p.get("args"),p.get("artifacts"),p["timeout_seconds"],True,
            p.get("data_input",{}).get("data_id"),p.get("data_input",{}).get("split"),p.get("gpu_input",{}).get("index"))
        if result["status"]=="busy":
            runner.write_receipt(root,dict(row,ok=False,status="busy",phase="finished",error="isolated runner busy at worker start"))
        return 0 if result["ok"] else 1
    except Exception as exc:
        latest=runner.read_receipt(root,request)
        if latest and latest["status"] in ("scheduled","running"):
            fixed=row.get("plan",{}).get("data_input",{}).get("data_id")=="task40_paired_door_archive"
            runner.write_receipt(root,dict(latest,ok=False,status="execution_error",phase="finished",
                error="fixed_archive_rejected" if fixed else str(exc)[:1000]))
        return 1


if __name__=="__main__":
    raise SystemExit(main())
