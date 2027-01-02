"""Small fixed-scope MCP operations, reusing the Workbench API.

No arbitrary shell/URL, filesystem deletion or GPU test.
Service restart is separately allowlisted and guarded in service_restart.py.
Optional A6000 telemetry never blocks 4090/A100 operations.
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import httpx

try:
    from .workbench_client import WorkbenchError
    from .episode_notes import read_notes, append_notes
    from .job_control import BENCHMARK, ROUTES, DEVICES, _evaluation_reference, _identity, _json
    from .git_reader import get_status
    from .git_sync import validate_commit, _receipt
except ImportError:
    from workbench_client import WorkbenchError
    from episode_notes import read_notes, append_notes
    from job_control import BENCHMARK, ROUTES, DEVICES, _evaluation_reference, _identity, _json
    from git_reader import get_status
    from git_sync import validate_commit, _receipt

ROOT = Path(__file__).resolve().parents[2]
HOSTS = ("4090", "A100", "A6000")
TESTS = {
    "git": ("test_workbench_git_sync.py",),
    "mcp": ("test_memory_vla_mcp.py", "test_mcp_job_control.py", "test_mcp_operations.py",
            "test_b1k2026_offline_diagnostic.py", "test_b1k2026_l2_evidence.py"),
    "archive": ("test_training_archive.py",),
}
UNITS = ("memory-vla-web-8765.service", "memory-vla-mcp.service",
         "memory-vla-workbench-ui-sync.service", "memory-vla-workbench-ui-sync.timer",
         "memory-vla-training-archive.timer")
DIAGNOSTIC_FIELDS = {"summary", "curves", "motion_variation", "recorded_spatial",
    "target_attention", "r1pro_control", "task_conditions", "condition_events",
    "held_events", "frames", "notes", "presentation", "identity",
    "native_capture", "native_capture_status", "l2_evidence", "failure_timeline", "flexoelectric", "flexitac"}
MAX_RESULT = 64000


def fail(message, code="invalid_operation"):
    raise WorkbenchError(code, message)


def digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def bounded(value, offset=0, limit=50, field=None):
    """Return real values, or a selectable catalog; never silently slice JSON."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        fail("offset >= 0 and limit 1..200 required")
    if field is not None:
        if not isinstance(value, dict) or field not in value:
            fail("field is not present; inspect the returned field catalog")
        value = value[field]
    if isinstance(value, list):
        rows = []
        used = 2
        for row in value[offset:offset+limit]:
            size = len(_json(row)) + 1
            if used + size > MAX_RESULT:
                if not rows:
                    return dict(total=len(value), offset=offset, oversized_item=True,
                                item_index=offset, item_fields=list(row) if isinstance(row, dict) else None)
                break
            rows.append(row)
            used += size
        end = offset + len(rows)
        return dict(items=rows, total=len(value), offset=offset,
                    next_offset=end if end < len(value) else None)
    if len(_json(value)) <= MAX_RESULT:
        return {"value": value}
    if isinstance(value, dict):
        return {"field_catalog": [{"field": k, "type": type(v).__name__,
                    "count": len(v) if isinstance(v, (dict, list, str)) else None}
                    for k, v in value.items()], "select_field": True}
    return {"oversized": True, "bytes": len(_json(value))}


def _git_head(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                   text=True, timeout=8).strip()


def _module_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root/"workbench/mcp").glob("*.py"))}


def _unit(name):
    try:
        result = subprocess.run(["systemctl", "--user", "show", name,
            "--property=LoadState,ActiveState,SubState,UnitFileState,MainPID,Result,Restart,RestartUSec,NRestarts,StartLimitBurst,StartLimitIntervalUSec"],
            capture_output=True, text=True, timeout=5)
        return {"unit": name, **dict(line.split("=",1) for line in result.stdout.splitlines()
                if "=" in line), "query_ok": result.returncode == 0}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"unit": name, "query_ok": False, "error": type(exc).__name__}


def _port(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def assess_service_health(units,ports):
    """Separate real port/unit health from successful observation."""
    rows={u.get("unit"):u for u in units if isinstance(u,dict)}
    checks=[]
    for name,port in (("memory-vla-web-8765.service","8765"),("memory-vla-mcp.service","8767")):
        row=rows.get(name,{})
        reachable=ports.get(port) is True
        if row.get("query_ok") is not True:
            state="observation_unavailable"
            action="inspect_registered_unit_status"
        elif row.get("LoadState")!="loaded":
            state="unit_unavailable"
            action="inspect_installed_service"
        elif row.get("ActiveState")!="active" or row.get("SubState")!="running":
            state="unit_not_running"
            action="observe_systemd_restart_policy_and_exact_unit_before_recovery"
        elif not reachable:
            state="port_unreachable"
            action="inspect_service_readiness_and_safe_restart_preview"
        else:
            state="healthy"
            action=None
        checks.append({"unit":name,"port":port,"state":state,"port_reachable":reachable,
                       "restart_policy":row.get("Restart"),"restart_count":row.get("NRestarts"),
                       "next_action":action,"automatic_mutation":False})
    count=sum(c["state"]=="healthy" for c in checks)
    return {"ok":count==len(checks),"status":"ok" if count==len(checks) else "partial" if count else "error",
            "checks":checks,"restart_requires_existing_protected_workflow":True,
            "note":"An unavailable MCP endpoint cannot repair itself through an MCP call; systemd supervision is independent."}



class Operations:
    def __init__(self, workbench, jobs, root=ROOT):
        self.workbench, self.jobs, self.root = workbench, jobs, Path(root)
        try:
            self.loaded_head = _git_head(self.root)
            self.loaded_modules = _module_hashes(self.root)
        except (OSError, subprocess.SubprocessError):
            self.loaded_head, self.loaded_modules = None, {}

    async def storage(self, host="all", action="disks", path=None, offset=0, limit=50):
        if host not in (*HOSTS, "all") or action not in ("disks", "browse", "size"):
            fail("select a registered host and disks/browse/size")
        if action != "disks":
            if host == "all" or not isinstance(path, str) or not path.startswith("/") or ".." in Path(path).parts:
                fail("browse/size requires one registered host and absolute resource path")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            fail("invalid storage page")
        async def read(target):
            try:
                params = {"host": target, "action": action}
                if action != "disks":
                    params.update(path=path, offset=offset, limit=limit)
                result = await self.workbench._request("/api/registry/storage", params=params)
                if not isinstance(result, dict) or result.get("error"):
                    fail("storage response unavailable")
                # Do not mutate cached/native response objects across calls.
                result = dict(result)
                result.pop("metadata", None)
                result.pop("metadata_sha256", None)
                result.pop("metadata_status", None)
                # The native browser already checks registered roots. Return
                # content only for explicit, canonical training metadata files.
                raw = result.pop("preview", None)
                if action == "browse" and isinstance(path, str) and re.fullmatch(
                        r"/nvme3/projects/memory_vla/Output/B1k2026/v0/v(?:00|01|02|03|04)/train\d{3,}/(?:run|status|checkpoint_index)\.json", path):
                    if (result.get("path") == path and result.get("type") == "file"
                            and result.get("is_symlink") is False and result.get("truncated") is False
                            and isinstance(raw, str) and len(raw.encode("utf-8")) <= 65536):
                        try:
                            metadata = json.loads(raw)
                            if not isinstance(metadata, dict):
                                raise ValueError("expected object")
                            result["metadata"] = metadata
                            result["metadata_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                            result["metadata_status"] = "complete"
                        except (ValueError, TypeError):
                            result["metadata_status"] = "invalid_json"
                    else:
                        result["metadata_status"] = "unavailable_or_truncated"
                if action == "disks":
                    for disk in result.get("disks", []):
                        if isinstance(disk, dict):
                            disk.setdefault("inode_free", None)
                            disk.setdefault("inode_total", None)
                            # Older running 8765 processes may not expose inode counters yet.
                            if target == "4090" and disk["inode_total"] is None:
                                mount = disk.get("mount")
                                if isinstance(mount,str) and mount.startswith("/"):
                                    try:
                                        fs = os.statvfs(mount)
                                        disk["inode_total"] = fs.f_files or None
                                        disk["inode_free"] = fs.f_favail if fs.f_files else None
                                    except OSError:
                                        pass
                return {"host": target, "ok": True, "optional": target == "A6000", **result}
            except (WorkbenchError, OSError, ValueError) as exc:
                return {"host": target, "ok": False, "optional": target == "A6000",
                        "error": str(exc)[:500]}
        rows = await asyncio.gather(*(read(h) for h in (HOSTS if host == "all" else (host,))))
        required = [r for r in rows if not r["optional"] or host != "all"]
        ok = all(r["ok"] for r in required)
        return dict(ok=ok, status="ok" if ok else "partial", hosts=rows,
                    note="Directory sizes are on demand; no recursive scan of all storage.")

    async def file_management(self, host, req, preview=True, preview_sha256=""):
        if host not in HOSTS or not isinstance(req,dict):
            fail("one registered file host and structured request required")
        if set(req)-{"op","path","destination","text","trash_token","offset","limit","token","transaction_id","source_id","transfer_token","expected_sha256","version_token","target_host"}:
            fail("unknown file management fields")
        op=req.get("op")
        if op not in ("roots","list","read","status","mkdir","write","edit","versions","version_read","version_restore","copy","move","trash","restore","purge","tree_copy","tree_continue","tree_status","tree_run","tree_pause","tree_cancel","tree_resume","tree_residue","source_options","tree_attest","resource_adopt","resource_adopt_status","resource_dependencies","cross_register"):
            fail("unknown file management operation")
        payload=dict(req)
        if op not in ("roots","list","read","status","versions","version_read","tree_status","tree_residue","source_options","tree_attest","resource_adopt_status","resource_dependencies"):
            payload.update(preview=preview)
            if not preview:
                if not re.fullmatch(r"[a-f0-9]{64}",str(preview_sha256)):
                    fail("matching file preview token required")
                payload["token"]=preview_sha256
        async with httpx.AsyncClient(base_url=self.workbench.base_url,timeout=110,trust_env=False,follow_redirects=False) as client:
            response=await client.post("/api/registry/storage",json={"host":host,"action":"file_manage","file_request":payload})
        value=response.json()
        if response.status_code not in (200,202) or not isinstance(value,dict) or not value.get("state"):
            fail(str(value.get("error","file management unavailable"))[:1000] if isinstance(value,dict) else "invalid file response")
        if op=="resource_dependencies":
            from workbench.resources.resource_dependencies import references,TERMINAL
            target=Path(req["path"])
            if value.get("path")!=str(target) or value.get("source_id")!=req.get("source_id") or value.get("host")!=host:
                fail("native dependency identity mismatch")
            inventories={}
            job_hits=[]
            total=0
            for kind in ("training","inference","evaluation","benchmark"):
                try:
                    rows=await self.jobs._rows(kind)
                    if not isinstance(rows,list):
                        raise ValueError("invalid job inventory")
                    inventories[kind]={"state":"observed","rows":len(rows)}
                    for row in rows:
                        fields=references(row,target)
                        if fields:
                            total+=1
                            if len(job_hits)<100:
                                state=row.get("state") or row.get("status") or "unknown"
                                job_hits.append(dict(kind=kind,job_id=_identity(kind,row),state=state,
                                    device=row.get("device"),classification="historical" if state in TERMINAL and not row.get("worker_alive") else "potentially_active",
                                    fields=fields[:32]))
                except Exception as exc:
                    inventories[kind]={"state":"unavailable","error":type(exc).__name__}
            value=dict(value,job_inventory=inventories,job_references=job_hits,job_reference_count=total,
                        coverage_limit="Exact structured absolute paths; native MCP inventories and owned host processes; aliases, unregistered consumers and future jobs may be missed.",
                        cleanup_authorized=False)
        state=value["state"]
        result=dict(ok=state in ("ok","preview","complete","running","busy","attested","paused","cancelled"),status=state,file=value)
        if state=="preview":
            result["preview_sha256"]=value["token"]
        return result

    async def storage_workflow(self, operation, recipe_id=None, cleanup_job_id=None,
                               preview=True, preview_sha256=""):
        """Reuse the registered Workbench transfer and local cleanup routes.
        Transfer is copy/verify/publish, not source deletion. Cleanup preview
        does not authorize permanent deletion. No arbitrary route or path.
        """
        if operation in ("training_release_status","training_cleanup_status","training_release_recover"):
            if not isinstance(recipe_id,str) or not re.fullmatch(r"b1k2026__v0__v(?:00|01|02|03|04)__train\d{3,}",recipe_id) or not re.fullmatch(r"[a-f0-9]{64}",str(preview_sha256)):
                fail("exact run and original full preview digest required")
            recover=operation=="training_release_recover"
            if recover and preview:
                fail("recovery requires explicit preview=false; use training_release_status first")
            kind="cleanup" if operation=="training_cleanup_status" else "release"
            async with httpx.AsyncClient(base_url=self.workbench.base_url,timeout=120,trust_env=False,follow_redirects=False) as client:
                response=await client.post("/api/training/release-slot",json={"benchmark":"b1k2026","device":"a100","run":recipe_id,
                    "mode":"recover" if recover else "status","kind":kind,"expected_cleanup_digest":preview_sha256})
            value=response.json()
            if response.status_code not in (200,202) or not isinstance(value,dict) or value.get("error"):
                fail(str(value.get("error",f"recovery unavailable HTTP {response.status_code}"))[:1000] if isinstance(value,dict) else "invalid recovery response")
            if value.get("run")!=recipe_id or value.get("token",value.get("expected_cleanup_digest"))!=preview_sha256:
                fail("recovery identity mismatch")
            return dict(ok=True,status=value["state"],recovery=value)
        if operation == "training_cleanup":
            if not isinstance(recipe_id,str) or not re.fullmatch(r"b1k2026__v0__v(?:00|01|02|03|04)__train\d{3,}",recipe_id):
                fail("exact canonical historical training identity required")
            async def dispose(payload):
                async with httpx.AsyncClient(base_url=self.workbench.base_url,timeout=180,trust_env=False,follow_redirects=False) as client:
                    response=await client.post("/api/training/delete",json={"benchmark":"b1k2026","device":"a100","run":recipe_id,"delete_files":True,**payload})
                value=response.json()
                if response.status_code not in (200,202) or not isinstance(value,dict) or value.get("error"):
                    fail(str(value.get("error","cleanup rejected"))[:1000] if isinstance(value,dict) else "invalid native cleanup response")
                return value
            plan=await dispose({"preview":True})
            expected=plan.get("expected_output")
            token=plan.get("expected_cleanup_digest")
            if (plan.get("run")!=recipe_id or plan.get("state")!="preview"
                    or not isinstance(expected,str) or not re.fullmatch(r"[a-f0-9]{64}",str(token))):
                fail("native historical cleanup preview identity mismatch")
            if preview:
                return dict(ok=True,status="preview",preview_sha256=token,cleanup=plan,
                            note="Permanent deletion of exact terminal run artifacts; historical identity retained.")
            if preview_sha256!=token:
                fail("matching historical cleanup preview required")
            try:
                receipt=await dispose({"preview":False,"confirm":True,"expected_output":expected,"expected_cleanup_digest":token})
            except (httpx.HTTPError,WorkbenchError,ValueError) as exc:
                return dict(ok=False,status="submission_unknown",run=recipe_id,error=str(exc)[:1000],
                            note="Inspect native cleanup archive and target existence before retry.")
            ok=receipt.get("state")=="deleted" and receipt.get("run")==recipe_id
            return dict(ok=ok,status="deleted" if ok else "submission_unknown",cleanup=receipt)
        if operation == "training_release":
            if not isinstance(recipe_id,str) or not re.fullmatch(r"b1k2026__v0__v(?:00|01|02|03|04)__train\d{3,}",recipe_id):
                fail("exact canonical parent training identity required")
            async def post(payload):
                async with httpx.AsyncClient(base_url=self.workbench.base_url,timeout=120,trust_env=False,follow_redirects=False) as client:
                    response=await client.post("/api/training/release-slot",json={"benchmark":"b1k2026","device":"a100",**payload})
                value=response.json()
                if response.status_code not in (200,202) or not isinstance(value,dict) or value.get("error"):
                    fail(str(value.get("error","release rejected"))[:1000] if isinstance(value,dict) else "invalid slot release response")
                return value
            plan=await post({"run":recipe_id,"preview":True})
            token=plan.get("expected_cleanup_digest")
            if plan.get("run")!=recipe_id or plan.get("state")!="preview" or not re.fullmatch(r"[a-f0-9]{64}",str(token)):
                fail("native release preview identity mismatch")
            if preview:
                return dict(ok=True,status="preview",preview_sha256=token,release=plan)
            if preview_sha256!=token:
                fail("matching slot release preview required")
            try:
                receipt=await post({"run":recipe_id,"preview":False,"expected_cleanup_digest":token})
            except (httpx.HTTPError,WorkbenchError,ValueError) as exc:
                return dict(ok=False,status="submission_unknown",run=recipe_id,error=str(exc)[:1000],
                            note="Inspect native archive, binding archive and allocation before retrying.")
            return dict(ok=receipt.get("state")=="released" and receipt.get("run")==recipe_id,
                        status="released" if receipt.get("state")=="released" and receipt.get("run")==recipe_id else "submission_unknown",release=receipt)
        if operation in ("cleanup_preview","cleanup_status"):
            params={"action":"preview" if operation=="cleanup_preview" else "status"}
            if operation=="cleanup_status":
                if not re.fullmatch(r"[a-f0-9]{32}",str(cleanup_job_id or "")):
                    fail("exact cleanup job identity required")
                params["job_id"]=cleanup_job_id
            result=await self.workbench._request("/api/resources/cleanup",params=params)
            if not isinstance(result,dict) or result.get("error"):
                fail("cleanup inventory unavailable")
            return dict(ok=True,status="ok",operation=operation,**bounded(result))
        if operation=="transfer_list":
            result=await self.workbench._request("/api/resources/transfers",params={"action":"options"})
            if not isinstance(result,dict) or not isinstance(result.get("recipes"),list):
                fail("registered transfer inventory unavailable")
            return dict(ok=True,status="ok",recipes=result["recipes"])
        if operation not in ("transfer_status","transfer_start") or not isinstance(recipe_id,str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}",recipe_id):
            fail("registered transfer recipe required")
        if operation=="transfer_status":
            result=await self.workbench._request("/api/resources/transfers",params={"action":"status","recipe_id":recipe_id})
            if not isinstance(result,dict) or result.get("error"):
                fail("transfer status unavailable")
            return dict(ok=True,status="ok",transfer=result)
        async def post(payload):
            async with httpx.AsyncClient(base_url=self.workbench.base_url,timeout=120,trust_env=False,follow_redirects=False) as transport:
                response=await transport.post("/api/resources/transfers",json=payload)
            value=response.json()
            if response.status_code not in (200,202) or not isinstance(value,dict) or value.get("error"):
                fail(str(value.get("error","transfer rejected"))[:500] if isinstance(value,dict) else "invalid transfer response")
            return value
        plan=await post({"action":"preview","recipe_id":recipe_id})
        job_id=plan.get("job_id")
        if not isinstance(job_id,str) or not re.fullmatch(r"[a-f0-9]{20}",job_id):
            fail("transfer preview did not return exact registered identity")
        binding=digest({"operation":operation,"recipe_id":recipe_id,"job_id":job_id})
        if preview:
            return dict(ok=True,status="preview",transfer=plan,preview_sha256=binding,
                        note="Copy only; does not release source disk space.")
        if preview_sha256!=binding:
            fail("matching transfer preview required")
        try:
            receipt=await post({"action":"start","recipe_id":recipe_id,"expected_job_id":job_id})
        except (httpx.HTTPError, WorkbenchError, ValueError) as exc:
            # A failed response can follow an accepted native mutation.
            # Never replay; the stable recipe/job identity supports status readback.
            return dict(ok=False,status="submission_unknown",recipe_id=recipe_id,
                        expected_job_id=job_id,error=str(exc)[:500],
                        note="Query transfer_status for this recipe; do not resubmit blindly.")
        if receipt.get("job_id") != job_id or receipt.get("id") != recipe_id:
            return dict(ok=False,status="submission_unknown",recipe_id=recipe_id,
                        expected_job_id=job_id,note="Native transfer receipt identity mismatch; query transfer_status.")
        return dict(ok=True,status="submitted",transfer=receipt)

    async def checkpoint_metadata(self, host, path, checkpoint_sha256):
        """Read only selected fields of a canonical published checkpoint manifest.

        This checks the recorded identity, not the underlying tensor bytes.
        Storage browse remains metadata-only for arbitrary resource paths.
        """
        if host not in ("4090","A100"):
            fail("checkpoint metadata requires 4090 or A100")
        if not isinstance(path,str) or len(path)>512 or not path.startswith("/") or ".." in Path(path).parts:
            fail("canonical absolute checkpoint path required")
        m=re.fullmatch(r"/nvme3/projects/memory_vla/Output/B1k2026/(v[0-9]+)/(v[0-9]+)/(train[0-9]{3,5})/step([0-9]{6,8})/checkpoint",path)
        if not m or not re.fullmatch(r"[0-9a-f]{64}",str(checkpoint_sha256 or "")):
            fail("canonical B1K2026 checkpoint and expected SHA-256 required")
        family,version,train,step=m.groups()
        run_id="b1k2026__"+family+"__"+version+"__"+train
        async def read_json(name):
            target=path+"/"+name
            result=await self.workbench._request("/api/registry/storage",
                params={"host":host,"action":"browse","path":target,"offset":0,"limit":1})
            if (not isinstance(result,dict) or result.get("error") or
                result.get("path")!=target or result.get("type")!="file" or
                result.get("is_symlink") is not False or result.get("truncated") is not False):
                fail("checkpoint metadata file unavailable or unsafe")
            raw=result.get("preview")
            if not isinstance(raw,str) or len(raw.encode("utf-8"))>65536:
                fail("checkpoint metadata preview unavailable")
            try:
                data=json.loads(raw)
            except (ValueError,TypeError):
                fail("invalid checkpoint metadata JSON")
            if not isinstance(data,dict):
                fail("checkpoint metadata must be a JSON object")
            return data,hashlib.sha256(raw.encode("utf-8")).hexdigest()
        manifest,manifest_hash=await read_json("checkpoint_manifest.json")
        if (manifest.get("run_id")!=run_id or type(manifest.get("optimizer_step")) is not int or
            manifest["optimizer_step"]!=int(step) or manifest.get("checkpoint_sha256")!=checkpoint_sha256):
            fail("recorded checkpoint identity mismatch","checkpoint_identity_mismatch")
        config,config_hash=await read_json("config.json")
        _,after_hash=await read_json("checkpoint_manifest.json")
        if after_hash!=manifest_hash:
            fail("checkpoint manifest changed during read","checkpoint_identity_mismatch")
        # Only explicit non-sensitive scalars; no raw file content or arbitrary paths.
        identity={k:manifest[k] for k in ("schema","run_id","optimizer_step","checkpoint_sha256",
                    "source_sha256","source_commit","dataset_manifest_sha256","created_at")
                  if k in manifest and type(manifest[k]) in (str,int,float,bool) and
                  len(str(manifest[k]))<=256}
        fields={k:config[k] for k in ("model_type","action_dim","state_dim","action_horizon",
                    "hidden_size","max_action_dim","max_state_dim","torch_dtype","num_inference_timesteps")
                if k in config and type(config[k]) in (str,int,float,bool) and len(str(config[k]))<=128}
        return dict(ok=True,status="ok",host=host,path=path,identity=identity,
                    manifest_sha256=manifest_hash,config_sha256=config_hash,config=fields,
                    recorded_identity_verified=True,weights_rehashed=False,
                    note="Recorded identity verified; tensor files not read or rehashed.")

    def health(self):
        units = [_unit(name) for name in UNITS]
        try:
            # Detect the installed tunnel unit by service name, without returning
            # command lines, credentials, environment or unrelated unit details.
            listing = subprocess.run(["systemctl","--user","list-units","--all",
                "--type=service","--no-legend","--no-pager","--plain"],
                capture_output=True,text=True,timeout=5)
            names = [line.split()[0] for line in listing.stdout.splitlines() if line.split()]
            tunnel = [_unit(name) for name in names if re.fullmatch(
                r"[A-Za-z0-9_.@-]*tunnel[A-Za-z0-9_.@-]*\.service", name)][:8]
        except (OSError, subprocess.SubprocessError):
            tunnel = []
        head = _git_head(self.root)
        hashes = _module_hashes(self.root)
        ports={"8765":_port(8765),"8767":_port(8767)}
        service_health=assess_service_health(units,ports)
        from workbench.artifacts.training_source_archive import release_cache_status
        from workbench.artifacts.training_history_payloads import release_payload_status
        return dict(archive_cache_verification=release_cache_status(self.root),
                    historical_payload_verification=release_payload_status(self.root),
                    ok=service_health["ok"],status=service_health["status"],units=units,tunnel_units=tunnel,
                    tunnel_status="unit_inventory" if tunnel else "not_confirmed",
                    ports=ports,service_health=service_health,
                    git_head=head, mcp_loaded_head=self.loaded_head,
                    mcp_source_changed=hashes != self.loaded_modules,
                    changed_mcp_modules=sorted(k for k in set(hashes)|set(self.loaded_modules)
                        if hashes.get(k) != self.loaded_modules.get(k)),
                    git_sync_receipt=_receipt(self.root, datetime(1970,1,1,tzinfo=timezone.utc)),
                    note="Port probe is not an end-to-end tunnel test; an old loaded HEAD alone does not require restart.")

    async def options(self, kind, field=None, offset=0, limit=50):
        if kind not in ROUTES:
            fail("kind must be training/inference/evaluation/benchmark")
        if kind in ("training","evaluation","inference") and field=="baseline_inventory":
            from benchmarks.b1k2026.research_inventory import organize_baselines
            training,evaluation,weights=await asyncio.gather(
                self.workbench.get_experiments(benchmark=BENCHMARK,kind_filter="training",limit=100),
                self.workbench.get_experiments(benchmark=BENCHMARK,kind_filter="evaluation",limit=100),
                self.workbench._request("/api/inference/options",params={"benchmark":BENCHMARK,"device":"a100"}))
            report=organize_baselines(training.get("jobs",[]),evaluation.get("jobs",[]),weights.get("checkpoints",[]))
            complete=all(x.get("status")=="ok" and x.get("next_offset") is None for x in (training,evaluation))
            report["inventory_complete"]=complete
            report["training_total"]=training.get("total")
            report["evaluation_total"]=evaluation.get("total")
            report["checkpoint_catalog_issues"]=weights.get("checkpoint_catalog_issues",[])
            # Each baseline group contains exact provenance; page groups to
            # keep responses bounded. This is not a deletion preview.
            return dict(ok=complete,status="ok" if complete else "partial",kind=kind,
                        inventory={k:v for k,v in report.items() if k!="runs"},
                        **bounded(report["runs"],offset,limit,None))
        if kind == "evaluation" and field == "lifecycle_health":
            from workbench.mcp.failure_analysis import evaluation_lifecycle_health
            queue,pipeline=await asyncio.gather(
                self.workbench._request("/api/training/auto-evaluation"),
                self.workbench._request("/api/launch/pipeline",params={"benchmark":BENCHMARK}))
            report=evaluation_lifecycle_health(queue,pipeline,now=datetime.now(timezone.utc).timestamp())
            return dict(ok=report["ok"],status=report["status"],kind=kind,value=report)
        if kind == "evaluation" and field in ("pipeline_status","inference_reaper"):
            data=await self.workbench._request("/api/launch/pipeline",params={"benchmark":BENCHMARK})
            if not isinstance(data,dict) or data.get("available") is not True:
                fail("evaluation pipeline unavailable")
            if field=="inference_reaper":
                return dict(ok=True,kind=kind,value=data.get("reaper_health") or {"state":"unavailable"})
            rows=[]
            for row in data.get("jobs") or []:
                if isinstance(row,dict):
                    rows.append({k:row[k] for k in ("id","state","message","stage","evaluation_id","service","error_phase","error_type","service_released","service_release_state","service_release_error","updated_at") if k in row})
            return dict(ok=True,kind=kind,**bounded(rows,offset,limit,None))
        if kind == "evaluation" and field == "stage_registry":
            data = await self.workbench._request("/api/b1k2026/stages/options", params={"task": 40, "device": "local"})
            return dict(ok=True, kind=kind, value=data)
        if kind == "evaluation" and field == "evaluation_coverage":
            data = await self.workbench._request("/api/launch/jobs",params={"benchmark":BENCHMARK,"view":"catalog"})
            return dict(ok=True,kind=kind,**bounded(data.get("evaluation_coverage",[]),offset,limit,None))
        if kind == "evaluation" and field in ("auto_evaluation_queue", "auto_evaluation_queue.plans", "auto_evaluation_queue.pending"):
            data = await self.workbench._request("/api/training/auto-evaluation")
            subfield = field.partition(".")[2] or None
            page = bounded(data, offset, limit, subfield)
            if "field_catalog" in page:
                for entry in page["field_catalog"]:
                    if entry["field"] in ("plans", "pending"):
                        entry["select_field"] = "auto_evaluation_queue." + entry["field"]
            return dict(ok=True, kind=kind, **page)
        params = {} if kind == "benchmark" else {"benchmark": BENCHMARK, "device": DEVICES[kind]}
        data = await self.workbench._request(ROUTES[kind]+"/options", params=params)
        if kind == "training" and isinstance(data, dict):
            # Reuse the same catalog validator as the native HTTP start path.
            # Publish bindings, never silently choose a scientific plan node.
            if field in (None, "agent_plan_bindings"):
                from workbench.experiments.catalog import workflow_plans, experiment_record
                plans = {}
                from benchmarks.b1k2026.version_registry import VERSION_SPECS
                for version, spec in VERSION_SPECS.items():
                    folder=spec["folder"]
                    directory = self.root / "Output/B1k2026/v0" / folder
                    entry = {"ready":False,"nodes":[]}
                    if directory.is_dir() and directory.resolve() == directory.absolute():
                        files = sorted((directory/"workflow").glob("plan-v[0-9][0-9][0-9].json"))
                        catalog = workflow_plans(directory)
                        versions = catalog["versions"]
                        if files and versions and versions[-1]["version"] == files[-1].stem.removeprefix("plan-"):
                            plan = versions[-1]
                            gates = experiment_record(directory.parent,directory.name)["gates"]
                            entry = {"ready":True,"version":plan["version"],"nodes":[
                                {**{key:node[key] for key in ("id","title","status","acceptance","review_experiment") if key in node},
                                 "review_gate_passed":not node.get("review_experiment") or gates.get(node["review_experiment"])=="true"}
                                for node in plan["nodes"]]}
                    plans[version] = entry
                data = {**data,"agent_plan_bindings":plans,
                        "submission_contract":"Use initiator=agent, exact run_id, notes and explicit latest agent_plan {version,node}. Legacy formal_training_available describes the historical generic preflight gate only; explicitly registered recipes are validated per request."}
        return dict(ok=True, kind=kind, **bounded(data,offset,limit,field))

    async def deploy(self, expected_commit, device="a100"):
        expected = validate_commit(expected_commit)
        if device != "a100":
            fail("native remote deployment currently supports A100; local checkout uses sync_git")
        state = await asyncio.to_thread(get_status, self.root)
        if state["head"] != expected:
            fail("local HEAD differs from requested commit; sync_git first", "source_not_synced")
        # Source bytes are read from Git objects by the native sync handler,
        # not the working tree. Other agents can continue editing.
        if not state.get("refs_stable") or state.get("conflicts") or state.get("operation_markers"):
            fail("Git references or merge state unstable; sync_git first", "source_not_synced")
        receipt = await self.jobs._post("training","sync",{"device":device,"benchmark":BENCHMARK,
                                                          "once":True,"if_changed":True,
                                                          "expected_commit":expected})
        after = await asyncio.to_thread(get_status,self.root)
        confirmed=(receipt.get("state")=="synced"
                   and receipt.get("source_commit")==expected
                   and receipt.get("source_policy")=="git-commit-v1"
                   and re.fullmatch(r"[0-9a-f]{64}",str(receipt.get("digest") or "")) is not None)
        return dict(ok=after["head"]==expected and confirmed and not receipt.get("error"),
                    status="deployment_receipt", expected_commit=expected,
                    local_head_after=after["head"], native_receipt=receipt,
                    note="Deployment receipt is not proof of a running job or a restarted service.")

    async def diagnostics(self, job_id, episode_key=None, section="summary", field=None, offset=0, limit=50):
        if section == "research_line_memory":
            from workbench.experiments.research_line_memory import LINE, SCOPES, SCHEMA
            if field is not None or type(limit) is not int or type(offset) is not int or offset < 0 or not 1 <= limit <= 50:
                fail("invalid research memory query")
            if job_id == "research-line-index":
                scope = episode_key or "b1k2026"
                if scope not in SCOPES:
                    fail("invalid benchmark scope")
                params = dict(scope=scope, offset=offset, limit=limit)
            else:
                if not LINE.fullmatch(job_id) or episode_key is not None or offset:
                    fail("use an exact research line id and omit episode_key")
                params = dict(line=job_id, limit=1)
            data = await self.workbench._request("/api/research-line-memory", params=params)
            if not isinstance(data, dict) or data.get("schema") != SCHEMA or (
                "line" in params and (data.get("line") or {}).get("id") != job_id
            ) or ("scope" in params and data.get("scope") != params["scope"]):
                fail("research line response scope mismatch")
            return dict(ok=True, **data)
        if section == "paper_review_handoff":
            from workbench.mcp.paper_review_claim import redeem
            return await redeem(self.workbench.base_url, job_id, episode_key, field, offset, limit)
        row = await self.jobs._find("evaluation",job_id)
        stage = row.get("stage_protocol") == "diagnostic-stage-v1"
        if section == "collision_report":
            from workbench.artifacts.task40_collision import SCHEMA
            if (stage or row.get("task_id") not in (40, "make_microwave_popcorn") or episode_key is not None
                    or field not in (None, "rows", "stages", "transitions", "top_pairs", "top_pairs_by_episodes",
                                     "self_collision","unexpected_external","global_metrics","top_self_pairs","unclassified_external_objects")):
                fail("select a terminal full Task40 batch without episode_key")
            params = {"run": "b1k2026/"+job_id}
            if field == "rows":
                params["rows"] = "1"
            data = await self.workbench._request("/api/task40-collisions", params=params)
            if (not isinstance(data, dict) or data.get("schema") != SCHEMA or
                    data.get("status") not in ("complete", "pending", "unknown")):
                fail("invalid Task40 collision report", "artifact_unavailable")
            if field is not None and data["status"] == "complete":
                return dict(ok=True, job_id=job_id, section=section, schema=SCHEMA,
                            revision=data["revision"], status="complete", **bounded(data, offset, limit, field))
            return dict(ok=True, job_id=job_id, section=section, **data)
        from workbench.artifacts.episodes import navigation_observation_job, navigation_observation_records
        observation = navigation_observation_job(row)
        from workbench.experiments.evaluation_ledger import is_base_pose_diagnostic
        if is_base_pose_diagnostic(row) and section!='media':
            records=row.get('stage_base_pose_records') or []
            keys=['native:'+r['unit_id'] for r in records]
            if episode_key is not None and episode_key not in keys:
                fail('select an exact recorded episode_key')
            return dict(ok=True,job_id=job_id,episode_key=episode_key,section=section,
                episode_keys=keys,available=False,research_denominator_eligible=False,
                reason='engineering base-pose diagnostic: use artifact=stage_base_pose; legacy stage scores do not apply')
        if observation:
            try:
                records = navigation_observation_records(row)
            except ValueError as exc:
                fail(str(exc),"artifact_unavailable")
            keys = ["native:"+r["unit_id"] for r in records or []]
            if section != "media":
                if episode_key is not None and episode_key not in keys:
                    fail("select an exact recorded episode_key")
                return dict(ok=True,job_id=job_id,episode_key=episode_key,section=section,
                    episode_keys=keys,available=False,research_denominator_eligible=False,
                    reason="engineering observation: use artifact=navigation_observation for validated raw records; stage diagnostic scores do not apply")
        elif stage:
            keys = ["native:"+r["unit_id"] for r in row.get("stage_records",[]) if isinstance(r,dict) and isinstance(r.get("unit_id"),str)]
        else:
            keys = ["native:"+k for k in row.get("native_episode_keys",[]) if isinstance(k,str)]
        if section == "flexitac" and field in ("geometry","collision_audit"):
            if stage or episode_key not in keys or offset != 0:
                fail("select an exact registered full-task episode and omit offset")
            if field == "collision_audit" and row.get("task_id") not in (40,"make_microwave_popcorn"):
                fail("the pinned R1Pro collision audit is registered for native Task40 only")
            from workbench.artifacts.episodes import native_rows
            from workbench.mcp.tactile_geometry import read_tactile_geometry
            def one_frame():
                directory=Path(row["output"]).resolve(strict=True)
                if not directory.is_relative_to(self.root.resolve()):
                    raise ValueError("evaluation output is outside the registered project root")
                matches=[item for item in native_rows(row) if item.get("key")==episode_key]
                if len(matches)!=1:
                    raise ValueError("full-task episode identity must be unique")
                geometry=read_tactile_geometry(directory,matches[0])
                if field == "geometry" or not geometry.get("available"):
                    return geometry
                from workbench.mcp.tactile_collision import audit_registered_geometry
                result=audit_registered_geometry(self.root,geometry)
                return dict(identity=geometry["identity"],sample_tick=geometry["sample_tick"],**result)
            try:
                result=await asyncio.to_thread(one_frame)
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                fail(str(exc)[:300],"artifact_unavailable")
            return dict(ok=True,job_id=job_id,episode_key=episode_key,section=section,**result)
        if section == "media":
            if episode_key is None:
                return dict(ok=True, job_id=job_id, episode_keys=keys)
            if episode_key not in keys:
                fail("select an exact recorded episode_key")
            from workbench.mcp.media_export import export_media
            try:
                value = await asyncio.to_thread(export_media, self.root, row, episode_key, field, offset, limit)
            except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                fail(str(exc)[:500], "artifact_unavailable")
            return dict(ok=True, job_id=job_id, section=section, **value)
        if section=="task40_attempt_pose":
            if stage or row.get("task_id") not in (40,"make_microwave_popcorn") or episode_key is not None:
                fail("Task40 attempt poses require a registered native full-task evaluation; omit episode_key")
            if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=10:
                fail("pose page requires offset >= 0 and limit 1..10")
            from workbench.artifacts.episodes import native_rows
            from workbench.artifacts.task40_attempt_pose import read
            def compute():
                directory=Path(row["output"]).resolve(strict=True)
                if not directory.is_relative_to(self.root.resolve()):
                    raise ValueError("evaluation output is outside the registered project root")
                rows=native_rows(row)
                items=[]
                for source in rows[offset:offset+limit]:
                    try:items.append(read(directory,source))
                    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError):
                        items.append(dict(instance_id=source.get("instance_id"),episode_key=source.get("key"),
                                          reason="trace unavailable or could not be verified"))
                return dict(items=items,total=len(rows),offset=offset,next_offset=offset+len(items) if offset+len(items)<len(rows) else None)
            return dict(ok=True,job_id=job_id,section=section,**await asyncio.to_thread(compute))
        if section == "task40_ordered_report":
            if stage or episode_key is not None or field not in (None, "rows", "stages", "events"):
                fail("select a registered full-task Task40 job and omit episode_key")
            data = await self.workbench._request("/api/task40-flow", params={"run":"b1k2026/"+job_id,"ordered":"1"})
            if not isinstance(data,dict) or data.get("status") not in ("pending", "unknown", "complete"):
                fail("invalid ordered report")
            if data.get("status") != "complete":
                return dict(ok=True,job_id=job_id,section=section,**data)
            if data.get("schema") != "task40-ordered-stage-report-v1":
                fail("ordered report schema mismatch")
            return (dict(ok=True,job_id=job_id,section=section,**{k:v for k,v in data.items() if k!="rows"})
                    if field is None else dict(ok=True,job_id=job_id,section=section,revision=data["revision"],
                    status="complete", **bounded(data,offset,limit,field)))
        if section in ("task40_flow", "task40_research_matrix"):
            if episode_key is not None:
                fail("task40_flow is a job-level report; omit episode_key")
            is_matrix = section == "task40_research_matrix"
            params = {"run":"b1k2026/"+job_id,"offset":offset}
            if is_matrix:
                params.update(diagnosis="1",limit=1)
            data = await self.workbench._request("/api/task40-flow",params=params)
            if not isinstance(data,dict) or data.get("schema")!="task40-full-flow-v1":
                fail("invalid Task40 flow report")
            if is_matrix and ((data.get("research_matrix") or {}).get("version") != "task40-research-matrix-v2"
                              or not isinstance(data.get("revision"), str)):
                fail("Task40 research matrix not available on this Workbench", "artifact_unavailable")
            return (dict(ok=True,job_id=job_id,section=section,**data) if field is None else
                    dict(ok=True,job_id=job_id,section=section,**bounded(data,0,limit,field)))
        if section == "gripper":
            if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=200:
                fail("offset >= 0 and limit 1..200 required")
            if episode_key is not None and episode_key not in keys:
                fail("select an exact recorded episode_key")
            if field not in ((None,"episodes") if episode_key is None else
                             (None,"command_events","physical_events","samples")):
                fail("select gripper episode summaries or command_events/physical_events/samples")
            from workbench.artifacts.episodes import native_rows
            from workbench.artifacts.episode_query_index import read_gripper_evidence
            def read_registered_grippers():
                directory=Path(row["output"]).resolve(strict=True)
                if not directory.is_relative_to(self.root.resolve()):
                    raise ValueError("evaluation output is outside the registered project root")
                rows=native_rows(row)
                by_key={r["key"]:r for r in rows}
                if len(by_key)!=len(rows):raise ValueError("ambiguous native episode identity")
                if episode_key is not None:
                    return read_gripper_evidence(directory,by_key[episode_key])
                # A job page returns up to ten terminal episodes, each exact
                # once. No N*fields*N repeated downsampled curve reads.
                items=[]
                for key in keys[offset:offset+min(limit,10)]:
                    r=by_key.get(key)
                    item=dict(episode_key=key,valid=r.get("valid") if r else None,
                              steps=r.get("steps") if r else None,seed=r.get("seed") if r else None,
                              instance_id=r.get("instance_id") if r else None)
                    if not r or r.get("valid") is not True:
                        items.append(dict(item,available=False,reason="valid terminal episode not confirmed"));continue
                    try:
                        evidence=read_gripper_evidence(directory,r,include_details=False)
                        summary=evidence["summary"]
                        available=any(a[c]["observed_ticks"] for a in summary["arms"].values()
                                      for c in ("command_coverage","physical_coverage"))
                        items.append(dict(item,available=available,source=evidence["source"],summary=summary))
                    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                        items.append(dict(item,available=False,reason=str(exc)[:300]))
                return items
            try:
                evidence=await asyncio.to_thread(read_registered_grippers)
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                fail(str(exc)[:300],"artifact_unavailable")
            if episode_key is None:
                summaries=[r["summary"] for r in evidence if "summary" in r]
                def sum_known(values):
                    vals=[v for v in values if v is not None]
                    return sum(vals) if vals else None
                arm_totals={}
                for side in ("left","right"):
                    arms=[s["arms"][side] for s in summaries]
                    arm_totals[side]=dict(
                        command_episode_coverage={status:sum(a["command_coverage"]["status"]==status for a in arms) for status in ("complete","partial","unavailable")},
                        physical_episode_coverage={status:sum(a["physical_coverage"]["status"]==status for a in arms) for status in ("complete","partial","unavailable")},
                        polarity_count_available_episodes=sum(a["command"]["polarity_switches"] is not None for a in arms),
                        physical_count_available_episodes=sum(a["physical"]["physical_oscillation_events"] is not None for a in arms),
                        command_observed_ticks=sum(a["command_coverage"]["observed_ticks"] for a in arms),
                        command_missing_ticks=sum(a["command_coverage"]["missing_ticks"] for a in arms),
                        physical_observed_ticks=sum(a["physical_coverage"]["observed_ticks"] for a in arms),
                        physical_missing_ticks=sum(a["physical_coverage"]["missing_ticks"] for a in arms),
                        polarity_switches_observed=sum_known([a["command"]["polarity_switches"] for a in arms]),
                        short_pulses_observed={sign:{str(n):sum_known([a["command"]["short_pulses"][sign][str(n)] for a in arms]) for n in (1,2)} for sign in ("positive","negative")},
                        short_pulse_count_available_episodes={sign:{str(n):sum(a["command"]["short_pulses"][sign][str(n)] is not None for a in arms) for n in (1,2)} for sign in ("positive","negative")},
                        physical_oscillation_events_observed=sum_known([a["physical"]["physical_oscillation_events"] for a in arms]))
                progress=row.get("progress") or {}
                planned=progress.get("requested_episodes",row.get("planned_episodes",row.get("rollouts"))) if isinstance(progress,dict) else None
                planned=planned if type(planned) is int and planned>=len(keys) else None
                end=offset+len(evidence)
                return dict(ok=True,job_id=job_id,section=section,available=any(r["available"] for r in evidence),
                    total=len(keys),offset=offset,next_offset=end if end<len(keys) else None,items=evidence,
                    summary=dict(scope="this_page_only",registered_terminal_episodes=len(keys),planned_episodes=planned,
                        not_yet_terminal_episodes=planned-len(keys) if planned is not None else None,
                        page_episodes=len(evidence),available_episodes=sum(r["available"] for r in evidence),
                        unavailable_episodes=sum(not r["available"] for r in evidence),
                        valid_episodes=sum(r["valid"] is True for r in evidence),
                        unquantified_valid_episodes=sum(r["valid"] is True and "summary" not in r for r in evidence),
                        expected_valid_ticks=sum(r["steps"] for r in evidence if r["valid"] is True and type(r["steps"]) is int),
                        unquantified_valid_ticks=sum(r["steps"] for r in evidence if r["valid"] is True and "summary" not in r and type(r["steps"]) is int),
                        quantified_expected_ticks=sum(s["expected_control_ticks"] for s in summaries),
                        quantified_recorded_ticks=sum(s["recorded_control_ticks"] for s in summaries),
                        unknown_or_invalid_episode_steps=sum((r["steps"] or 0) for r in evidence if "summary" not in r and type(r["steps"]) is int),
                        arms=arm_totals))
            summary=evidence["summary"]
            page=bounded(evidence[field],offset,limit) if field else {"field_catalog":[
                dict(field=k,type="list",count=len(evidence[k])) for k in ("command_events","physical_events","samples")],"select_field":True}
            return dict(ok=True,job_id=job_id,episode_key=episode_key,section=section,
                available=any(a[c]["observed_ticks"] for a in summary["arms"].values()
                              for c in ("command_coverage","physical_coverage")),
                source=evidence["source"],summary=summary,**page)
        if section == "contacts":
            if episode_key is None:
                return dict(ok=True,job_id=job_id,section=section,episode_keys=keys)
            if episode_key not in keys:
                fail("select an exact recorded episode_key")
            if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=200:
                fail("offset >= 0 and limit 1..200 required")
            if field not in (None, "samples", "intervals"):
                fail("select samples or intervals")
            from workbench.artifacts.episodes import native_rows
            from workbench.artifacts.episode_query_index import read_contact_evidence
            def read_registered_contacts():
                directory=Path(row["output"]).resolve(strict=True)
                if not directory.is_relative_to(self.root.resolve()):
                    raise ValueError("evaluation output is outside the registered project root")
                matches=[r for r in native_rows(row) if r["key"]==episode_key]
                if len(matches)!=1:
                    raise ValueError("episode identity must resolve to one terminal record")
                return read_contact_evidence(directory,matches[0])
            try:
                evidence=await asyncio.to_thread(read_registered_contacts)
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                fail(str(exc)[:300],"artifact_unavailable")
            # Keep summary and both selectable pages bounded, even for long episodes.
            page=bounded(evidence[field],offset,limit) if field else {
                "field_catalog":[dict(field=k,type="list",count=len(evidence[k]))
                                 for k in ("samples","intervals")],
                "select_field":True}
            return dict(ok=True,job_id=job_id,episode_key=episode_key,section=section,
                        available=evidence["summary"]["available_samples"]>0,
                        source=evidence["source"],summary=evidence["summary"],**page)
        if section in ("failure_timeline","failure_summary"):
            if section=="failure_timeline" and episode_key is None:
                return dict(ok=True,job_id=job_id,episode_keys=keys)
            if section=="failure_summary" and episode_key is not None:
                fail("failure_summary is a job-level diagnostic; omit episode_key")
            if episode_key is not None and episode_key not in keys:
                fail("select an exact recorded episode_key")
            from workbench.artifacts.episodes import native_rows
            from workbench.artifacts.episode_diagnostics import read_failure
            from workbench.artifacts.failure_timeline import summarize
            def read_registered():
                directory=Path(row["output"]).resolve(strict=True)
                if not directory.is_relative_to(self.root.resolve()):
                    raise ValueError("evaluation output is outside the registered project root")
                rows=native_rows(row)
                by_key={r["key"]:r for r in rows}
                if len(by_key)!=len(rows):
                    raise ValueError("ambiguous native episode identity")
                if episode_key is not None:
                    if episode_key not in by_key:
                        raise ValueError("episode terminal record missing")
                    return read_failure(directory,by_key[episode_key])
                completed=[];unavailable=[]
                for key in keys:
                    if key not in by_key:
                        unavailable.append(dict(episode_key=key,reason="terminal record missing"));continue
                    try:
                        item=read_failure(directory,by_key[key])
                        if item.get("available") and item.get("timeline"):
                            completed.append(dict(episode_key=key,timeline=item["timeline"]))
                        else:
                            unavailable.append(dict(episode_key=key,reason=item.get("reason") or "timeline missing"))
                    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                        unavailable.append(dict(episode_key=key,reason=str(exc)[:300]))
                return dict(available=bool(completed),timeline=summarize(completed,total=len(keys),unavailable=unavailable))
            try:
                item=await asyncio.to_thread(read_registered)
            except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:
                fail(str(exc),"artifact_unavailable")
            return dict(ok=True,job_id=job_id,episode_key=episode_key,section=section,
                        available=item.get("available"),identity=item.get("identity"),
                        reason=item.get("reason"),**bounded(item.get("timeline"),offset,limit,field))
        if section == "grouped_offline_screen":
            if episode_key is None:
                return dict(ok=True, job_id=job_id, section=section, episode_keys=keys)
            if episode_key not in keys:
                fail("select an exact recorded episode_key")
            data = await self.workbench._request("/api/episode-diagnostics",
                    params={"run": "b1k2026/" + job_id, "episode_key": episode_key,
                            "profile": "grouped_offline"})
            if not isinstance(data, dict):
                fail("invalid grouped offline diagnostic response", "artifact_unavailable")
            if data.get("error"):
                fail(str(data["error"])[:300], "artifact_unavailable")
            result = data
            if not result.get("available", True):
                return dict(ok=True, job_id=job_id, episode_key=episode_key, section=section, **result)
            return dict(ok=True, job_id=job_id, episode_key=episode_key, section=section,
                        **bounded(result, offset, limit, field))
        if episode_key is None:
            return dict(ok=True,job_id=job_id,episode_keys=keys)
        if episode_key not in keys or section not in DIAGNOSTIC_FIELDS:
            fail("select an exact recorded episode_key and diagnostic section")
        data = await self.workbench._request("/api/episode-diagnostics",
                params={"run":"b1k2026/"+job_id,"episode_key":episode_key})
        if not isinstance(data,dict):
            fail("invalid diagnostic response")
        result = dict(ok=True,job_id=job_id,episode_key=episode_key,
                      available=data.get("available") is True,identity=data.get("identity"),
                      sections=[k for k in DIAGNOSTIC_FIELDS if k in data],
                      reason=data.get("reason"),errors={k:v for k,v in data.items() if k.endswith("_error")})
        if section in data:
            result.update(bounded(data[section],offset,limit,field))
        else:
            result["section_available"]=False
        return result

    @staticmethod
    def _membership_plan(row, job_id, graph):
        ref=_evaluation_reference(row)
        match=re.fullmatch(r"Output/B1k2026/v0/(v0([0-4]))/(train\d+)/step(\d+)/eval/task\d{3}/eval\d+",ref)
        if (not re.fullmatch(r"[a-f0-9]{12}",job_id) or not match
                or row.get("state") not in ("complete","completed")
                or row.get("active") is True or row.get("stage_protocol")=="diagnostic-stage-v1"
                or row.get("evaluation_mode")=="fast-debug"):
            fail("research membership requires a completed native full-task evaluation")
        pi=row.get("policy_identity") or {}
        sha=row.get("checkpoint_sha256") or pi.get("checkpoint_sha256")
        if not isinstance(sha,str) or not re.fullmatch(r"[a-f0-9]{64}",sha):
            fail("missing verified evaluation checkpoint identity")
        if row.get("engineering_only") is True or row.get("engineering_smoke") is True or row.get("category") in ("engineering","engineering_test","engineering_preflight"):
            fail("engineering evaluations cannot be assigned to a research version")
        if not isinstance(graph,dict) or type(graph.get("revision")) is not int:
            fail("invalid research graph revision")
        version=int(match.group(2))
        run=f"b1k2026__v0__{match.group(1)}__{match.group(3)}"
        ids={job_id, "b1k2026/"+job_id, ref, row.get("folder")}
        def record(link):
            try:
                p=json.loads(link["record"])
                return p if link.get("scope")==BENCHMARK and isinstance(p,list) else []
            except (KeyError,ValueError,TypeError):
                return []
        def matches(link):
            p=record(link)
            return len(p)==3 and p[:2]==["eval",BENCHMARK] and isinstance(p[2],str) and p[2] in ids
        links=graph.get("links",[])
        inherited={link["scheme"] for link in links
                   if (p:=record(link)) and len(p)>=3 and p[0]=="train" and p[2]==run}
        nodes={x["id"]:x for x in graph.get("items",[]) if x.get("scope")==BENCHMARK}
        schemes=[]
        for node in nodes.values():
            topic=nodes.get(node["parent"],{})
            if node.get("kind")!="scheme" or topic.get("kind")!="topic":
                continue
            try: root=json.loads(topic["parent"])
            except (KeyError,ValueError,TypeError): continue
            if (len(root)<2 or root[0]!="version" or not isinstance(root[1],str)
                    or not re.fullmatch(r"V0?"+str(version),re.sub("[^A-Za-z0-9]","",root[1]).upper())):
                continue
            schemes.append(dict(id=node["id"],title=node["title"],topic=topic["title"],
                                inherited_train_link=node["id"] in inherited))
        return (dict(job_id=job_id,revision=graph["revision"],trained_run=run,checkpoint_sha256=sha,
                     step=int(match.group(4)),direct_schemes=[x["scheme"] for x in links if matches(x)],
                     available_schemes=schemes),matches)

    @staticmethod
    def _membership_new_scheme(plan,graph,request):
        if set(request)!={"topic_title","scheme_title"} or any(
                not isinstance(v,str) or not v.strip() or v!=v.strip() or len(v)>120 for v in request.values()):
            fail("a new scheme requires exact topic_title and scheme_title")
        v=int(re.fullmatch(r"b1k2026__v0__v0([0-4])__train\d+",plan["trained_run"]).group(1))
        root=json.dumps(["version",f"V0.{v}"],separators=(",",":"))
        topic_title,scheme_title=request["topic_title"],request["scheme_title"]
        def make(kind,parent,title):
            seed=digest([BENCHMARK,kind,parent,title])[:24]
            return dict(id="rg-"+seed,kind=kind,parent=parent,scope=BENCHMARK,
                        title=title,note="",color=None,status="已有结果",conclusion="")
        nodes=list(graph["items"])
        def get_or_create(kind,parent,title):
            found=[n for n in nodes if n["kind"]==kind and n["scope"]==BENCHMARK and
                   n["title"]==title and n["parent"]==parent]
            if len(found)>1:fail("ambiguous research topic/scheme")
            if found:return found[0]
            n=make(kind,parent,title)
            if any(x["id"]==n["id"] for x in nodes):fail("research node identity collision")
            nodes.append(n)
            return n
        topic=get_or_create("topic",root,topic_title)
        scheme=get_or_create("scheme",topic["id"],scheme_title)
        return (dict(id=scheme["id"],title=scheme["title"],topic=topic["title"],
                     inherited_train_link=False),nodes[len(graph["items"]):])

    async def research_membership(self,row,job_id,parameters=None,preview=True,preview_sha256=None):
        graph=await self.workbench._request("/api/research-graph")
        plan,matches=self._membership_plan(row,job_id,graph)
        if parameters is None:
            return plan
        if set(parameters)!={"research_membership","checkpoint_sha256"} or parameters["checkpoint_sha256"]!=plan["checkpoint_sha256"]:
            fail("exact research_membership scheme and checkpoint_sha256 required")
        request=parameters["research_membership"]
        additions=[]
        if isinstance(request,dict):
            selected,additions=self._membership_new_scheme(plan,graph,request)
        else:
            selected=next((x for x in plan["available_schemes"] if x["id"]==request),None)
            if selected is None:
                fail("scheme does not belong to the evaluation's original model version")
        token=digest(dict(plan=plan,selected=selected,additions=additions))
        if preview:
            return dict(ok=True,status="preview",preview_sha256=token,scheme=selected,new_nodes=additions,**plan)
        if token!=preview_sha256:
            fail("research membership changed; obtain fresh preview","preview_mismatch")
        if plan["direct_schemes"]==[selected["id"]]:
            return dict(ok=True,status="unchanged",scheme=selected,**plan)
        def payload():
            return {**graph,"items":graph["items"]+additions,"links":[x for x in graph["links"] if not matches(x)]+[
                dict(scope=BENCHMARK,record=json.dumps(["eval",BENCHMARK,"b1k2026/"+job_id],separators=(",",":")),
                     scheme=selected["id"])]}
        try:
            async with httpx.AsyncClient(base_url=self.workbench.base_url,timeout=20,
                    trust_env=False,follow_redirects=False) as client:
                response=await client.post("/api/research-graph",json=payload())
                value=response.json()
        except (httpx.HTTPError,ValueError):
            fail("research membership save unconfirmed; read membership before retrying","submission_unknown")
        if response.status_code==409:
            fail("research graph revision changed; take a fresh preview","preview_mismatch")
        if response.status_code!=200 or not isinstance(value,dict) or value.get("error"):
            fail("workbench rejected research membership")
        after,_=self._membership_plan(row,job_id,value)
        if after["direct_schemes"]!=[selected["id"]]:
            fail("research membership not confirmed","submission_unknown")
        return dict(ok=True,status="complete",scheme=selected,**after)

    async def artifact(self, kind, job_id, artifact, field=None, offset=0, limit=50):
        if kind=="benchmark" and artifact=="task40_paired_door_summary":
            from workbench.artifacts.paired_door_trace_summary import FIXED_JOB, SummaryUnavailable, read_paired_door_summary
            if job_id!=FIXED_JOB or field is not None or offset!=0:
                fail("fixed benchmark summary accepts just the exact job ID")
            detail=await self.jobs.detail(kind,job_id)
            try:
                value=await asyncio.to_thread(read_paired_door_summary,self.root,detail["job"])
            except SummaryUnavailable as exc:
                fail("fixed benchmark summary unavailable at "+exc.stage,"artifact_unavailable")
            except (OSError,ValueError,KeyError,ImportError):
                fail("fixed benchmark trace or dependency unavailable or unverified","artifact_unavailable")
            return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=True,value=value)
        row = await self.jobs._find(kind,job_id)
        if kind=="evaluation" and artifact=="research_membership":
            plan=await self.research_membership(row,job_id)
            return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=True,
                        **bounded(plan,offset,limit,field))
        if kind == "training":
            allowed = {"configuration","metrics","checkpoints","validation","validation_jobs","grouped_offline_job","log_tail","train.log","sampling",
                       "analysis_report","checkpoint_index","job","epoch_progress"}
            if artifact not in allowed:
                fail("unsupported training artifact")
            data = await self.workbench._request("/api/training/detail",params={
                "benchmark":BENCHMARK,"device":"a100","run":row.get("run") or job_id})
            if artifact == 'grouped_offline_job':
                if (offset != 0 or not isinstance(field,str)
                        or not re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{8}',field)):
                    fail('exact registered grouped diagnostic job ID required')
                run = row.get('run') or job_id
                matches = [v for v in (data.get('grouped_offline_jobs') or [])
                           if isinstance(v,dict) and v.get('id') == field]
                if len(matches) != 1:
                    fail('registered grouped diagnostic job unavailable or ambiguous','artifact_unavailable')
                selected=matches[0]; config=selected.get('config') or {}
                if (selected.get('kind') != 'b1k2026_grouped_remote' or config.get('run_id') != run
                        or config.get('kind') != 'b1k2026_grouped_remote'
                        or not all(isinstance(config.get(k),str) and re.fullmatch(r'[a-f0-9]{64}',config[k])
                                   for k in ('checkpoint_sha256','input_manifest_sha256'))):
                    fail('remote job identity mismatch','artifact_unavailable')
                from benchmarks.b1k2026.training.validation_workbench import safe_grouped_job
                value=safe_grouped_job(selected)
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=True,value=value)
            source_artifact = "log_tail" if artifact=="train.log" else artifact
            value = data.get(source_artifact)
            if source_artifact=="log_tail" and not value and isinstance(data.get("log"),str):
                value=data["log"][-12000:]
        elif kind == "benchmark":
            if artifact == "frame0_prefix_trace":
                detail=await self.jobs.detail(kind,job_id)
                job=detail["job"]
                def read_prefix():
                    from benchmarks.b1k2026.simulation.restore_probe import prefix_reference_limit
                    from workbench.mcp.job_control import BENCHMARK_ID, FRAME0_PREFIX
                    if (not BENCHMARK_ID.fullmatch(job_id) or job.get("id")!=job_id
                            or job.get("state") not in ("complete","completed")
                            or job.get("config",{}).get("mode")!=FRAME0_PREFIX):
                        raise ValueError("completed registered frame-zero prefix job required")
                    count=prefix_reference_limit(job["config"].get("max_actions"))
                    root=(self.root/"outputs"/"benchmarks"/"web"/job_id)
                    if root.is_symlink() or root.resolve(strict=True)!=Path(job["output"]).resolve(strict=True) or not root.resolve().is_relative_to(self.root.resolve()):
                        raise ValueError("prefix output identity differs")
                    matches=[r.get("data") for r in job.get("reports",[]) if isinstance(r,dict)
                             and isinstance(r.get("data"),dict) and r["data"].get("diagnostic_mode")==FRAME0_PREFIX]
                    if len(matches)!=1:raise ValueError("exact prefix terminal report unavailable")
                    parent=matches[0]
                    path=root/"restore.native_frame0_prefix_replay.json"
                    if (parent.get("prefix_complete") is not True or parent.get("native_returncodes",{}).get(FRAME0_PREFIX)!=0
                            or path.is_symlink() or not path.is_file() or path.stat().st_size>16*1024*1024):
                        raise ValueError("completed prefix child evidence unavailable")
                    raw=path.read_bytes()
                    if hashlib.sha256(raw).hexdigest()!=parent.get("prefix_child_sha256"):
                        raise ValueError("prefix child bytes changed")
                    child=json.loads(raw)
                    rows=child.get("prefix_rows")
                    if (child.get("mode")!=FRAME0_PREFIX or child.get("prefix_complete") is not True
                            or child.get("prefix_reference_sha256")!=parent.get("prefix_reference_sha256")
                            or not isinstance(parent.get("full_source_action_sha256"),str)
                            or not re.fullmatch(r"[a-f0-9]{64}",parent["full_source_action_sha256"])
                            or child.get("full_source_action_sha256")!=parent.get("full_source_action_sha256")
                            or child.get("replayed_actions")!=count or not isinstance(rows,list)
                            or [r.get("tick") for r in rows]!=list(range(count+1))):
                        raise ValueError("prefix child identity/ticks differ")
                    return dict(rows=rows,summary=child["prefix_summary"],physics_readback=child["prefix_physics_readback"])
                try:value=await asyncio.to_thread(read_prefix)
                except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
                    fail(str(exc),"artifact_unavailable")
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=True,
                            **bounded(value,offset,limit,field or "rows"))
            if artifact == "task40_load_trace":
                from benchmarks.b1k2026.simulation.task40_load_gateway import trace_page
                try:
                    page=await asyncio.to_thread(trace_page,self.root,job_id,offset,limit,unit=field)
                except (ValueError,OSError,TypeError) as exc:
                    fail(str(exc),"artifact_unavailable")
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,**page)
            if artifact == "door_demo":
                from benchmarks.b1k2026.evaluation.stage_bundle import load_capture, catalog_root
                from benchmarks.b1k2026.stages.registry import StageRegistry
                from benchmarks.b1k2026.evaluation.task40_predicates import OBJECTS
                registry = StageRegistry.load(catalog_root(self.root)/"task040.json")
                resolved = await asyncio.to_thread(load_capture,self.root,registry,job_id,verify_files=False)
                result = []
                for oid, entry in resolved["bundle"]["entries"].items():
                    path = resolved["root"]/entry["capture_filename"]
                    def read_door():
                        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry["state_sha256"]:
                            fail("capture bytes changed")
                        scene=json.loads(path.read_text())
                        state=scene["state"]
                        obj=state.get("registry",state)["object_registry"][OBJECTS["microwave"]]
                        return obj.get("joint_pos")
                    result.append(dict(occurrence=oid,stage=entry["source"]["stage_id"],
                        start=entry["source"]["start_action_index"],end=entry["source"]["end_action_index_exclusive"],
                        truth=entry["truth"],joint_pos=await asyncio.to_thread(read_door)))
                value=dict(source_episode_id=resolved["bundle"]["source_episode_id"],boundaries=result)
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=True,**bounded(value,offset,limit,field))
            data = await self.jobs.detail(kind,job_id)
            if artifact not in ("reports","log_tail","source_digest","output"):
                fail("unsupported benchmark artifact")
            value = data["job"].get(artifact)
        elif kind == "evaluation":
            if artifact == "episode_notes":
                value = await read_notes(self.workbench, job_id, row)
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=True,**bounded(value,offset,limit,field))
            from workbench.artifacts.episodes import navigation_observation_job, navigation_observation_records
            observation = navigation_observation_job(row)
            from workbench.experiments.evaluation_ledger import is_base_pose_diagnostic
            base_pose=is_base_pose_diagnostic(row)
            if artifact=="stage_chunk_receipts" or (artifact=="episodes" and row.get("stage_chunk_ack") is True):
                value=row.get("stage_chunk_receipts") if row.get("stage_chunk_ack") is True else None
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,
                            available=isinstance(value,list) and any(isinstance(r.get('stage_chunk_receipt'),dict) for r in value),research_denominator_eligible=False,
                            **bounded(value,offset,limit,field))
            if artifact=='stage_base_pose' or (base_pose and artifact=='episodes'):
                records=row.get('stage_base_pose_records') if base_pose else None
                if isinstance(records,list):
                    from benchmarks.b1k2026.evaluation.stage_artifacts import base_pose_record_summary
                    records=[base_pose_record_summary(r) for r in records]
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=isinstance(records,list),
                    research_denominator_eligible=False,**bounded(records,offset,limit,field))
            if artifact == "navigation_observation" or (observation and artifact == "episodes"):
                try:
                    records = navigation_observation_records(row)
                except ValueError as exc:
                    fail(str(exc),"artifact_unavailable")
                from workbench.artifacts.episodes import CONTINUOUS_BOUNDARY_PROTOCOL
                if row.get("continuous_boundary_protocol") == CONTINUOUS_BOUNDARY_PROTOCOL:
                    value=[dict(unit_id=r["unit_id"],episode_key="native:"+r["unit_id"],seed=r.get("seed"),
                               attempt=r.get("attempt"),valid=r["valid"],steps=r.get("steps"),
                               source_episode_id=r["source_episode_id"],video_ref=r.get("video_ref"),
                               legacy_shadow=r.get("legacy_shadow"),stages=r.get("stages"),
                               continuous_boundary_observation=r.get("continuous_boundary_observation"))
                           for r in records or []]
                    return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=bool(value),
                        job_state=row.get("state"),research_denominator_eligible=False,
                        continuous_boundary_protocol=CONTINUOUS_BOUNDARY_PROTOCOL,
                        continuous_boundary=row.get("continuous_boundary") or (row.get("stage_summary") or {}).get("continuous_boundary"),
                        legacy_shadow=row.get("legacy_shadow") or (row.get("stage_summary") or {}).get("legacy_shadow"),
                        **bounded(value,offset,limit,field))
                from benchmarks.b1k2026.evaluation.stage_runner import REAL_NAV_ANCHOR
                from benchmarks.b1k2026.evaluation.stage_artifacts import real_anchor_record_summary
                value=[dict(unit_id=r["unit_id"],episode_key="native:"+r["unit_id"],seed=r.get("seed"),
                           attempt=r.get("attempt"),valid=r["valid"],steps=r.get("steps"),
                           source_episode_id=r["source_episode_id"],video_ref=r.get("video_ref"),
                           invalid_reason=r.get("invalid_reason"),legacy_shadow=r.get("legacy_shadow"),
                           legacy_stages=r["stages"],navigation_observation=real_anchor_record_summary(r) if r.get("navigation_observation_mode")==REAL_NAV_ANCHOR else r["navigation_observation"])
                       for r in records or []]
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,available=bool(value),
                            job_state=row.get("state"),research_denominator_eligible=False,
                            **bounded(value,offset,limit,field))
            if artifact == "stage_gripper_intervention":
                records = row.get("stage_records")
                value = ([dict(unit_id=r.get("unit_id"),seed=r.get("seed"),
                              valid=r.get("valid"),steps=r.get("steps"),
                              config=r["stage_gripper_intervention"],
                              receipts=r.get("stage_gripper_intervention_receipts",[]))
                         for r in records if isinstance(r,dict) and r.get("stage_gripper_intervention")]
                         if isinstance(records,list) else None)
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,
                            available=bool(value),**bounded(value,offset,limit,field))
            if artifact == "invalid_reasons":
                try:
                    records = navigation_observation_records(row) if observation else row.get('stage_base_pose_records') if base_pose else row.get("stage_records")
                except ValueError as exc:
                    fail(str(exc),"artifact_unavailable")
                if base_pose and isinstance(records,list):
                    from benchmarks.b1k2026.evaluation.stage_artifacts import base_pose_record_summary
                    records=[base_pose_record_summary(r) for r in records]
                value = [{k: record[k] for k in ("unit_id","seed","steps","state_ref","invalid_reason","raw_evidence","invalid_reason_truncated")
                          if k in record} for record in records
                         if isinstance(record,dict) and record.get("valid") is False] if isinstance(records,list) else None
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,
                            available=value is not None,**bounded(value,offset,limit,field))
            if artifact == "log_pages":
                from workbench.mcp.evaluation_logs import read_evaluation_log_page
                try:
                    page = await asyncio.to_thread(read_evaluation_log_page,
                        self.root,row,job_id,field,offset,limit)
                except ValueError as exc:
                    fail(str(exc))
                except OSError:
                    fail("registered evaluation log unavailable","artifact_unavailable")
                return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,
                            available=page is not None,**(page or {}))
            if artifact in ("episodes","job","log_tail"):
                value = (await self.jobs.detail(kind,job_id))["job"]
                if artifact in ("episodes","log_tail"):
                    value = value.get(artifact)
            elif artifact in ("results.json","job.json","episodes.jsonl"):
                run = _evaluation_reference(row)
                async with httpx.AsyncClient(base_url=self.workbench.base_url,
                        timeout=20,trust_env=False,follow_redirects=False) as client:
                    async with client.stream("GET","/api/launch/artifact",params={"run":run,"path":artifact}) as response:
                        if response.status_code != 200:
                            fail("registered evaluation artifact unavailable","artifact_unavailable")
                        body = bytearray()
                        async for chunk in response.aiter_bytes():
                            body.extend(chunk)
                            if len(body)>4_000_000:
                                fail("artifact too large; use paged native detail","artifact_too_large")
                if artifact.endswith(".json"):
                    value = json.loads(body)
                else:
                    value = [json.loads(line) for line in body.splitlines() if line.strip()]
            else:
                fail("unsupported evaluation artifact")
        else:
            fail("unsupported artifact kind")
        return dict(ok=True,kind=kind,job_id=job_id,artifact=artifact,
                    available=value is not None,**bounded(value,offset,limit,field))

    async def control(self, kind, job_id, operation, parameters, preview, preview_sha256):
        if not isinstance(parameters,dict) or type(preview) is not bool:
            fail("invalid control parameters")
        if operation == "append" and ("research_line_memory" in parameters
                                        or isinstance(job_id, str) and job_id.startswith("rg-")):
            from workbench.experiments.research_line_memory import change_payload, SCHEMA
            note = parameters.get("research_line_memory")
            if (kind != "benchmark" or set(parameters) != {"research_line_memory"}
                    or not isinstance(note, dict)
                    or set(note) != {"expected_revision", "expected_scope", "expected_kind", "memory"}):
                fail("research memory requires kind=benchmark and an exclusive research_line_memory payload")
            payload = change_payload(dict(line=job_id, **note))
            current = await self.workbench._request("/api/research-line-memory",
                                                    params={"line": job_id, "limit": 1})
            if (current.get("schema") != SCHEMA or (current.get("line") or {}).get("id") != job_id
                    or current.get("revision") != payload["expected_revision"]
                    or current["line"].get("scope") != payload["expected_scope"]
                    or current["line"].get("kind") != payload["expected_kind"]):
                fail("research line or revision changed; reload before saving", "preview_mismatch")
            key = hashlib.sha256(_json(payload)).hexdigest()
            if preview:
                return dict(ok=True, status="ready", line=current["line"],
                            revision=payload["expected_revision"], preview_sha256=key)
            if preview_sha256 != key:
                fail("research memory changed; use a fresh preview", "preview_mismatch")
            try:
                async with httpx.AsyncClient(base_url=self.workbench.base_url,
                            timeout=self.workbench.timeout, trust_env=False, follow_redirects=False) as client:
                    reply = await client.post("/api/research-line-memory", params={"line": job_id}, json=payload)
                    value = reply.json()
            except (httpx.HTTPError, ValueError):
                fail("research memory save unconfirmed; read the line before retrying", "submission_unknown")
            if reply.status_code == 409:
                fail("research memory revision advanced; reload", "preview_mismatch")
            if (reply.status_code != 200 or not isinstance(value,dict) or value.get("schema") != SCHEMA
                    or (value.get("line") or {}).get("id") != job_id
                    or value.get("revision") not in (payload["expected_revision"], payload["expected_revision"]+1)
                    or not isinstance(value.get("current"),dict)
                    or any(value["current"].get(k) != v for k,v in payload["memory"].items())):
                fail("research memory save not verified", "submission_unknown")
            return dict(ok=True, status="complete", line=value["line"], revision=value["revision"])
        if kind == "evaluation" and (operation == "delete" or
                (operation == "cancel" and parameters.get("delete_result") is True)):
            allowed = {"checkpoint_sha256", "reason"} | ({"delete_result"} if operation == "cancel" else set())
            if set(parameters) != allowed:
                fail("delete requires exact checkpoint_sha256 and reason")
            sha = parameters["checkpoint_sha256"]
            reason = parameters["reason"]
            if (not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                    or not isinstance(reason, str) or not reason.strip() or len(reason) > 300
                    or not re.fullmatch(r"[a-f0-9]{12}", job_id)):
                fail("exact native evaluation id, checkpoint hash and concise reason required")
            inventory = await self.jobs._rows("evaluation")
            rows = [r for r in inventory if _identity("evaluation", r) == job_id]
            if not rows:
                fail("evaluation missing; inspect inventory", "job_not_unique")
            terminal = {"complete", "completed", "failed", "interrupted", "paused", "stopped", "cancelled"}
            refs = set()
            for row in rows:
                actual = row.get("checkpoint_sha256") or (row.get("policy_identity") or {}).get("checkpoint_sha256")
                if actual != sha or row.get("state") not in terminal or row.get("active") is True:
                    fail("evaluation identity/state changed or still active")
                refs.add(_evaluation_reference(row))
            if len(refs) != 1:
                fail("ambiguous evaluation directory", "job_not_unique")
            ref = refs.pop()
            for other in inventory:
                if _identity("evaluation", other) == job_id:
                    continue
                try:
                    other_ref = _evaluation_reference(other)
                except WorkbenchError:
                    continue
                if other_ref == ref:
                    fail("another evaluation identity shares this directory; reconcile first")
            payload = dict(benchmark=BENCHMARK, device="local", run=ref)
            async def post_delete(config):
                # Fixed route only; the generic lifecycle dispatcher intentionally
                # excludes deletion. Preserve native preview and receipt checks.
                try:
                    async with httpx.AsyncClient(base_url=self.workbench.base_url,
                            timeout=120.0, trust_env=False, follow_redirects=False) as client:
                        response = await client.post("/api/launch/delete", json=config)
                    value = response.json()
                except (httpx.HTTPError, ValueError) as exc:
                    fail("native deletion response unavailable; inspect inventory",
                         "workbench_unreachable" if config.get("preview") else "submission_unknown")
                if response.status_code not in (200, 202) or not isinstance(value, dict) or value.get("error"):
                    fail(str(value.get("error") if isinstance(value, dict) else "native deletion rejected")
                         or "native deletion rejected",
                         "submission_unknown" if response.status_code >= 500 and not config.get("preview") else "native_rejected")
                return value
            native = await post_delete(dict(payload, preview=True))
            expected = native.get("expected_output")
            cleanup = native.get("expected_cleanup_digest")
            if (native.get("state") != "preview" or native.get("run") != ref
                    or expected != str(Path("/nvme3/projects/memory_vla") / ref)
                    or not isinstance(cleanup, str) or not re.fullmatch(r"[a-f0-9]{64}", cleanup)):
                fail("native deletion preview identity mismatch")
            token = digest(dict(job_id=job_id, checkpoint_sha256=sha, reason=reason, native_preview=native))
            if preview:
                return dict(ok=True, status="preview", kind=kind, operation="delete", job_id=job_id,
                            preview_sha256=token, checkpoint_sha256=sha, reason=reason,
                            native_preview=native)
            if preview_sha256 != token:
                fail("obtain fresh matching deletion preview", "preview_mismatch")
            receipt = await post_delete(dict(payload, confirm=True,
                       expected_output=expected, expected_cleanup_digest=cleanup))
            if receipt.get("state") != "deleted" or receipt.get("run") != ref:
                fail("deletion receipt unconfirmed; inspect native inventory", "submission_unknown")
            return dict(ok=True, status="deleted", kind=kind, operation="delete", job_id=job_id,
                        checkpoint_sha256=sha, native_receipt=receipt)
        if operation == "resume" and kind == "training":
            request={"operation":"resume","run_id":job_id,**parameters}
            if set(parameters)-{"reason","discard_unsaved_steps","hardware_resume"}:
                fail("unsupported resume parameters")
            return (await self.jobs.preview(kind,request) if preview else
                    await self.jobs.start(kind,request,preview_sha256))
        if kind == "evaluation" and operation == "cancel" and set(parameters) == {"step"}:
            step = parameters["step"]
            if not re.fullmatch(r"[a-f0-9]{24}", job_id) or type(step) is not int or step <= 0:
                fail("exact queue plan id and positive step required")
            state = await self.workbench._request("/api/training/auto-evaluation")
            plan = next((p for p in state.get("plans", []) if p.get("id") == job_id), None)
            item = (plan or {}).get("items", {}).get(str(step), {})
            if not item or item.get("pipeline_id") or item.get("state") not in ("waiting_checkpoint", "waiting_resources", "waiting_previous_evaluation", "review"):
                fail("only unsubmitted queue items can be cancelled")
            payload = dict(plan_id=job_id, step=step)
            sha = digest(dict(payload=payload, state=item.get("state")))
            if preview:
                return dict(ok=True, status="preview", kind=kind, job_id=job_id, operation=operation, preview_sha256=sha, item=item)
            if preview_sha256 != sha:
                fail("queue state changed; obtain fresh preview", "preview_mismatch")
            receipt = await self.jobs._post("training", "auto-evaluation/cancel", payload)
            return dict(ok=True, status="submitted", kind=kind, job_id=job_id, operation=operation, native_receipt=receipt)
        row=await self.jobs._find(kind,job_id)
        if kind=="evaluation" and operation=="append" and "research_membership" in parameters:
            return await self.research_membership(row,job_id,parameters,preview,preview_sha256)
        if kind=="evaluation" and operation=="append" and set(parameters)=={"episode_notes"}:
            return await append_notes(self.workbench,job_id,row,parameters["episode_notes"],preview,preview_sha256)
        state=str(row.get("state") or row.get("status"))
        if kind=="training" and operation in ("cancel","stop_at"):
            payload={"benchmark":BENCHMARK,"device":"a100","run":row.get("run") or job_id}
            if operation=="cancel":
                if parameters or row.get("worker_alive") or state not in ("queued","waiting_for_gpus"):
                    fail("only a waiting training can be cancelled")
                action="cancel"
            else:
                step=parameters.get("step")
                if set(parameters)!={"step"} or type(step) is not int or step<=int(row.get("step") or 0) or step>int(row.get("max_steps") or 0):
                    fail("choose a future stop step within the training budget")
                if state not in ("running","starting") or row.get("worker_alive") is not True:
                    fail("only a live training can schedule a stop")
                payload["step"]=step
                action="stop"
            if preview:
                return dict(ok=True,status="preview",job_id=job_id,operation=operation,
                            preview_sha256=digest(payload),native_request=payload)
            if preview_sha256 and preview_sha256!=digest(payload):
                fail("control preview mismatch")
            receipt=await self.jobs._post(kind,action,payload)
        elif kind=="training" and operation=="additional_training":
            allowed={"additional_steps","learning_rate","scheduler","warmup_ratio","notes",
                     "gpus","microbatch","gradient_accumulation_steps","effective_batch",
                     "checkpoint_interval","checkpoint_steps"}
            if set(parameters)-allowed:
                fail("unsupported additional training parameters")
            detail=(await self.jobs.detail(kind,job_id))["job"]
            affordance=detail.get("additional_training") or {}
            if not affordance.get("available") or not affordance.get("checkpoint"):
                fail("native additional training is unavailable")
            payload=dict(parameters,run=row.get("run") or job_id,device="a100",benchmark=BENCHMARK,
                         mode="additional",expected_checkpoint=affordance["checkpoint"],preview=True)
            native=await self.jobs._post(kind,"resume",payload)
            plan=native.get("configuration") or {}
            identity={k:plan.get(k) for k in ("recipe_sha256","adapter_source_sha256","continuation","optimizer_steps","run_id")}
            if not identity["recipe_sha256"] or not identity["continuation"]:
                fail("additional training preview lacks parent identity")
            sha=digest({"payload":payload,"identity":identity})
            if preview:
                return dict(ok=True,status="preview",job_id=job_id,operation=operation,
                            preview_sha256=sha,native_preview=native)
            if preview_sha256!=sha:
                fail("obtain a matching additional training preview","preview_mismatch")
            receipt=await self.jobs._post(kind,"resume",dict(payload,preview=False))
        elif kind=="evaluation" and operation in ("resume","append"):
            allowed={"additional_episodes","policy_host","policy_port","policy_endpoints"}
            if set(parameters)-allowed:
                fail("unsupported evaluation continuation parameters")
            count=parameters.get("additional_episodes")
            if (operation=="append" and (type(count) is not int or not 1<=count<=100)
                    or operation=="resume" and "additional_episodes" in parameters):
                fail("append requires 1..100 additional episodes; resume retains original budget")
            payload=dict(parameters,benchmark=BENCHMARK,device="local",resume_from=_evaluation_reference(row))
            native=await self.jobs._post(kind,"preview",payload)
            plan=native.get("plan") or native
            identity={k:plan.get(k) for k in ("checkpoint_sha256","source_revision","resume_expected_digest",
                                             "resume_job_id","additional_episodes","recorded_episodes")}
            if not identity["resume_expected_digest"]:
                fail("native continuation preview lacks original plan identity")
            sha=digest({"payload":payload,"identity":identity})
            if preview:
                return dict(ok=True,status="preview",job_id=job_id,operation=operation,
                            preview_sha256=sha,native_preview=native)
            if preview_sha256!=sha:
                fail("obtain a matching evaluation continuation preview","preview_mismatch")
            receipt=await self.jobs._post(kind,"start",payload)
        else:
            fail("unsupported operation; use native start/stop for other jobs")
        return dict(ok=True,status="submitted",kind=kind,job_id=job_id,operation=operation,
                    native_receipt=receipt,note="Verify actual job state after submission.")

    def run_tests(self, suite="mcp"):
        if suite not in TESTS:
            fail("choose a registered CPU suite: "+", ".join(TESTS))
        start_head=_git_head(self.root)
        results=[]
        for pattern in TESTS[suite]:
            argv=[sys.executable,"-m","unittest","discover","-s","tests","-p",pattern,"-v"]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
            # Known test modules only, never caller commands or arbitrary paths.
            with tempfile.TemporaryFile() as log:
                proc=subprocess.Popen(argv,cwd=self.root,env=env,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                timed_out=False
                try:
                    code=proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    timed_out=True
                    try:
                        os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    code=proc.wait(timeout=5)
                length=log.tell()
                log.seek(max(0,length-12000))
                tail=log.read().decode("utf-8","replace")
            # unittest discovery with zero matches exits successfully; do not
            # report that as a real test pass.
            matches=re.findall(r"Ran (\d+) tests? in ",tail)
            count=int(matches[-1]) if matches else 0
            results.append(dict(test=pattern,exit_code=code,passed=code==0 and count>0 and not timed_out,
                                tests=count,timed_out=timed_out,log_tail=tail))
        end_head=_git_head(self.root)
        stable=start_head==end_head
        ok=all(r["passed"] for r in results) and stable
        return dict(ok=ok,status="passed" if ok else "source_changed" if not stable else "failed",
                    suite=suite,results=results,source_head=start_head,source_head_after=end_head)
