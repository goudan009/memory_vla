"""Bounded per-worker evidence. Never calls the simulator, webhook or job controls."""
import json
import math
import os
from pathlib import Path
import re
import signal
import tempfile
import threading

SCHEMA = "b1k-evaluation-anomaly-v1"
RULES = {"wb_slow_tick", "wb_false_trigger_high", "wb_dominant_pair", "step_slow"}
DEFAULTS = dict(mean_elapsed_ms=20., geometry_query_ms=15., early_rate=.80,
                pair_rate=.70, native_step_ms=450.)
ALERT_FILE = "runtime_alerts.jsonl"


def thresholds():
    """B1K_WB_ALERT_<UPPERCASE KEY> overrides; read once, never per step."""
    values = {k:float(os.getenv("B1K_WB_ALERT_"+k.upper(), v)) for k,v in DEFAULTS.items()}
    if any(not math.isfinite(v) or v < 0 or (k.endswith("_rate") and v > 1)
           for k,v in values.items()):
        raise ValueError("invalid whole-body watchdog threshold")
    return values


def read_alerts(path):
    """One output per native worker, at most four rules. Ignore partial lines."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            return
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") or len(line) > 16384:
                    continue
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if (isinstance(record,dict) and record.get("schema")==SCHEMA
                        and isinstance(record.get("rule"),str) and record["rule"] in RULES):
                    yield record
    except OSError:
        return


def atomic_partial(target, value):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".partial-", delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(json.dumps(value,allow_nan=False).encode())
            tmp.flush()
            os.replace(name, target)
        finally:
            Path(name).unlink(missing_ok=True)


def stop_guard():
    """Graceful SIGTERM should unwind the same partial-receipt path as SIGINT.
    Respect an application's existing handlers, including SIG_IGN.
    """
    if (threading.current_thread() is not threading.main_thread()
            or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL):
        return lambda:None
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    return lambda:signal.signal(signal.SIGTERM, signal.SIG_DFL)


class RuntimeWatchdog:
    def __init__(self, output, unit):
        output = Path(output)
        multi = re.fullmatch(r"env[0-9]+", output.name) is not None
        owner = output.parent if multi else output
        try:
            self.job = json.loads((owner/"job.json").read_text())["job_id"]
        except (OSError, KeyError, ValueError, TypeError):
            self.job = None  # standalone CPU runs: never invent a registered job id
        self.env = output.name if multi else "single"
        self.unit = unit
        self.path = output/ALERT_FILE
        self.seen = {r["rule"] for r in read_alerts(self.path)
                     if r.get("job_id")==self.job and r.get("env")==self.env}
        self.limits = thresholds()
        self.window_end = 0.
        self.previous_ms = None

    def emit(self, rule, tick, metrics):
        if rule in self.seen:
            return
        row = dict(schema=SCHEMA, job_id=self.job, env=self.env,
                   unit=self.unit, rule=rule, tick=tick, metrics=metrics)
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        try:
            with self.path.open("a",encoding="utf-8") as stream:
                stream.write(line+"\n")
        except OSError as exc:
            # Alerting is observational, never an implicit fail-fast mode.
            print("B1K_RUNTIME_ALERT_FILE_UNAVAILABLE", type(exc).__name__, flush=True)
        self.seen.add(rule)
        print("B1K_RUNTIME_ALERT "+line, flush=True)

    def native_window(self, tick, cumulative_seconds):
        # Called for completed disjoint 128-step windows, not cumulative means.
        ms = (cumulative_seconds-self.window_end)*1000/128
        threshold = self.limits["native_step_ms"]
        if self.previous_ms is not None and min(ms,self.previous_ms) > threshold:
            self.emit("step_slow",tick,dict(native_step_ms=ms, previous_window_ms=self.previous_ms,
                                           threshold_ms=threshold, window_ticks=128))
        self.previous_ms, self.window_end = ms, cumulative_seconds

    def checkpoint(self, stats):
        tick = stats["total_ticks"]
        if not tick:
            return
        pairs = dict(sorted(stats["top_triggered_pairs"].items(),key=lambda x:-x[1])[:3])
        metrics = dict(mean_elapsed_ms=stats["mean_elapsed_ms"],geometry_query_ms=stats["geometry_query_ms"],
                       intervention_rate=stats["intervened_ticks"]/tick,top_triggered_pairs=pairs)
        if (metrics["mean_elapsed_ms"] > self.limits["mean_elapsed_ms"] or
                metrics["geometry_query_ms"] > self.limits["geometry_query_ms"]):
            self.emit("wb_slow_tick",tick,metrics)
        if tick == 300:
            if metrics["intervention_rate"] > self.limits["early_rate"]:
                self.emit("wb_false_trigger_high",tick,metrics)
            if pairs and max(pairs.values())/tick > self.limits["pair_rate"]:
                self.emit("wb_dominant_pair",tick,dict(metrics,dominant_pair_rate=max(pairs.values())/tick))
