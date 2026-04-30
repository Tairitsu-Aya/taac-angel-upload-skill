#!/usr/bin/env python3
"""Submit a TAAC2026 training bundle to Angel.

Default mode is dry-run verification. Any external effect requires
--acknowledge-external-effects.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
import zipfile
from pathlib import Path
from typing import Any

import requests


BASE = "https://taiji.algo.qq.com"
BUCKET = "hunyuan-external-1258344706"
REGION = "ap-guangzhou"
HOST = f"{BUCKET}.cos.{REGION}.myqcloud.com"
FILES = [
    "run.sh",
    "dataset.py",
    "model.py",
    "ns_groups.json",
    "train.py",
    "trainer.py",
    "utils.py",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True, help="TAAC repo/worktree root")
    p.add_argument("--experiment", required=True, help="registered experiment name")
    p.add_argument("--task-name", required=True, help="Angel task name")
    p.add_argument("--description", required=True, help="Angel task description")
    p.add_argument("--start", action="store_true", help="start training after creating task")
    p.add_argument("--watch", action="store_true", help="append returned instance id to secrets/instances.txt")
    p.add_argument(
        "--acknowledge-external-effects",
        action="store_true",
        help="required to upload files, create tasks, or start training",
    )
    p.add_argument("--skip-package", action="store_true", help="use existing dist zip")
    return p.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing required file: {path}")


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def make_session(repo: Path) -> requests.Session:
    token_path = repo / "secrets" / "taiji_token"
    user_path = repo / "secrets" / "algo_user"
    require_file(token_path)
    require_file(user_path)

    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json, text/plain, */*",
        "Referer": BASE + "/training",
    })
    s.cookies.set("taiji-algo-token", token_path.read_text().strip(), domain="taiji.algo.qq.com")
    s.cookies.set("algo-user", user_path.read_text().strip(), domain="taiji.algo.qq.com")
    return s


def api_get(s: requests.Session, path: str, params: dict[str, Any] | None = None) -> Any:
    r = s.get(BASE + path, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def api_post(s: requests.Session, path: str, body: dict[str, Any] | None = None) -> Any:
    r = s.post(BASE + path, json=body or {}, timeout=60)
    r.raise_for_status()
    obj = r.json()
    code = obj.get("error", {}).get("code")
    if code not in (None, "SUCCESS"):
        raise RuntimeError(f"POST {path} failed: {obj}")
    return obj


def verify_zip(zip_path: Path) -> dict[str, int]:
    require_file(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        missing = [name for name in FILES if name not in names]
        if missing:
            raise SystemExit(f"{zip_path} is missing files: {missing}")
        run_sh = zf.read("run.sh")
    stats = {"run_sh_cr": run_sh.count(b"\r"), "run_sh_lf": run_sh.count(b"\n")}
    if stats["run_sh_cr"]:
        raise SystemExit(f"run.sh must be LF-only; got CR count {stats['run_sh_cr']}")
    return stats


def cos_auth(method: str, key: str, sts: dict[str, Any]) -> str:
    now = int(time.time())
    end = now + 600
    sign_time = f"{now};{end}"
    uri = "/" + urllib.parse.quote(key, safe="/-_.~")
    headers = {"host": HOST, "x-cos-security-token": sts["Token"]}
    header_str = "&".join(
        urllib.parse.quote(k, safe="-_.~") + "=" + urllib.parse.quote(str(headers[k]).strip(), safe="-_.~")
        for k in sorted(headers)
    )
    signed_headers = ";".join(sorted(headers))
    http_string = "\n".join([method.lower(), uri, "", header_str, ""])
    string_to_sign = "\n".join(["sha1", sign_time, hashlib.sha1(http_string.encode()).hexdigest(), ""])
    sign_key = hmac.new(sts["key"].encode(), sign_time.encode(), hashlib.sha1).hexdigest()
    signature = hmac.new(sign_key.encode(), string_to_sign.encode(), hashlib.sha1).hexdigest()
    return (
        f"q-sign-algorithm=sha1&q-ak={sts['id']}&q-sign-time={sign_time}"
        f"&q-key-time={sign_time}&q-header-list={signed_headers}"
        f"&q-url-param-list=&q-signature={signature}"
    )


def cos_put(s: requests.Session, local_path: Path, key: str) -> None:
    sts = api_get(s, "/aide/api/evaluation_tasks/get_federation_token/")
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise SystemExit("curl/curl.exe is required for COS upload")
    url = f"https://{HOST}/" + urllib.parse.quote(key, safe="/-_.~")
    cmd = [
        curl,
        "-sS",
        "--fail-with-body",
        "--max-time",
        "120",
        "-X",
        "PUT",
        "-H",
        f"Host: {HOST}",
        "-H",
        f"x-cos-security-token: {sts['Token']}",
        "-H",
        f"Authorization: {cos_auth('PUT', key, sts)}",
        "-H",
        "Content-Type: application/octet-stream",
        "--data-binary",
        f"@{local_path}",
        url,
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"COS upload failed for {local_path.name}: rc={proc.returncode}, "
            f"stderr={proc.stderr[:500]}, stdout={proc.stdout[:500]}"
        )


def append_watch(repo: Path, instance_id: str) -> None:
    path = repo / "secrets" / "instances.txt"
    existing = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    lines = existing.splitlines()
    if instance_id not in [line.strip() for line in lines]:
        lines.append(instance_id)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    zip_path = repo / "dist" / f"{args.experiment}-train.zip"

    if not args.skip_package:
        run([sys.executable, "tools/package_angel.py", args.experiment], repo)

    stats = verify_zip(zip_path)
    print("verified", zip_path)
    print("run.sh", stats)

    if not args.acknowledge_external_effects:
        print("dry-run only: pass --acknowledge-external-effects to upload/create/start")
        return

    s = make_session(repo)
    algo_user = api_get(s, "/aide/api/app/algo_user/")["user"]
    quota = api_get(s, "/taskmanagement/api/v1/webtasks/external/queryBusinessResourceStat")["data"]
    print("quota", quota)
    if float(quota.get("userQuotaFree") or 0) < 1:
        raise SystemExit(f"no free GPU quota: {quota}")

    template = api_get(s, "/taskmanagement/api/v1/webtasks/external/template", {"label": ""})["data"]
    train_files: list[dict[str, Any]] = []
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(temp)
        verify_zip(zip_path)

        for filename in FILES:
            local_path = temp / filename
            key = f"2026_AMS_ALGO_Competition/{algo_user}/train/local--{uuid.uuid4().hex}/{filename}"
            cos_put(s, local_path, key)
            train_files.append({
                "name": filename,
                "path": key,
                "mtime": now_str,
                "size": local_path.stat().st_size,
            })
            print(f"uploaded {filename} {local_path.stat().st_size} bytes")

    body = {
        "id": None,
        "templateId": template["id"],
        "name": args.task_name,
        "description": args.description,
        "modelName": template.get("modelName") or "Baseline Model Name",
        "trainDataName": template.get("trainDataName") or "TencentGR-2026-S1",
        "hostGpuNum": 1,
        "trainFiles": train_files,
        "label": "",
    }
    created = api_post(s, "/taskmanagement/api/v1/webtasks/external/task", body)
    data = created["data"]
    print("created", json.dumps({k: data.get(k) for k in ["id", "taskId", "name"]}, ensure_ascii=False))

    result: dict[str, Any] = {
        "task_numeric_id": data["id"],
        "task_id": data["taskId"],
        "task_name": data["name"],
        "instance_id": None,
    }

    if args.start:
        task_id = urllib.parse.quote(data["taskId"], safe="")
        started = api_post(s, f"/taskmanagement/api/v1/webtasks/{task_id}/start", {})
        instance_id = (started.get("data") or {}).get("id")
        result["instance_id"] = instance_id
        print("started", json.dumps(started.get("data"), ensure_ascii=False))
        if args.watch and instance_id:
            append_watch(repo, instance_id)
            print("watching", instance_id)

    out = repo / "logs" / f"{args.experiment}-angel-submit-summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary", out)


if __name__ == "__main__":
    main()
