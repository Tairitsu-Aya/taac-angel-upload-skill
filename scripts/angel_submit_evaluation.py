#!/usr/bin/env python3
"""Submit a TAAC2026 infer bundle to Angel evaluation.

Default mode is dry-run verification. Any external effect requires
--acknowledge-external-effects.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import angel_submit_training as angel  # noqa: E402


EVAL_FILES = ["dataset.py", "model.py", "infer.py"]
TERMINAL_STATUSES = {"succeed", "failed", "stopped"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True, help="TAAC repo/worktree root")
    p.add_argument("--experiment", required=True, help="registered experiment name")
    selector = p.add_mutually_exclusive_group()
    selector.add_argument("--model-id", type=int, help="published Angel model id")
    selector.add_argument("--model-name", help="exact published Angel model name")
    selector.add_argument(
        "--model-search",
        help="model search string; must return exactly one candidate to submit",
    )
    p.add_argument("--eval-name", help="evaluation name; defaults to <model>_eval_<ms>")
    p.add_argument("--skip-package", action="store_true", help="use existing dist infer zip")
    p.add_argument("--poll-seconds", type=int, default=0, help="poll detail after creation")
    p.add_argument("--poll-interval", type=int, default=15, help="poll interval in seconds")
    p.add_argument(
        "--acknowledge-external-effects",
        action="store_true",
        help="required to upload files and create the evaluation",
    )
    return p.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"missing required file: {path}")


def run(cmd: list[str], cwd: Path) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def verify_infer_zip(zip_path: Path) -> list[dict[str, Any]]:
    require_file(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if any(Path(name).name != name for name in names):
            raise SystemExit(f"{zip_path} must contain only top-level files: {names}")
        missing = [name for name in EVAL_FILES if name not in names]
        extra = [name for name in names if name not in EVAL_FILES]
        if missing or extra:
            raise SystemExit(f"{zip_path} file mismatch: missing={missing}, extra={extra}")

        infer_src = zf.read("infer.py").decode("utf-8-sig")
        tree = ast.parse(infer_src, filename="infer.py")
        mains = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        ]
        if len(mains) != 1:
            raise SystemExit(f"infer.py must define exactly one top-level main(); got {len(mains)}")
        args = mains[0].args
        if (
            args.posonlyargs or args.args or args.vararg
            or args.kwonlyargs or args.kwarg
        ):
            raise SystemExit("infer.py main() must take no arguments")

        stats = []
        for name in EVAL_FILES:
            data = zf.read(name)
            stats.append({
                "name": name,
                "size": len(data),
                "sha16": sha16(data),
                "cr": data.count(b"\r"),
                "lf": data.count(b"\n"),
            })

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            zf.extractall(temp)
            run([sys.executable, "-m", "py_compile", *EVAL_FILES], temp)

    return stats


def query_models(
    s: requests.Session,
    search: str | None = None,
    page_size: int = 100,
) -> list[dict[str, Any]]:
    page = 1
    models: list[dict[str, Any]] = []
    while True:
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if search:
            params["search"] = search
        obj = angel.api_get(s, "/aide/api/external/mould/", params)
        batch = obj.get("results") or (obj.get("data") or {}).get("results") or []
        models.extend(batch)
        count = obj.get("count") or (obj.get("data") or {}).get("count") or len(models)
        if not obj.get("next") or len(models) >= int(count):
            break
        page += 1
        if page > 20:
            raise SystemExit("model listing exceeded 20 pages; narrow the search")
    return models


def model_summary(model: dict[str, Any]) -> dict[str, Any]:
    keys = ["id", "name", "instance_id", "task_id", "task_int_id", "update_time", "create_time"]
    return {key: model.get(key) for key in keys if key in model}


def print_models(models: list[dict[str, Any]]) -> None:
    for model in models[:20]:
        print(json.dumps(model_summary(model), ensure_ascii=False))


def select_model(s: requests.Session, args: argparse.Namespace) -> dict[str, Any] | None:
    if args.model_id is not None:
        models = query_models(s)
        matches = [model for model in models if int(model.get("id")) == args.model_id]
        if not matches:
            raise SystemExit(f"published model id not found on recent model pages: {args.model_id}")
        return matches[0]

    if args.model_name:
        models = query_models(s, args.model_name)
        matches = [model for model in models if model.get("name") == args.model_name]
        if len(matches) != 1:
            print("model candidates:")
            print_models(models)
            raise SystemExit(f"--model-name must match exactly one model; got {len(matches)}")
        return matches[0]

    if args.model_search:
        models = query_models(s, args.model_search)
        if len(models) != 1:
            print("model candidates:")
            print_models(models)
            raise SystemExit(f"--model-search must return exactly one model; got {len(models)}")
        return models[0]

    models = query_models(s)
    print("recent published models:")
    print_models(models)
    return None


def upload_eval_files(
    s: requests.Session,
    zip_path: Path,
    algo_user: str,
) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(temp)

        for filename in EVAL_FILES:
            local_path = temp / filename
            key = f"2026_AMS_ALGO_Competition/{algo_user}/infer/local--{uuid.uuid4().hex}/{filename}"
            angel.cos_put(s, local_path, key)
            stat = local_path.stat()
            files.append({
                "name": filename,
                "path": key,
                "mtime": now_str,
                "size": stat.st_size,
            })
            print(f"uploaded {filename} {stat.st_size} bytes")
    return files


def create_evaluation(
    s: requests.Session,
    model: dict[str, Any],
    files: list[dict[str, Any]],
    eval_name: str,
    creator: str,
) -> dict[str, Any]:
    body = {
        "name": eval_name,
        "mould_id": int(model["id"]),
        "image_name": "",
        "creator": creator,
        "files": files,
    }
    r = s.post(angel.BASE + "/aide/api/evaluation_tasks/", json=body, timeout=60)
    try:
        obj = r.json()
    except Exception:
        raise RuntimeError(f"evaluation create returned non-json {r.status_code}: {r.text[:500]}")
    if r.status_code >= 400:
        raise RuntimeError(
            f"evaluation create failed {r.status_code}: "
            f"{json.dumps(obj, ensure_ascii=False)[:1000]}"
        )
    return obj


def detail_summary(obj: dict[str, Any]) -> dict[str, Any]:
    keys = ["id", "name", "mould_id", "status", "score", "infer_time", "update_time", "error_msg"]
    return {key: obj.get(key) for key in keys if key in obj}


def poll_detail(s: requests.Session, eval_id: int, seconds: int, interval: int) -> dict[str, Any]:
    deadline = time.time() + max(seconds, 0)
    last: dict[str, Any] = {}
    while True:
        detail = angel.api_get(s, f"/aide/api/evaluation_tasks/{eval_id}/")
        obj = detail.get("data", detail)
        last = obj
        print("detail", json.dumps(detail_summary(obj), ensure_ascii=False))
        if obj.get("status") in TERMINAL_STATUSES or seconds <= 0 or time.time() >= deadline:
            return last
        time.sleep(max(interval, 1))


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    zip_path = repo / "dist" / f"{args.experiment}-infer.zip"

    if not args.skip_package:
        run([sys.executable, "tools/package_angel.py", args.experiment], repo)

    stats = verify_infer_zip(zip_path)
    print("verified", zip_path)
    for item in stats:
        print(
            f"{item['name']} size={item['size']} sha16={item['sha16']} "
            f"CR={item['cr']} LF={item['lf']}"
        )

    s = angel.make_session(repo)
    model = select_model(s, args)
    if model is None:
        print("dry-run only: pass --model-id, --model-name, or a unique --model-search")
        return
    print("selected model", json.dumps(model_summary(model), ensure_ascii=False))

    eval_name = args.eval_name or f"{model['name']}_eval_{int(time.time() * 1000)}"
    print("evaluation name", eval_name)

    if not args.acknowledge_external_effects:
        print("dry-run only: pass --acknowledge-external-effects to upload/create evaluation")
        return

    algo_user = angel.api_get(s, "/aide/api/app/algo_user/")["user"]
    files = upload_eval_files(s, zip_path, algo_user)
    created = create_evaluation(s, model, files, eval_name, algo_user)
    print("created", json.dumps(detail_summary(created), ensure_ascii=False))

    eval_id = int(created["id"])
    detail = poll_detail(s, eval_id, args.poll_seconds, args.poll_interval)

    result = {
        "experiment": args.experiment,
        "model": model_summary(model),
        "evaluation": detail_summary(detail or created),
        "files": [{"name": item["name"], "size": item["size"]} for item in files],
    }
    out = repo / "logs" / f"{args.experiment}-eval-submit-summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary", out)


if __name__ == "__main__":
    main()
