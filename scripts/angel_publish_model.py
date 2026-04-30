#!/usr/bin/env python3
"""Publish an Angel training checkpoint as a model.

Default mode is dry-run verification. Any external effect requires
--acknowledge-external-effects.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import angel_submit_training as angel  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True, help="TAAC repo/worktree root")
    p.add_argument("--instance-id", required=True, help="Angel training instance id")
    p.add_argument("--model-name", required=True, help="published model name")
    p.add_argument("--description", required=True, help="published model description")
    p.add_argument(
        "--ckpt",
        help=(
            "checkpoint name to publish. Defaults to the unique ckpt containing "
            "'best_model', or the sole available ckpt."
        ),
    )
    p.add_argument(
        "--allow-existing",
        action="store_true",
        help="return an existing same-name model for this instance instead of failing",
    )
    p.add_argument(
        "--acknowledge-external-effects",
        action="store_true",
        help="required to publish the checkpoint",
    )
    return p.parse_args()


def query_ckpts(s: Any, instance_id: str) -> list[dict[str, Any]]:
    obj = angel.api_get(s, f"/taskmanagement/api/v1/instances/external/{instance_id}/get_ckpt")
    data = obj.get("data") or []
    if not isinstance(data, list):
        raise SystemExit(f"unexpected checkpoint response: {json.dumps(obj, ensure_ascii=False)[:1000]}")
    return data


def select_ckpt(ckpts: list[dict[str, Any]], requested: str | None) -> dict[str, Any]:
    if not ckpts:
        raise SystemExit("no checkpoints returned for this instance")

    if requested:
        matches = [item for item in ckpts if item.get("ckpt") == requested]
        if len(matches) != 1:
            print("available checkpoints:")
            print_ckpts(ckpts)
            raise SystemExit(f"--ckpt must match exactly one checkpoint; got {len(matches)}")
        return matches[0]

    best = [item for item in ckpts if "best_model" in str(item.get("ckpt", ""))]
    if len(best) == 1:
        return best[0]
    if len(ckpts) == 1:
        return ckpts[0]

    print("available checkpoints:")
    print_ckpts(ckpts)
    raise SystemExit("multiple checkpoints found; pass --ckpt explicitly")


def query_models(s: Any, search: str | None = None, page_size: int = 100) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    for page in range(1, 21):
        params: dict[str, Any] = {"page": page, "page_size": page_size}
        if search:
            params["search"] = search
        obj = angel.api_get(s, "/aide/api/external/mould/", params)
        batch = obj.get("results") or (obj.get("data") or {}).get("results") or []
        models.extend(batch)
        count = obj.get("count") or (obj.get("data") or {}).get("count") or len(models)
        if not obj.get("next") or len(models) >= int(count):
            return models
    raise SystemExit("model listing exceeded 20 pages; narrow the search")


def model_summary(model: dict[str, Any]) -> dict[str, Any]:
    keys = ["id", "name", "desc", "instance_id", "task_id", "task_int_id", "create_time", "update_time"]
    return {key: model.get(key) for key in keys if key in model}


def print_ckpts(ckpts: list[dict[str, Any]]) -> None:
    for item in ckpts:
        print(json.dumps({
            "ckpt": item.get("ckpt"),
            "status": item.get("status"),
            "ckpt_file_size": item.get("ckpt_file_size"),
            "create_time": item.get("create_time"),
            "deleteTime": item.get("deleteTime"),
        }, ensure_ascii=False))


def publish_ckpt(
    s: Any,
    instance_id: str,
    ckpt: str,
    model_name: str,
    description: str,
) -> dict[str, Any]:
    body = {"name": model_name, "desc": description, "ckpt": ckpt}
    # This endpoint requires a JSON request body. Sending params returns
    # ARGUMENT_NOT_VALID: Required request body is missing.
    obj = angel.api_post(
        s,
        f"/taskmanagement/api/v1/instances/external/{instance_id}/release_ckpt",
        body,
    )
    if (obj.get("error") or {}).get("code") != "SUCCESS":
        raise RuntimeError(f"publish failed: {json.dumps(obj, ensure_ascii=False)[:1000]}")
    return obj


def verify_published(
    s: Any,
    instance_id: str,
    model_name: str,
    *,
    attempts: int = 15,
    interval: float = 2.0,
) -> dict[str, Any] | None:
    for attempt in range(attempts):
        if attempt:
            time.sleep(interval)
        models = query_models(s, model_name)
        matches = [
            model for model in models
            if model.get("name") == model_name and model.get("instance_id") == instance_id
        ]
        if matches:
            return matches[0]
    return None


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    s = angel.make_session(repo)

    ckpts = query_ckpts(s, args.instance_id)
    selected = select_ckpt(ckpts, args.ckpt)
    ckpt_name = str(selected["ckpt"])
    print("selected checkpoint", json.dumps({
        "ckpt": ckpt_name,
        "status": selected.get("status"),
        "ckpt_file_size": selected.get("ckpt_file_size"),
        "create_time": selected.get("create_time"),
        "deleteTime": selected.get("deleteTime"),
    }, ensure_ascii=False))

    same_name = [
        model for model in query_models(s, args.model_name)
        if model.get("name") == args.model_name
    ]
    same_instance_name = [
        model for model in same_name
        if model.get("instance_id") == args.instance_id
    ]
    if same_instance_name:
        print("existing model", json.dumps(model_summary(same_instance_name[0]), ensure_ascii=False))
        if args.allow_existing:
            return
        raise SystemExit("same model name already exists for this instance; pass --allow-existing to reuse it")
    if same_name:
        print("model name conflicts:")
        for model in same_name:
            print(json.dumps(model_summary(model), ensure_ascii=False))
        raise SystemExit("model name already exists for another instance; choose a unique --model-name")

    if not args.acknowledge_external_effects:
        print("dry-run only: pass --acknowledge-external-effects to publish")
        return

    published_before = bool(selected.get("status"))
    publish_ckpt(s, args.instance_id, ckpt_name, args.model_name, args.description)
    print("publish requested", json.dumps({
        "instance_id": args.instance_id,
        "ckpt": ckpt_name,
        "model_name": args.model_name,
        "was_already_released": published_before,
    }, ensure_ascii=False))

    model = verify_published(s, args.instance_id, args.model_name)
    if model is None:
        raise SystemExit("publish returned success but model list did not show the model after waiting")

    print("published model", json.dumps(model_summary(model), ensure_ascii=False))

    out = repo / "logs" / f"{args.model_name}-publish-summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "instance_id": args.instance_id,
        "checkpoint": ckpt_name,
        "model": model_summary(model),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary", out)


if __name__ == "__main__":
    main()
