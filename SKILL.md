---
name: taac-angel-upload
description: Safe workflow for TAAC2026 Angel platform training uploads, model publishing/release from checkpoints, evaluation infer-package submissions, task creation, training start, model evaluation, and watcher handoff. Use when Codex is asked to upload a TAAC experiment package to taiji.algo.qq.com, start an Angel training job, publish/release a trained checkpoint as a model, submit evaluate/evaluation with an infer package, retry a failed upload, attach an instance id to the local watcher, or debug packaging/upload failures such as CRLF run.sh errors.
---

# TAAC Angel Upload

## Core Rules

Use this only inside the TAAC2026 workspace. Respect the repo's `AGENTS.md`, `CLAUDE.md`, and submission budget rules.

Uploading files, creating Angel tasks/evaluations, publishing checkpoints, and starting training are external effects. Do not upload, create, publish, evaluate, or start unless the user explicitly asked for it in the current request, or confirms immediately before the action. Never print cookie or STS token values.

In commands, replace `<skill-dir>` with the installed `taac-angel-upload` skill directory and `<repo-root>` with the local TAAC2026 repo or worktree root.

## Preflight

1. Read the task context: `README.zh.md`, `CLAUDE.md`, `experiments/INDEX.md`, and `docs/angel-platform.md` if not already loaded.
2. Build from the registered experiment, not from stale unpacked directories:

```powershell
python tools/package_angel.py <experiment-name>
```

3. Verify the generated training zip, especially `run.sh` line endings:

```powershell
@'
import zipfile
from pathlib import Path
zp = Path("dist/<experiment-name>-train.zip")
with zipfile.ZipFile(zp) as z:
    b = z.read("run.sh")
    print("files", z.namelist())
    print("run.sh CR", b.count(b"\r"), "LF", b.count(b"\n"))
    assert b.count(b"\r") == 0, "run.sh must be LF-only for Angel bash"
'@ | python -
```

4. Check `dist/<experiment-name>-manifest.json` for expected file sizes and hashes. If code was fixed, confirm the hash in the manifest matches the fixed file.
5. For evaluation, verify `dist/<experiment-name>-infer.zip` contains exactly `dataset.py`, `model.py`, and `infer.py`; confirm `infer.py` defines `main()` with no arguments.
6. Run focused local validation before upload. At minimum:

```powershell
python -m py_compile tools/package_angel.py tools/watch_training.py
python framework/test_render_run_sh.py
python framework/test_inheritance.py
python tools/test_overlap_append.py
```

For an evaluation-only request, also run:

```powershell
python -m py_compile experiments\<experiment-name>\dataset.py experiments\<experiment-name>\model.py experiments\<experiment-name>\infer.py
```

For a publish request, confirm the training instance has at least one checkpoint and choose the intended checkpoint, usually the unique `best_model`:

```powershell
python <skill-dir>\scripts\angel_publish_model.py `
  --repo <repo-root> `
  --instance-id <instance-id> `
  --model-name <published-model-name> `
  --description "<brief description>"
```

## Upload And Start

Prefer the bundled helper for direct API submission:

```powershell
python <skill-dir>\scripts\angel_submit_training.py `
  --repo <repo-root> `
  --experiment <experiment-name> `
  --task-name <short-platform-task-name> `
  --description "<brief description>" `
  --start `
  --watch `
  --acknowledge-external-effects
```

The helper intentionally defaults to dry-run verification. It only uploads/creates/starts when `--acknowledge-external-effects` is present. `--start` uses the backend `taskId` string returned by task creation, not the numeric row `id`.

If doing the upload manually through the API, preserve these details:

- Upload the seven training files individually to COS from the freshly generated zip, not from `dist/<experiment-name>-train/`.
- File order: `run.sh`, `dataset.py`, `model.py`, `ns_groups.json`, `train.py`, `trainer.py`, `utils.py`.
- Use `/aide/api/evaluation_tasks/get_federation_token/` for temporary COS credentials.
- Use COS bucket `hunyuan-external-1258344706`, region `ap-guangzhou`, and keys under `2026_AMS_ALGO_Competition/<algo_user>/train/local--<uuid>/<filename>`.
- On Windows, prefer `curl.exe` for COS PUT/HEAD. Python `requests`/`urllib` can hit SSL EOF against COS in this environment.
- Create the task with `POST /taskmanagement/api/v1/webtasks/external/task`.
- Start training with `POST /taskmanagement/api/v1/webtasks/{taskId}/start`, where `taskId` is the string like `angel_training_...`, not the numeric id.

## Publish Model

Prefer the bundled helper for direct API publishing:

```powershell
python <skill-dir>\scripts\angel_publish_model.py `
  --repo <repo-root> `
  --instance-id <instance-id> `
  --model-name <published-model-name> `
  --description "<brief description>" `
  --ckpt <checkpoint-name> `
  --acknowledge-external-effects
```

`--ckpt` can be omitted only when the instance has a unique checkpoint containing `best_model`, or exactly one checkpoint. The helper checks for same-name model collisions, publishes with a JSON request body, verifies the model appears in `/aide/api/external/mould/`, and writes a summary under `logs/`.

If doing the publish manually through the API, preserve these details:

- Query checkpoints with `GET /taskmanagement/api/v1/instances/external/{instance_id}/get_ckpt`.
- Publish with `POST /taskmanagement/api/v1/instances/external/{instance_id}/release_ckpt`.
- The publish POST must use a JSON request body containing `name`, `desc`, and `ckpt`; sending these as query params fails with `ARGUMENT_NOT_VALID`.
- Verify the published model with `GET /aide/api/external/mould/?search=<model-name>` and record the returned model `id`, `name`, `instance_id`, `task_id`, and `task_int_id`.
- Update `experiments/INDEX.md` with the model id/name and status `published` or `eval-running` if evaluation is submitted immediately after.

## Submit Evaluation

Prefer the bundled helper for direct API submission:

```powershell
python <skill-dir>\scripts\angel_submit_evaluation.py `
  --repo <repo-root> `
  --experiment <experiment-name> `
  --model-search <unique-model-search> `
  --acknowledge-external-effects `
  --poll-seconds 30
```

Use `--model-id <id>` when the user gives the published model id. Use `--model-name <exact-name>` when the model name is known. Use `--model-search` only when the search returns exactly one model; if it returns multiple candidates, stop and ask the user to choose.

The evaluation helper intentionally defaults to dry-run verification. It packages from the registered experiment unless `--skip-package` is set, verifies the infer zip, checks the published model selector, and only uploads/creates the evaluation when `--acknowledge-external-effects` is present.

If doing the evaluation manually through the API, preserve these details:

- Upload the three infer files individually to COS from the freshly generated zip, not from `dist/<experiment-name>-infer/`.
- File order: `dataset.py`, `model.py`, `infer.py`.
- Use `/aide/api/evaluation_tasks/get_federation_token/` for temporary COS credentials.
- Use COS bucket `hunyuan-external-1258344706`, region `ap-guangzhou`, and keys under `2026_AMS_ALGO_Competition/<algo_user>/infer/local--<uuid>/<filename>`.
- Query published models with `GET /aide/api/external/mould/`.
- Create the evaluation with `POST /aide/api/evaluation_tasks/` and a JSON body containing `name`, `mould_id`, `image_name`, `creator`, and `files`.
- The evaluation create response is a top-level task object, not `{data: ...}` like the training task API.
- Poll status with `GET /aide/api/evaluation_tasks/{id}/`; expected statuses include `pending`, `infer_wait_resource`, `infer_running`, `eval_wait_resource`, `eval_running`, `succeed`, `failed`, and `stopped`.
- Update `experiments/INDEX.md` with the eval id, shortened instance id/model id context, status `eval-running`, and the final AUC when it lands.

## Watcher Handoff

After the platform returns an instance id:

1. Append it to `secrets/instances.txt` without BOM. Comment out failed superseded instances instead of deleting them.
2. Ensure watcher is running. If restarting on Windows, avoid PowerShell UTF-16 redirection into existing UTF-8 logs; use `Start-Process python ... -RedirectStandardOutput ...` or start a clean log.
3. Probe auth and logs:

```powershell
python tools/watch_training.py --check-auth <instance-id>
Get-Content logs\<instance-id>\pod_log.txt -Tail 100
```

4. Confirm the pod log has passed `Run command: bash .../run.sh` without `$'\r': command not found`.
5. Update `experiments/INDEX.md` with upload name, date, shortened instance id, and status. Use `training` only after pod logs show the script started normally.

## Failure Patterns

- `python3: can't open file ... script\r/train.py` or `$'\r': command not found`: uploaded `run.sh` has CRLF. Rebuild with LF-only packaging, extract from the zip to a temp directory, upload again, and comment out the failed instance.
- `task is not exist` when starting: the start endpoint was called with numeric `id`; use the returned string `taskId`.
- `create response has no data` after evaluation creation: evaluation tasks return the object at top level; fetch `/aide/api/evaluation_tasks/{id}/` to verify status.
- `ARGUMENT_NOT_VALID` with `Required request body is missing` while publishing: `release_ckpt` was called with query params; send JSON body `{"name": ..., "desc": ..., "ckpt": ...}` instead.
- `UnicodeDecodeError` reading `secrets/instances.txt`: the file likely has UTF-8 BOM or a non-default encoding. Rewrite as UTF-8 no BOM or make watcher read with `encoding="utf-8-sig"`.
- Platform metrics show GPU 0 while logs stop at `Building seq vocab remap`: this can be CPU-side preprocessing, not necessarily failure. Continue monitoring for log progress or traceback.
