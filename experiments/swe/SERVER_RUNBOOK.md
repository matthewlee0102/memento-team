# SWE-bench on a server — runbook

Goal: run the bilevel method to produce patches, then evaluate them with the
**official** `swebench.harness.run_evaluation` (Docker, leaderboard-faithful).

Server: `ssh admin@47.95.166.84` (LLM proxy `litellm.yangtzeailab.com` is reachable
from it, so the WHOLE pipeline runs on the server).

---

## 0. Why a server (not the 16GB M1)

The official harness builds a per-instance Docker image that installs the task's
**exact pinned deps** (this is what fixes the urllib3-pollution that broke our
homemade eval). On Apple Silicon it must emulate x86 → conda dep-solve OOMs at 8GB.
A real x86 Linux box runs the official images natively: no emulation, no OOM.

---

## 1. Upload the code

From the Mac (exclude the huge/derived dirs — source is tiny):

```bash
rsync -av --progress \
  --exclude '.venv' \
  --exclude 'workspace' \
  --exclude 'experiments/oc/ground_truth' \
  --exclude 'Memento-S' \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  /Users/leo/项目/memento-team/ admin@47.95.166.84:~/memento-team/
```

Also copy the `.env` (it has the proxy key — keep it private, do NOT commit):

```bash
scp /Users/leo/项目/memento-team/.env admin@47.95.166.84:~/memento-team/.env
```

---

## 2. Server prereqs — CHECK FIRST

```bash
ssh admin@47.95.166.84
cd ~/memento-team

uname -m                       # x86_64 (ideal) or aarch64 — note which; see §6
docker info | grep -E 'Server Version|Architecture|Total Memory'
df -h ~                        # need ~120GB free for the FULL Verified set;
                               # a few GB is fine for a handful of instances
nproc                          # cores (max_workers ≤ 0.75 * cores)
```

If Docker is missing: install Docker Engine (Linux) and ensure your user is in the
`docker` group, or use `sudo`. The daemon must be running (`docker ps` works).

---

## 3. Install Python deps

Use uv if present, else venv + pip. swebench pulls `datasets`, `docker`, etc.

```bash
# option A: uv
uv venv --python 3.12 && source .venv/bin/activate
uv pip install litellm python-dotenv datasets swebench

# option B: stock venv
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install litellm python-dotenv datasets swebench
```

(The full project `pyproject.toml` has many heavy extras — chromadb,
sentence-transformers, crawl4ai — that the SWE pipeline does NOT need. The four
packages above are enough for `scenarios/swe_bench` + the official harness.)

---

## 4. Configure the LLM proxy

`.env` already has (copied in §1):

```
LLM_API=openai
OPENAI_API_KEY=...            # the proxy key
OPENAI_API_BASE=https://litellm.yangtzeailab.com/v1
LLM_MODEL=MiniMax-M2.7
LLM_MAX_TOKENS=8192
```

Sanity-check the proxy from the server:

```bash
python -c "
from dotenv import load_dotenv; load_dotenv()
from orchestrator.llm import LiteLLM
print(LiteLLM(tag='probe').complete([{'role':'user','content':'say OK'}]).content[:40])
"
```

---

## 5. Stage 1 — run the bilevel method → predictions.jsonl

This needs LLM access only (no Docker). It writes
`experiments/swe/results/predictions.jsonl` in OFFICIAL format
(`{instance_id, model_name_or_path, model_patch}`).

```bash
# one task, 2 re-attempts (the canonical episode loop):
python -m experiments.swe.run_pilot \
  --task psf__requests-6028 --n 1 --n-agents 2 --max-rounds 3 --episodes 2 \
  --model-name memento-bilevel

# or N easiest tasks:
python -m experiments.swe.run_pilot --n 5 --n-agents 2 --max-rounds 3
```

> The in-episode J signal (test_pass_rate) runs pytest in the shared venv and may
> be approximate/noisy — that's fine, it's only the method's internal guide. The
> REAL resolved verdict comes from the official harness in Stage 2.

---

## 6. Stage 2 — OFFICIAL evaluation (the real numbers)

This server is **x86_64** (verified) → native official images, no emulation, no
arch wrapper needed.

```bash
# x86_64, leaderboard-faithful:
python -m swebench.harness.run_evaluation \
  -d princeton-nlp/SWE-bench_Verified -s test \
  -p experiments/swe/results/predictions.jsonl \
  -i psf__requests-6028 \
  --max_workers 2 --namespace none --cache_level env \
  -id bilevel_eval_001
```

**Server memory reality (verified 2026-06-26)**: 14GB total, ~8.3GB free, **0 swap**,
4 cores, 175GB disk free. Use `--max_workers 2` (NOT 4): with no swap, 4 parallel
instance containers can exceed 14GB and get OOM-killed instantly. Keep other
memory-heavy processes off the box during the build.

- `--namespace none` builds images locally (don't pull the prebuilt x86 namespace).
- **arm64 server**: swebench 4.1.0 defaults to building `x86_64` images (no host
  auto-detect, will emulate). If `uname -m` is `aarch64`, you need native arm64
  builds — easiest is a tiny wrapper that passes `arch="arm64"` to
  `make_test_spec`, or run on an x86 box. Ask Claude to add the wrapper if needed.
- Memory: keep other Docker containers STOPPED during the build — the conda
  dep-solve is memory-hungry (this is exactly what OOM'd on the Mac at 8GB).

Report is written to `<model_name>.bilevel_eval_001.json` and per-instance logs to
`logs/run_evaluation/bilevel_eval_001/`.

```bash
cat memento-bilevel.bilevel_eval_001.json | python -m json.tool | \
  grep -E 'resolved_instances|completed_instances|error_instances|resolved_ids'
```

`resolved_instances` is the real, leaderboard-faithful score.

---

## 7. Verify the harness first (sanity)

Before trusting any bilevel number, confirm the harness resolves the GOLD patch on
the server (proven to work on the Mac once memory was free):

```bash
python -m swebench.harness.run_evaluation \
  -d princeton-nlp/SWE-bench_Verified -s test -p gold \
  -i psf__requests-6028 --max_workers 1 --namespace none --cache_level env \
  -id gold_sanity
# expect: resolved_instances: 1
```

---

## Known-good facts (file-backed, from the Mac)

- Official harness gold check on `psf__requests-6028` → **resolved_instances: 1**
  (once the searxng/caddy/redis containers were stopped to free the 8GB Docker VM).
- Mac = 16GB M1, Docker VM = 8GB; that OOM'd the env build ONLY while other
  containers were also running. A real x86 server with more RAM won't have this.
- `swebench` version used: 4.1.0.
