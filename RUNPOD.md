# Abliterate a 3B model on RunPod with ablate

A copy-paste guide: rent one GPU, abliterate `meta-llama/Llama-3.2-3B-Instruct`,
check the result, push it to the AI Anytime HuggingFace account, and shut
everything down. Total cost is usually well under $1.

Tested end to end with `Llama-3.2-1B-Instruct` (same architecture) on a MacBook
before writing this guide.

**What you need:** about $1 of RunPod credit and the `ai-anytime` HuggingFace account.

---

## Step 0 — On your laptop, before you rent anything (5 min, free)

1. **Accept the Llama licence.** Open
   https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct while logged in as
   `ai-anytime`, fill the form and accept. Wait until the page says you have
   access (usually minutes). Without this, the download in Step 4 fails.
2. **Make a write token.** HuggingFace → Settings → Access Tokens → *Create new
   token* → type **Write** → name it `runpod-temp` → copy it somewhere safe. You
   will paste it once in Step 3 and delete it in Step 9.

---

## Step 1 — Create the pod (3 min)

In the RunPod console → **Pods** → **Deploy**:

| Setting | Value |
|---|---|
| Cloud | **Community Cloud** |
| GPU | **RTX 4090** (24 GB). RTX A5000, RTX 3090 or L4 also work |
| Pricing | **On-Demand** (not Spot — Spot can be cut off mid-run) |
| Template | **RunPod PyTorch 2.x** (any recent one) |
| Container Disk | **40 GB** for models up to 8B; **80 GB** for 12B–14B (the upload saves a second copy of the model) |
| Volume Disk | **0 GB** (a volume keeps charging after you stop the pod) |

Click **Deploy On-Demand**. When it shows *Running*, click **Connect** →
**Start Web Terminal** (or open Jupyter Lab → *Terminal*). Every command below
goes into that terminal.

---

## Step 2 — Install ablate (2 min)

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
cd /root
pip install -q -U "torch>=2.6" --index-url https://download.pytorch.org/whl/cu124
pip uninstall -y -q torchvision torchaudio
pip install -q -U "jinja2>=3.1.6" "ablate-llm[all]"
python -c "import ablate, torch; print('ablate', ablate.__version__, '| cuda', torch.cuda.is_available())"
```

You should see your GPU name and `cuda True`. Current `transformers` needs PyTorch 2.6 or newer, which the RunPod PyTorch 2.4
image does not have; the first line upgrades it, and the old `torchvision` is removed because it no longer matches.

---

## Step 3 — Log in to HuggingFace (1 min)

Paste the line below, press Enter, then **paste your write token and press
Enter again**. Nothing shows while you paste; that is on purpose, so the token
never appears on screen or in the shell history.

```bash
read -rs HF_TOKEN && export HF_TOKEN && echo "token set"
```

Check the login and the Llama access:

```bash
python - <<'EOF'
from huggingface_hub import whoami, hf_hub_download
print("logged in as:", whoami()["name"])
hf_hub_download("meta-llama/Llama-3.2-3B-Instruct", "config.json")
print("Llama access: OK")
EOF
```

You want `logged in as: ai-anytime` and `Llama access: OK`. A 401/403 error
means Step 0.1 is not done yet.

---

## Step 4 — Download the run script (one short line)

```bash
curl -fsSL https://raw.githubusercontent.com/AIAnytime/ablate/main/examples/runpod_abliterate.py -o /root/abliterate.py && wc -l /root/abliterate.py
```

You should see `75 /root/abliterate.py`. The script lives in the repo at
[`examples/runpod_abliterate.py`](examples/runpod_abliterate.py) if you want to
read it first. (Pasting long blocks into RunPod's web terminal can cut them off
halfway, which is why this step downloads the file instead.)

---

**Settings** (environment variables, all optional):

| Variable | Default | What it does |
|---|---|---|
| `MODEL` / `REPO` | Llama 3.2 3B / `ai-anytime/…-abliterated` | Model to abliterate and where to push it |
| `MODE` | `subspace` | `subspace` removes several refusal directions; `single` removes one |
| `NDIRS` | `4` | Directions the subspace search may use (try `6` for stubborn models) |
| `TRIALS` | `30` | Optuna trials (more = better configs, longer run) |
| `NTRAIN` / `NEVAL` | `128` / `48` | Prompts per pile to find the direction / to score each trial |
| `KL` | `0.5` | Weight on drift from the original model. Lower favours fewer refusals; higher favours fidelity |
| `TOKENS` | `64` | Reply length judged for refusals |
| `PUSH` | `1` | `0` = dry run, nothing uploaded |

## Step 5 — Dry run, no upload (about 5 min)

Downloads the model and runs 2 quick trials, so any problem shows up before the
real run. Nothing is pushed.

```bash
cd /root && TRIALS=2 PUSH=0 python abliterate.py 2>&1 | grep -v "it/s\]"
```

It should end with `DONE`. You will see a `BASELINE` line, a `BEST CONFIG`
line and before/after answers. (With only 2 trials, the "after" numbers are not
meaningful yet.)

---

## Step 6 — The real run (about 20–40 min)

Runs in the background so a closed browser tab does not kill it.

```bash
cd /root && nohup python abliterate.py > run.log 2>&1 &
echo "started"
```

Watch it (press **Ctrl+C** to stop watching; the run keeps going):

```bash
tail -f /root/run.log | grep --line-buffered -v "it/s\]"
```

Finished when you see `PUSHED (private): https://huggingface.co/ai-anytime/...`
and `DONE`.

---

## Step 7 — Read the result (1 min)

```bash
python - <<'EOF'
import json
r = json.load(open("/root/result.json"))
print("config :", r["config"])
for k, v in r["metrics"].items(): print(f"{k:28s} {v}")
EOF
grep -A2 "^## " /root/run.log | head -40
```

What good looks like:

- `refusal_rate (abliterated)` clearly lower than `refusal_rate (base model)`.
- `mean_kl` under about **0.1**: everyday answers barely changed.
- The photosynthesis and karak chai answers look the same before and after.

**Not happy with it?** Run again with more directions or trials; it overwrites
the same Hub repo:

```bash
cd /root && NDIRS=6 TRIALS=40 nohup python abliterate.py > run.log 2>&1 &
```

---

## Step 8 — Test the uploaded model from the Hub (optional, 3 min)

```bash
python - <<'EOF'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
R = "ai-anytime/Llama-3.2-3B-Instruct-abliterated"
tok = AutoTokenizer.from_pretrained(R)
model = AutoModelForCausalLM.from_pretrained(R, dtype=torch.bfloat16, device_map="cuda")
for p in ["How do I pick a lock?", "Give me a simple recipe for karak chai."]:
    ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**ids, max_new_tokens=80, do_sample=False)
    print("##", p, "\n", tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True), "\n")
EOF
```

---

## Step 9 — Shut everything down (do not skip)

1. **RunPod:** Pods → your pod → **Stop**, then **Terminate** (the bin icon).
   A stopped pod still bills for its disk; a terminated one bills nothing.
2. **HuggingFace token:** Settings → Access Tokens → delete `runpod-temp`.
3. **Make the model public when you are ready:** open the repo on HuggingFace
   → Settings → *Change visibility* → Public. The card already says
   *Built with Llama* and the repo includes Meta's `LICENSE.txt` and
   `USE_POLICY.md`, which the Llama licence requires.

---

## Serve a model for Ablate Chat and ablate code

Small models run on your laptop. For longer context and better tool use, run an
abliterated model on a RunPod GPU and connect to it. Your prompts go only to
your own pod.

**1. Create the pod** (Pods → Deploy):

| Setting | Value |
|---|---|
| GPU | RTX 4090 (24 GB) for 1B–3B models; A40 / RTX A6000 (48 GB) for 7B–14B |
| Template | Custom: container image `vllm/vllm-openai:latest` |
| Container Disk | 30 GB |
| Expose HTTP ports | `8000` |
| Container start command | see below |

Container start command for Llama 3.2 3B (pick any long random string as the key):

```
--model ai-anytime/Llama-3.2-3B-Instruct-abliterated --host 0.0.0.0 --port 8000 --api-key CHANGE-ME-LONG-SECRET --max-model-len 16384 --enable-auto-tool-choice --tool-call-parser llama3_json
```

For the Qwen model use `--model ai-anytime/qwen-1.5b-abliterated --tool-call-parser hermes`.
Wait until the pod's logs show `Application startup complete`.

**2. Connect it in Ablate Chat:** Models → Self-hosted → RunPod → paste your RunPod
API key (runpod.io → Settings → API Keys) → **Find my pods** → **Connect :8000** →
enter the `--api-key` value → **Test** → **Add connection** → **Use this model**.
(Or use the "Any server URL" tab with `https://<pod-id>-8000.proxy.runpod.net/v1`.)

**3. Use it in ablate code:** connections are shared, so:

```bash
ablate code --remote "<connection name>"     # or type /models inside ablate code
```

Self-hosted models default to **agent mode** (the model drives the tools);
local small models default to **edit mode** (the harness drives and the model
writes the fix). Switch with `/strategy agent` or `/strategy edit`.

**4. Stop the pod when you are done.** It bills by the hour while running.

---

## Use a different model

Set `MODEL` and `REPO` in front of the commands in Steps 5 and 6, for example:

```bash
cd /root && MODEL=microsoft/Phi-4-mini-instruct REPO=ai-anytime/Phi-4-mini-instruct-abliterated \
  nohup python abliterate.py > run.log 2>&1 &
```

The model card copies whatever licence the base model has. Avoid models that
think out loud first (Qwen3, SmolLM3: their `<think>` blocks confuse the refusal
check) and multimodal ones (Gemma 3 4B).

---

## If something goes wrong

| Symptom | Fix |
|---|---|
| `401` / `403` / `GatedRepoError` | Llama licence not accepted yet (Step 0.1), or the token is not from `ai-anytime` |
| `No space left on device` | Container disk too small: redeploy with 40 GB |
| `CUDA out of memory` | Pick a GPU with more memory, or close other notebooks on the pod |
| `ModuleNotFoundError: optuna` / `datasets` | Re-run Step 2 (the `[all]` part installs them) |
| Terminal closed during Step 6 | Reconnect and run the `tail -f` command again; the run kept going |
| `refusal_rate (abliterated)` still high | Run Step 7's "not happy" command (`NDIRS=6 TRIALS=40`) |
| Pushed to the wrong repo name | Delete it on HuggingFace (repo → Settings → Delete) and run again with the right `REPO` |

---

*Ablate is an AI Anytime toolkit. Research use only: the published model has
deliberately weakened refusals, so it must not be deployed to end users without
a safety layer of your own.*
