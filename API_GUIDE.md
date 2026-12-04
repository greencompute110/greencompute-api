# Green Compute — API & CLI Guide

Programmatic access for spinning model/container workloads up and down on the
Green Compute fleet.

- **Base URL:** `https://api.green-compute.com`
- **Auth:** every request carries your API key in the **`X-API-Key`** header.
  The OpenAI-compatible inference endpoints (`/v1/*`) also accept
  `Authorization: Bearer <key>`.
- **Interactive docs:** `https://api.green-compute.com/docs` (OpenAPI/Swagger).

---

## 1. Concepts

| Term | What it is |
|------|------------|
| **Workload** | A reusable *spec*: container image + runtime config + resource requirements (GPU model, VRAM, count). Define once, deploy many times. |
| **Deployment** | A *running instance* of a workload on the fleet — the actual container(s). **Spin up = create a deployment; spin down = terminate it.** |
| **Scheduler** | Picks a node that satisfies the workload's `requirements` (GPU model, VRAM, count). You don't pick a node by IP — you constrain it with requirements. |

---

## 2. Get an API key

Ask an admin for a key, or mint one (admin/provisioning credential required):

```bash
curl -X POST https://api.green-compute.com/platform/api-keys \
  -H "X-API-Key: <ADMIN_KEY>" -H "Content-Type: application/json" \
  -d '{"name":"team-testing"}'
# → { "key_id": "...", "secret": "gc_..." }   ← save the secret; it's shown once
```

Use that `secret` as your `X-API-Key` for everything below.

> ⚠️ **The key must be bound to a user.** A bare master/admin key (no `user_id`)
> gets `403 {"detail":"api key must be bound to a user"}` on workload/deployment
> calls, because those resources need an owner. Mint a per-user key (the call
> above, run by an admin, binds the new key to a user) and use that.

---

## 3. Pinning a GPU model

Set `requirements.supported_gpu_models` and `min_vram_gb_per_gpu` to the GPU you
need:

```json
"requirements": {
  "supported_gpu_models": ["4090"],    // only nodes with that GPU model qualify
  "min_vram_gb_per_gpu": 24,
  "gpu_count": 1                       // 1–16 per workload, up to what one node has
}
```

> If you **omit** `supported_gpu_models`, the scheduler is free to place the
> workload on any node with enough VRAM.

> The `vllm` template/`create-vllm` sets `min_vram_gb_per_gpu=24` and takes no
> `supported_gpu_models`; to pin a GPU model use the raw create (§4a).

---

## 4. Spin up → use → spin down (REST)

### 4a. Create a workload (vLLM model)

Use the **raw** create (not the `vllm` template — see §3):

```bash
curl -X POST https://api.green-compute.com/platform/workloads \
  -H "X-API-Key: $GC_KEY" -H "Content-Type: application/json" \
  -d '{
    "name": "qwen05b-test",
    "kind": "inference",
    "image": "vllm/vllm-openai:v0.19.1-cu130-ubuntu2404",
    "requirements": {
      "gpu_count": 1,
      "min_vram_gb_per_gpu": 24,
      "supported_gpu_models": ["4090"]
    },
    "runtime": {
      "runtime_kind": "vllm",
      "model_identifier": "Qwen/Qwen2.5-0.5B-Instruct"
    }
  }'
# → { "workload_id": "wl_...", ... }
```

- Pick models that fit the GPU's VRAM. For larger models raise `gpu_count`
  (tensor-parallel) up to 16.
- **Generic container** (not a model): set `"kind":"pod"`, point `image` at your
  container, and drop the `runtime` block — see **§4f** for the full pod recipe
  (SSH, your own key, extra ports, up to 16 GPUs).

### 4b. Spin it up (create a deployment)

```bash
curl -X POST https://api.green-compute.com/platform/deployments \
  -H "X-API-Key: $GC_KEY" -H "Content-Type: application/json" \
  -d '{ "workload_id": "wl_...", "requested_instances": 1, "accept_fee": true }'
# → { "deployment_id": "dep_...", "state": "scheduled", ... }
```

### 4c. Watch it come up

```bash
curl -s https://api.green-compute.com/platform/deployments/dep_... \
  -H "X-API-Key: $GC_KEY"
# state goes: scheduled → pulling/starting → ready
```
List everything: `GET /platform/deployments`. A page at a time, newest first:
`GET /platform/deployments?limit=100`, then follow the `Link: <…>; rel="next"`
header (or send `cursor=<X-Next-Cursor>` with the same `state`/`limit`) until it
is absent.

### 4d. Call the model (OpenAI-compatible)

```bash
curl -X POST https://api.green-compute.com/v1/chat/completions \
  -H "Authorization: Bearer $GC_KEY" -H "Content-Type: application/json" \
  -d '{ "model": "wl_...",
        "messages": [{"role":"user","content":"hello"}] }'
```
`model` is the `workload_id` from 4a (the workload name `qwen05b-test` also works
for its owner). A catalog model is called by its catalog name.
`/v1/completions` (a `prompt` instead of `messages`, answered in the
`text_completion` shape) works the same way. `/v1/embeddings` answers 400: no
embedding model is served yet. Point any OpenAI SDK at
`https://api.green-compute.com/v1` with your key as the API key.

### 4e. Spin it down (terminate)

```bash
curl -X DELETE https://api.green-compute.com/platform/deployments/dep_... \
  -H "X-API-Key: $GC_KEY"
```
Suspend/resume instead of destroy: `POST /platform/deployments/{id}/resume`.

### 4f. Pods (generic containers): SSH access + extra ports

A **pod** (`"kind":"pod"`) is a raw container with SSH injected — RunPod/Vast
style. Three things commonly trip people up:

**1. You do NOT set an SSH key — the platform generates one for you.**
When the pod starts, the node auto-generates an ephemeral keypair, injects the
public key into the container's `authorized_keys`, and hands you back the
**private key**. Retrieve it once the pod is `ready`:

```bash
# Poll until ready first (endpoint is null while it's still "scheduled"):
curl -s https://api.green-compute.com/platform/deployments/dep_... -H "X-API-Key: $GC_KEY"
#   ... "state":"ready", "endpoint":"ssh://root@203.0.113.10:30123",
#       "port_mappings":{"8080":30412}

# Then pull the SSH details (host/port/user + private key):
curl -s https://api.green-compute.com/platform/deployments/dep_.../ssh -H "X-API-Key: $GC_KEY"
# → { "ssh_host":"203.0.113.10", "ssh_port":30123, "ssh_username":"root",
#     "ssh_command":"ssh root@203.0.113.10 -p 30123",
#     "private_key":"-----BEGIN OPENSSH PRIVATE KEY-----\n..." }
```

`GET /deployments/{id}/ssh` returns **404 "SSH not available"** until the pod has
an `ssh://` endpoint (i.e. it's `ready`). It applies to **pods only** — inference
deployments are reached via `/v1/*`, not SSH.

CLI shortcut (writes the key + prints a ready-to-run command):

```bash
greencompute deployments ssh dep_... --save-key ~/.ssh/gc_pod_key
#   private key written to ~/.ssh/gc_pod_key
#   ssh -i ~/.ssh/gc_pod_key -p 30123 root@203.0.113.10
#   exposed port 8080 -> 203.0.113.10:30412
```

**2. To use your OWN key instead, put its public half in the workload `metadata`.**
It's appended to `authorized_keys` alongside the generated one, so you can SSH in
without ever pulling the generated private key.

**3. Expose extra TCP ports via `metadata.requested_ports`** (container ports;
port 22 is reserved; max 10). The chosen host ports come back as
`port_mappings` (`{container_port: host_port}`) on the deployment, all reachable
at the same `ssh_host`.

Full pod create — your own key, two exposed ports, 100 GB disk:

```bash
curl -X POST https://api.green-compute.com/platform/workloads \
  -H "X-API-Key: $GC_KEY" -H "Content-Type: application/json" \
  -d '{
    "name": "gpu-pod",
    "kind": "pod",
    "image": "ghcr.io/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime",
    "requirements": {
      "gpu_count": 2,
      "min_vram_gb_per_gpu": 24,
      "supported_gpu_models": ["4090"]
    },
    "metadata": {
      "ssh_public_keys": ["ssh-ed25519 AAAA... you@laptop"],
      "requested_ports": [8080, 8888],
      "volume_size_gb": 100
    }
  }'
```

> Note: `gpu_count`, `requested_ports`, etc. live where shown — `gpu_count`/
> `supported_gpu_models` under `requirements`, the SSH keys/ports under
> `metadata`. (`gpu_count > 16` returns a clean **422**; up to **16** is allowed.)
> The CLI equivalent is one line:

```bash
greencompute workloads create-pod --name gpu-pod \
  --image ghcr.io/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime \
  --gpu-count 2 --gpu-model 4090 \
  --ssh-pubkey "ssh-ed25519 AAAA... you@laptop" \
  --port 8080 --port 8888 --volume-size-gb 100
# then: greencompute deploy --workload-id wl_... --wait
#       greencompute deployments ssh dep_... --save-key ~/.ssh/gc_pod_key
```

---

## 5. Endpoint reference

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/platform/workloads` | Create a workload (spec) |
| `GET` | `/platform/workloads` · `/{id}` | List / get workloads |
| `POST` | `/platform/deployments` | **Spin up** a deployment |
| `GET` | `/platform/deployments` · `/{id}` | List / get deployments |
| `PATCH` | `/platform/deployments/{id}` | Update (scale, lifecycle) |
| `DELETE` | `/platform/deployments/{id}` | **Spin down** (terminate) |
| `POST` | `/platform/deployments/{id}/resume` | Resume a suspended deployment |
| `GET` | `/platform/deployments/{id}/ssh` | SSH host/port/user + private key — **pods only**, `ready` only (§4f) |
| `GET` | `/platform/deployments/{id}/stats` | Live utilization |
| `POST` | `/v1/chat/completions` · `/v1/completions` | Inference (OpenAI-compatible); `/v1/embeddings` answers 400 (no embedding model yet) |
| `GET` | `/platform/nodes/supported` | GPU classes the fleet can serve |

Node operators: see the greencompute-node README (https://github.com/greencompute110/greencompute-node).

---

## 6. CLI (`greencompute`)

```bash
# Install the SDK (it ships the `greencompute` CLI) from the greencompute repo,
# e.g.  pip install -e greencompute/sdk
greencompute config init --base-url https://api.green-compute.com --api-key $GC_KEY

# NOTE: `create-vllm` (and the `vllm` template) set 24 GB VRAM and no
# gpu-model pin. To pin a GPU model, create the workload with the raw REST
# call in §4a, then deploy by --workload-id below.
greencompute workloads create-vllm --model Qwen/Qwen2.5-7B-Instruct

# A pod (GPU pin + your key + ports) — one command:
greencompute workloads create-pod --name gpu-pod \
  --image ghcr.io/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime \
  --gpu-count 2 --gpu-model 4090 --ssh-pubkey "ssh-ed25519 AAAA... you@laptop" \
  --port 8080 --volume-size-gb 100

greencompute deploy --workload-id wl_... --wait     # spin up, block until ready
greencompute deployments list                       # see what's running
greencompute deployments get dep_...                # status/details (incl. endpoint, port_mappings)
greencompute deployments wait dep_...               # block until ready/terminal
greencompute deployments ssh dep_... --save-key ~/.ssh/gc_pod_key   # pod SSH key + command
```

> The `deploy --name --image` shortcut only sets `gpu_count`/`min_vram_gb`, **not**
> `supported_gpu_models`/`kind`/SSH/ports. To pin a GPU model use `workloads create-pod`
> (above) or the raw REST call (§4a), then `greencompute deploy --workload-id …`.

Other groups: `greencompute workloads|deployments|images|builds|keys|secrets --help`.

---

## 7. Limits & notes

- **GPUs per workload:** 1–16 (`requirements.gpu_count`), limited by what one
  node has; several smaller workloads can share a node. A request over 16 gets
  a 422.
- **Instances per deployment:** 1–64 (`requested_instances`).
- **Extra pod ports:** up to 10 via `metadata.requested_ports` (port 22 reserved).
  Mappings come back as `port_mappings` on the deployment (§4f).
- **Billing:** deployments accrue usage against the key's account (`accept_fee:true`).
  Terminate when done.
