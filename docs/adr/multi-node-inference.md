# Multi-node distributed inference — scoping

**Status:** scoping note; phase 1 since built (see tests/unit/test_multinode_placement.py) · **Date:** 2026-07-13
**Context:** serving a model too large for one node (e.g. Kimi K3, 2.8T MoE) as a
catalog model.

---

## TL;DR

Green Compute today serves **one model on one node, capped at 8 GPUs**. Kimi K3
needs roughly **1.4 TB of VRAM (~56–64x RTX 5090) coordinated as a single
engine** over a fast interconnect. Closing that gap needs **distributed
serving (cross-node launcher and placement) plus co-located hardware with a fast
interconnect** — not just a catalog entry. Recommend: ship the single-node
capability first; multi-node depends on both the software in §3 and the
hardware in §4.

---

## 1. Why K3 doesn't fit

| | |
|---|---|
| K3 total params | **2.78T** (MoE: 896 routed experts, 16 active/token) |
| Active params | ~50–104B (disputed) — *irrelevant to VRAM: all expert weights must be resident* |
| Shipped format | **native MXFP4** weights + MXFP8 activations (quantization-aware trained). **No FP8/INT4/AWQ checkpoint at launch** — you cannot simply quantize it smaller |
| Weights on disk | **~1.4–1.56 TB** (MXFP4); ~5.6 TB BF16-equivalent |
| Min serving memory | **~2.3 TB** aggregate (vendor guidance: 8x B300, or 16x B200) |
| One 8x5090 node | 256 GB raw → **~200–220 GB usable** after KV cache + overhead |
| **Gap** | **~6–8x larger than an entire node**, before 1M-context KV cache |

A single K3 replica therefore needs **~7–8 of our nodes (56–64 GPUs) acting as
one engine**.

Sources: [MarkTechPost launch coverage](https://www.marktechpost.com/2026/07/16/moonshot-ai-releases-kimi-k3-a-2-8-trillion-parameter-open-moe-model-with-kimi-delta-attention-and-1m-context/),
[RunPod K3 FAQ](https://www.runpod.io/articles/guides/kimi-k3-technical-faq),
[HF model overview](https://huggingface.co/blog/ResterChed/kimi-k3-model-overview-mxfp4-quantization-open-wei).
K3 is post-cutoff and specifics are still settling — treat sizes as ~90%
confidence, directionally certain.

## 2. What our stack does today (verified in code)

- **One model = one `docker run` on one node.** No Ray, no `--nnodes`, no
  pipeline/expert parallelism across boxes. Repo-wide grep for
  `nnodes|pipeline.parallel|ray start|ray.init` → **zero hits**.
  (`greencompute-node/.../domain/inference.py:687+`)
- **Hard 8-GPU ceiling in the catalog schema.** `ModelCatalogEntry.gpu_count`
  and `CatalogSubmission.gpu_count` are `Field(ge=1, le=8)`
  (`greencompute/protocol/.../models.py:1135,1159`). A >8-GPU model **cannot be
  expressed**. (`WorkloadRequirements.gpu_count` allows ≤16, but placement is
  still single-node.)
- **Placement is strictly per-node.** Flux requires
  `gpu_count <= inference_gpu_count` of a *single* node
  (`greencompute-api/.../domain/flux.py:64,69–70`) and pins each replica to one
  `target_node_id` (`application/services.py:744,835–839`). Nothing assembles a
  replica from GPUs spanning two boxes.
- **"Multi-node" in our code means one miner owning several boxes** (inventory /
  scoring), never one model spanning boxes.
- **Within-node tensor parallelism:** `tensor_parallel_size` is passed to vLLM
  (`--tensor-parallel-size`), so a model uses all GPUs allocated on its node;
  this is the prerequisite for any 8-GPU serving.

## 3. What would have to be built

| # | Component | Effort | Notes |
|---|---|---|---|
| A | Within-node TP propagation | S | **Done** — enables single-node 8-GPU serving |
| B | **Multi-node launcher** in node-agent: Ray head+workers or vLLM/SGLang `--nnodes`/`--pipeline-parallel-size`; distributed-replica lifecycle, health, teardown | **L** (multi-week) | Structural rewrite — node-agent assumes 1 `docker run` = 1 replica |
| C | **Cross-node placement engine**: co-schedule GPU blocks across several nodes/hotkeys for ONE replica; partial-failure handling; topology/co-location constraints | **L** (multi-week) | Flux is single-node to its core |
| D | **Interconnect provisioning**: inter-node NCCL, RDMA fabric, IP/port coordination, secure networking between miner boxes | **L**, often *physically impossible* on the current fleet | See §4 |
| E | **Catalog/workload schema**: drop `le=8`, add node-count + parallelism degree (TP×PP) + interconnect requirements; scoring/billing for multi-node replicas | **M** | Also: how does a multi-node replica get scored/paid? |
| F | **MXFP4 + 1M-context support**: vLLM/SGLang MXFP4 weight support, KDA/MLA attention, KV-cache strategy at 1M context | **M–L** | Gated on upstream framework maturity |

**Total: ~1–2 quarters of focused engineering**, and it only pays off if the
hardware in §4 exists.

## 4. The interconnect reality (the actual blocker)

Even with all the software, the physical fleet can't run it:

- **RTX 5090 is a consumer card: no NVLink, no NVSwitch.** Within a box, GPUs
  talk over PCIe; across boxes, whatever Ethernet the miner happens to have.
- **Miner nodes are independent machines**, often in different datacenters, with
  no guaranteed RDMA/InfiniBand between them.
- Multi-node MoE shuttles expert activations between nodes **every token**.
  Tensor parallelism over commodity Ethernet between geographically separate
  boxes is so latency-bound that throughput collapses. This is why credible K3
  deployments specify tight clusters (8x B300 single-node; 16x B200 two-node
  with fast fabric), not scattered consumer boxes.

## 5. Recommendation

1. **Ship single-node properly (now).** With the TP fix landed, an 8x5090 node
   can genuinely serve models up to **~200–220 GB** of weights. That's a
   substantial catalog upgrade and costs us nothing further. **Do this.**
2. **Offer a "Kimi" that fits one node (watch-and-wait).** If Moonshot ships a
   K3-mini/distill or a single-node-sized quantized checkpoint, host that and
   market it as the Kimi option. *No such checkpoint exists at launch.*
   Note K2 (~1T) does **not** fit one node either.
3. **Full multi-node serving** needs both the §3 build and co-located hardware
   with a fast interconnect (§4).

## 6. Open questions

- Can multi-node replicas run on independent miner machines, or only on
  co-located hardware?
- How would multi-node replicas be scored and paid? One replica spanning several
  miners does not fit per-hotkey scoring as it stands.
