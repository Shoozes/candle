# Qwen4 GSQ-RCO Windows CPU admission

The pinned publisher split contains 882 text tensors and 30 optional MTP
tensors. Its [inventory and standalone packed CPU proofs](STATUS.md#gsq-rco-iq3_xxs-split-inventory)
support this admission plan. Mixed-format loader execution and production parity
are open. The existing Q4_K_M Windows CPU profile keeps its own qualification.

## File identity and split validation

Use [ISTA-DASLab revision `0742705378427bf2655f4cfbbfa4cc1a03d37a97`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/0742705378427bf2655f4cfbbfa4cc1a03d37a97).

| File | Bytes | Publisher SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | `187f5736fdbb6e5a9446ac3b84f3f161a5c031fb29ebd0d413d62b7ed3d5457d` |
| `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` |

Reuse [split authentication](../../candle-transformers/src/models/qwen4/gguf_split.rs).
Open both regular files read-only, check length, stream SHA-256 using the
existing 1 MiB buffer, then parse and read through the same handles. On
Windows allow sharing for read and rename/delete and refuse write sharing.
Validate ordinals 0 and 1, split count 2, total 912, architecture, globally
unique names and exact role, dtype and geometry. Check offsets and spans for
alignment, overflow, overlap and truncation before reads.

The publisher declares 41 blocks and one next-token prediction layer. Validate
the metadata and build the text graph from blocks 0–39. Bind the 30 block-40
tensors by their inventoried dtype and extent and validate them in the same span
checks. Allocate and execute only text roles.

## Bindings

The [offline inventory replay](STATUS.md#gsq-rco-iq3_xxs-split-inventory) records exact names, shapes,
dtypes, offsets and byte spans. Of 882 required tensors, 577 match the current
slot storage, 165 need binding changes for existing storage types, and 140 use
the seven IQ codecs exercised by standalone tests.

| Roles | Tensors | Storage and CPU dispatch |
| --- | ---: | --- |
| Token embedding and PLE table | 2 | BF16 selected rows through retained handles. Shapes are `[248320, 2048]` and `[160003584, 128]`, at 4,096 and 256 bytes per row. Keep PLE ordering, duplicates, logical bounds and history. |
| Output head and mixer | 4 | Q6_K head `[248320, 2048]`, at 1,680 bytes per row, with packed Q8_K activation dot. Reuse BF16 and F32 mixer readers. |
| Attention and MoE hyper-connections | 240 | Reuse F32 norms and packed Q8_0 projections. Bind the 80 MoE projections currently expected as BF16 and retain the mix and injection equations. |
| Router and shared experts | 200 | Reuse F32 routing and Q8_0 shared projections. |
| Routed experts | 120 | Read only selected expert slices. Bind IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S and IQ3_XXS by role, dtype and shape. Cover `[256, 512, 2048]` and `[256, 2048, 512]` expert banks and charge actual packed bytes. |
| GDN and attention | 270 | Reuse BF16 and F32 readers. Route Q4_K, Q5_K, Q6_K and IQ4_XS to packed projections. IQ4_XS uses rank-two dispatch. Preserve GDN recurrence and attention cache behavior. |
| QSA indexer and PLE projections | 46 | Reuse BF16 projections and F32 norms. Bind PLE key and value as BF16. |

## First consuming check

Add one model-free Windows CPU test, `mixed_split_cpu_admission`, under the
existing Qwen4 split tests. Use two tiny pinned GGUF parts with BF16 token and
PLE rows, a Q6_K head, an IQ3_XXS expert row, a rank-two IQ4_XS projection and
one skipped MTP span. Require exact BF16 lookup bits and packed outputs against
ggml `59b716523f1ba73be12a9f0f51eb4c072b7fa523`. Test duplicate requests and
record row and expert read counters. After a pathname replacement, verify
reads still use the authenticated file. Use separately pinned negative cases
for wrong digest, wrong slot dtype or shape, malformed split, overlapping or
truncated MTP span and out-of-range row. Require refusals before the affected
weight read or allocation.

| Budget | Tiny test | Full candidate accounting |
| --- | --- | --- |
| Disk | 64 KiB of fixture files | 56,498,831,840 bytes for the pair before scratch and filesystem reserve. |
| Startup I/O | 128 KiB for authentication and directory reads | 56,509,838,784 logical bytes for hashing once and reading both directories. Meter fixed-weight initialization, subsequent demand reads and OS cache effects separately. |
| Memory | 8 MiB for admission and execution buffers | Keep the existing 5 GiB Windows Job cap. Fixed storage is 1,914,040,832 bytes before temporary copies. Count selected packed experts, decoded rows, committed and tentative caches, and workspace. Measure Job peak commit and process working set. |

After the tiny check, bind a full Windows CPU run to both authenticated files
and the exact loader build, qualify numerical parity and reset, and apply the
sealed holdout protocol. Ternary storage follows successful mixed-format
qualification. CUDA remains held.

---
AI-edited: 2026-12-06 | agent=Codex/root | task=closeout | change=record the mixed-format CPU admission contract
