<p align="center">
  <img src="https://user-images.githubusercontent.com/61057666/169029838-74df663d-2e62-4d77-bdff-b43f7d63f00f.png" width="100%" />
</p>

<p align="center"><sub><code>↑ the stack everyone imports</code> &nbsp;&nbsp; <code>↓ what's underneath it</code></sub></p>

<p align="center">
  <a href="https://github.com/TryingtobeingNikhil/vLLM_Inference_Engine">
    <img src="./assets/hero.svg" width="100%" alt="A terminal sends an inference request to PageServe asking who Nikhil is. The answer streams back token by token while a paged KV cache fills up beside it." />
  </a>
</p>

<p align="center"><i>Every project here started the same way: I was using something I couldn't explain, and it bothered me.<br/>So I rebuilt it, measured it, and wrote down what broke.</i></p>

<br/>

### `$ pip uninstall`

```diff
@@ requirements.txt, rewritten by hand @@

- from vllm import LLM
+ PageServe            # continuous batching, paged KV cache, CPU swap

- import torch
+ RLForge              # tensors, autograd, optimizers, then PPO. C++20, zero deps

- from langchain.agents import *
+ HiveMind             # five agents that re-research their own weak spots

- import pinecone
+ Vectorless-RAGs      # retrieval by tree traversal, no embeddings at all

- from transformers import GPT2LMHeadModel
+ AttentionIsALLICode  # the whole transformer, by hand

- ctrl+f "token"       # 847 matches
+ CodeLens             # search by intent, fully offline
```

<br/>

### `$ ls ~/projects`

<p align="center">
  <a href="https://github.com/TryingtobeingNikhil/vLLM_Inference_Engine"><img src="./assets/card-pageserve.svg" width="49%" alt="PageServe" /></a>
  <a href="https://github.com/TryingtobeingNikhil/RLForge"><img src="./assets/card-rlforge.svg" width="49%" alt="RLForge" /></a>
  <a href="https://github.com/TryingtobeingNikhil/HiveMind"><img src="./assets/card-hivemind.svg" width="49%" alt="HiveMind" /></a>
  <a href="https://github.com/TryingtobeingNikhil/CodeLens"><img src="./assets/card-codelens.svg" width="49%" alt="CodeLens" /></a>
  <a href="https://github.com/TryingtobeingNikhil/Vectorless-RAGs"><img src="./assets/card-vectorless.svg" width="49%" alt="Vectorless RAGs" /></a>
  <a href="https://github.com/TryingtobeingNikhil/AttentionIsALLICode"><img src="./assets/card-attention.svg" width="49%" alt="AttentionIsALLICode" /></a>
</p>

<p align="center"><sub>
  live &nbsp;→&nbsp;
  <a href="https://pageserve-phi.vercel.app">pageserve</a> &nbsp;·&nbsp;
  <a href="https://rl-forge.vercel.app">rlforge</a> &nbsp;·&nbsp;
  <a href="https://youtu.be/d2I2omkHVLE">codelens demo</a>
  &nbsp;&nbsp;|&nbsp;&nbsp; also &nbsp;→&nbsp;
  <a href="https://github.com/TryingtobeingNikhil/dermavision">dermavision</a> &nbsp;·&nbsp;
  <a href="https://github.com/TryingtobeingNikhil/Second-Brain-Debugger">second-brain-debugger</a>
</sub></p>

<details>
<summary><b><code>$ cat build-notes.md</code></b> &nbsp;<sub>the problem, the build, and the one decision that mattered</sub></summary>
<br/>

**PageServe.** Serve requests one at a time and everyone behind the first one waits. The model isn't slow, the queue is. So: continuous batching, a paged KV cache, separate prefill and decode budgets, and CPU swap when memory runs out, built in 11 phases and written up as it happened. *The decision:* paging the KV cache. Fixed-size blocks mean a request that doesn't fit gets swapped out instead of crashing the server, the same trade an OS makes with memory. **Mean TTFT 1,418 → 20.9 ms at 4 concurrent requests, 26.5% lower wall-clock than sequential.** [Read the build series ↗](https://x.com/GonnabeNikhil/articles)

**RLForge.** Every RL tutorial starts with `import torch`. I wanted to know what's left if you can't. A tensor engine, autograd and optimizers from scratch, then Q-learning, DQN and PPO on top. **148/148 tests, GridWorld eval return −100 → 3 (optimal), zero runtime dependencies.**

**HiveMind.** Standard RAG retrieves once and answers. No critique, no "did I actually answer this?" Planner → Researcher → Critic → Writer → Evaluator, and if confidence is too low it finds the gaps and researches only what's missing. *The decision:* confidence is the mean retrieval score, not self-reported by the LLM. LLMs hallucinate confidence. Math doesn't. FastAPI, Redis task queue, ChromaDB, OpenTelemetry tracing, SSE streaming of pipeline state.

**CodeLens.** You know there's *some* function that refreshes JWTs, but `ctrl+f "token"` returns 847 matches. AST chunking with tree-sitter, 768-dim local embeddings via Ollama, natural-language query → ranked results → one click to the line. No internet, no API keys. **9K+ chunks, sub-10ms lookup, reindexes on save.**

**Vectorless RAGs.** LLM-guided tree traversal instead of similarity search. Works well on structured, domain-specific corpora; degrades on ambiguous queries where dense retrieval has a real edge. *Half the RAG stacks I see are a vector DB cosplaying as a product requirement.*

**AttentionIsALLICode.** A GPT-style character-level LM in raw PyTorch on Tiny Shakespeare: multi-head self-attention, causal masking, positional encoding, residuals, layer norm, custom training loop.

</details>

<details>
<summary><b><code>$ ls ~/projects/archive</code></b> &nbsp;<sub>PEGASUS + LoRA · Pruned U-Net</sub></summary>
<br/>

**[PEGASUS + LoRA](https://github.com/TryingtobeingNikhil/pegasus-lora-efficient-summarization)** · LoRA adapters via PEFT on XSum. r=16 was the sweet spot: lower lost ROUGE, higher approached full fine-tuning cost. Full fine-tuning produced word salad on unseen domains; LoRA didn't. **767M → 1.57M trainable params (−99.8%), 27× faster training.**

**[Pruned U-Net](https://github.com/TryingtobeingNikhil/Pruned-UNet-Biomedical-Segmentation)** · IIT Kharagpur research collaboration. Structured channel pruning: IoU held flat until ~96% reduction, then fell off a cliff. There's a wide safe window most implementations never explore. **−97.3% params, −92% FLOPs, IoU > 0.95 on MoNuSeg.**

</details>

<br/>

### `$ git log --oneline --author=nikhil`

```
a3f9c21 (HEAD -> main) building PageServe in public: 11 phases, 20 articles so far
7be1d04 HireBuddy, SWE (ML): resume scoring, +35% precision, 10K+ resumes/day
5d20e9b found DevPath: developer roadmaps broken into daily tasks
19ad5f3 SIH 2024 finalist: explainable hospital queue model, −28% predicted wait
e07b6c2 IIIT Delhi 2023 finalist: ResNet50, 94% acc, −30% train time
0000001 init: BIT Mesra · Codeforces Specialist 1400+
```

<sub>&nbsp;↳ <a href="https://www.hirebuddy.net">hirebuddy</a> · <a href="https://dev-path.site">devpath</a> · <a href="https://x.com/GonnabeNikhil/articles">the articles</a></sub>

<br/>

### `$ cat ~/.stack`

```yaml
core:       python · c++20 · typescript · pytorch · huggingface · scikit-learn
inference:  continuous batching · paged kv cache · pruning · onnx · ollama
llm / rag:  langgraph · peft · lora · chromadb · faiss · groq
eval / obs: ragas · langsmith · opentelemetry
ship:       fastapi · docker · aws · redis · sql
```

<br/>

<p align="center">
  <code>open to ML internships & full-time roles</code> &nbsp;·&nbsp; <code>jaipur, india</code>
</p>

<p align="center">
  <a href="https://tryingtobenikhil.space">portfolio</a> &nbsp;·&nbsp;
  <a href="https://x.com/GonnabeNikhil">x</a> &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/nikhil-mourya-36913a300/">linkedin</a> &nbsp;·&nbsp;
  <a href="mailto:tsmftxnikhil14@gmail.com">email</a>
</p>

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=TryingtobeingNikhil&color=d08a4e&style=flat-square&label=requests+served" alt="profile views" />
</p>

<p align="center"><sub><i>P.S. If you've read this far, either my SEO worked or you're genuinely curious. Either way, hi, let's talk.</i></sub></p>

<p align="center"><code>&lt;|endoftext|&gt;</code></p>
