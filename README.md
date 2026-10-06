<p align="center">
  <img src="https://user-images.githubusercontent.com/61057666/169029838-74df663d-2e62-4d77-bdff-b43f7d63f00f.png" width="100%" />
</p>

<h1 align="center">Nikhil Mourya</h1>
<p align="center"><b>ML Engineer · LLM Inference · Multi-Agent Systems</b></p>
<p align="center"><i>I build the parts of AI most people import.</i></p>

---

Every project here started the same way: I was using something I couldn't explain, and it bothered me. So I rebuilt it, measured it, and wrote down what broke. Inference engines, autograd, attention, retrieval. Underneath all of it is one question: *what is this abstraction hiding, and what does it cost?*

---

BIT Mesra, studying what doesn't fit in a lecture hall.

---

```
building  : PageServe, a vLLM-style inference engine
focus     : LLM inference · multi-agent systems · RAG pipelines · production ML
writing   : 20 build-along articles on inference and RL
currently : open to ML internships & full-time opportunities
location  : Jaipur, India
cf        : Specialist 1400+
```

---

## What I Actually Build

| Project | The Question I Was Answering | Result |
|---|---|---|
| [PageServe](https://github.com/TryingtobeingNikhil/vLLM_Inference_Engine) | What does an inference server do between your request and the first token? | Time to first token 1,418 → 20.9 ms under 4-way load · [Live ↗](https://pageserve-phi.vercel.app) |
| [RLForge](https://github.com/TryingtobeingNikhil/RLForge) | Can I get to PPO without linking a single library? | C++20, own autograd, 148/148 tests, zero dependencies · [Live ↗](https://rl-forge.vercel.app) |
| [HiveMind](https://github.com/TryingtobeingNikhil/HiveMind) | Can a research system know when its own answer isn't good enough, and fix it? | 5-agent pipeline, autonomous eval loop, deterministic confidence scoring |
| [CodeLens](https://github.com/TryingtobeingNikhil/CodeLens) | Can you search a codebase by intent, not keywords, fully offline? | VS Code extension, AST chunking, 9K+ chunks, sub-10ms search · [Demo ↗](https://youtu.be/d2I2omkHVLE) |
| [Vectorless RAGs](https://github.com/TryingtobeingNikhil/Vectorless-RAGs) | Is a vector database a requirement or just a habit? | Full retrieval pipeline, zero embeddings, zero vector DB |
| [PEGASUS + LoRA](https://github.com/TryingtobeingNikhil/pegasus-lora-efficient-summarization) | Can you fine-tune a 767M model on a student budget? | 99.8% param reduction, 27× faster training |
| [Pruned U-Net](https://github.com/TryingtobeingNikhil/Pruned-UNet-Biomedical-Segmentation) | How much of a segmentation model is actually load-bearing? | 97.3% params removed, IoU > 0.95 held · IIT Kharagpur |
| [AttentionIsALLICode](https://github.com/TryingtobeingNikhil/AttentionIsALLICode) | Do I actually understand attention, or just import it? | Full GPT-style LM, zero frameworks |

Also: [DermaVision](https://github.com/TryingtobeingNikhil/dermavision) (7-class skin lesion classifier) · [Second Brain Debugger](https://github.com/TryingtobeingNikhil/Second-Brain-Debugger) (6-stage code review pipeline)

---

## Projects

### ⚡ PageServe · vLLM-style Inference Engine
*Building now · [GitHub](https://github.com/TryingtobeingNikhil/vLLM_Inference_Engine) · [Live demo ↗](https://pageserve-phi.vercel.app)*

**The problem:** Serve requests one at a time and everyone behind the first one waits for it to finish. The model isn't slow. The queue is.

**What I built:** An inference engine with continuous batching, a paged KV cache, separate prefill and decode budgets, and CPU swap when memory runs out. Built in 11 phases, each one written up as it happened.

**The key decision:** Paging the KV cache. Fixed-size blocks mean a request that doesn't fit gets swapped out instead of crashing the server, the same trade an operating system makes with memory.

**Results:** Mean time to first token 1,418 ms → 20.9 ms at 4 concurrent requests (−98.5%) · 26.5% lower wall-clock latency than sequential serving

`Python` `PyTorch` `Continuous Batching` `Paged KV Cache`

[→ View Repository](https://github.com/TryingtobeingNikhil/vLLM_Inference_Engine) · [→ Read the build series](https://x.com/GonnabeNikhil/articles)

---

### 🎮 RLForge · Reinforcement Learning in C++20
*[GitHub](https://github.com/TryingtobeingNikhil/RLForge) · [Live demo ↗](https://rl-forge.vercel.app)*

**The problem:** Every RL tutorial starts with `import torch`. I wanted to know what's left if you can't.

**What I built:** A tensor engine, autograd, and optimizers from scratch, then Q-learning, DQN, and PPO on top. Zero runtime dependencies.

**Results:** 148/148 tests passing · GridWorld eval return −100 → 3 (optimal)

`C++20` `Autograd` `Q-learning` `DQN` `PPO`

[→ View Repository](https://github.com/TryingtobeingNikhil/RLForge)

---

### 🧠 HiveMind · Autonomous Deep Research System
*May 2026 · [GitHub](https://github.com/TryingtobeingNikhil/HiveMind)*

**The problem:** Standard RAG retrieves once and answers. No quality check, no critique, no "did I actually answer this?", just one pass and a confident-sounding response.

**What I built:** A 5-agent pipeline: Planner → Researcher → Critic → Writer → Evaluator. It breaks a query into tasks, retrieves evidence via ChromaDB with cosine reranking, critiques the findings, writes a structured report, then checks whether confidence is high enough. If not, it finds the gaps and loops, researching only what's missing.

**The key decision:** Confidence is the mean vector retrieval score, not self-reported by the LLM. LLMs hallucinate confidence. Math doesn't.

**Infra:** asyncio.Lock for single-threaded LLM execution · Docker Compose (FastAPI + Redis task queue + ChromaDB + OpenTelemetry tracing) · SSE streaming for real-time pipeline state

`Python` `FastAPI` `ChromaDB` `Redis` `OpenTelemetry` `Groq` `Ollama` `Docker`

[→ View Repository](https://github.com/TryingtobeingNikhil/HiveMind)

---

### 🔍 CodeLens · Offline Semantic Code Search (VS Code Extension)
*Apr 2026 · [GitHub](https://github.com/TryingtobeingNikhil/CodeLens) · [Demo ↗](https://youtu.be/d2I2omkHVLE)*

**The problem:** You join a large codebase. You know there's *some* function that handles JWT token refresh, but `Ctrl+F "token"` returns 847 matches. Traditional search matches text, not intent.

**What I built:** A fully offline VS Code extension that indexes your codebase with AST-based chunking (tree-sitter) and 768-dim embeddings via Ollama. Natural language query → ranked results → one-click jump to the exact line. No internet, no API keys, no cloud.

**Results:** 9K+ chunks indexed · sub-10ms lookup · auto-reindexes on file save · optional Mistral 7B explain mode

`Python` `TypeScript` `FastAPI` `tree-sitter` `Ollama` `VS Code API`

[→ View Repository](https://github.com/TryingtobeingNikhil/CodeLens) · [→ Watch Demo](https://youtu.be/d2I2omkHVLE)

---

### 🌲 Vectorless RAGs
*Ongoing · [GitHub](https://github.com/TryingtobeingNikhil/Vectorless-RAGs)*

**The problem:** Vector databases have become the default assumption in RAG. I wanted to know if that default is load-bearing or just conventional.

**What I built:** A full RAG pipeline using LLM-guided tree traversal. No embeddings, no vector index, no similarity search. Works well on structured, domain-specific corpora; degrades on ambiguous queries where dense retrieval has a real advantage.

*Half the RAG stacks I see are a vector DB cosplaying as a product requirement.*

`Python` `Ollama` `LLaMA 3` `Tree Traversal` `Streamlit`

[→ View Repository](https://github.com/TryingtobeingNikhil/Vectorless-RAGs)

---

<details>
<summary><b>Earlier work</b> · PEGASUS + LoRA, Pruned U-Net, AttentionIsALLICode</summary>
<br>

### 📝 PEGASUS + LoRA · Efficient Summarization
*Feb 2026 · [GitHub](https://github.com/TryingtobeingNikhil/pegasus-lora-efficient-summarization)*

LoRA adapters via HuggingFace PEFT on BBC XSum. Rank (r=16) was the critical decision: lower ranks lost ROUGE, higher ranks approached full fine-tuning cost. Full fine-tuning produced word salad on unseen domains. LoRA didn't.

**Results:** 767M → 1.57M trainable parameters (99.8% reduction) · 27× faster training (260s → 9.5s)

### 🧬 Pruned U-Net · Biomedical Segmentation
*Mar 2025 · IIT Kharagpur research collaboration · [GitHub](https://github.com/TryingtobeingNikhil/Pruned-UNet-Biomedical-Segmentation)*

Structured magnitude pruning over channels, not individual weights. The finding: IoU held flat until about 96% reduction, then dropped sharply. There's a wide safe compression window most implementations never explore.

**Results:** 97.3% parameter reduction · 92% FLOPs reduction · IoU > 0.95 on MoNuSeg

### 🔤 AttentionIsALLICode · GPT from Scratch
*Oct 2025 · [GitHub](https://github.com/TryingtobeingNikhil/AttentionIsALLICode)*

A GPT-style character-level language model in raw PyTorch, trained on Tiny Shakespeare: multi-head self-attention, causal masking, positional encoding, residuals, layer norm, and a custom training loop.

</details>

---

## Production Experience

**Software Engineer, Machine Learning · [HireBuddy](https://www.hirebuddy.net)** *(May 2025 – Nov 2025)*

Built ML infrastructure from zero: an India-specific resume scoring system on transformer embeddings and RAG, improving shortlist precision by 35% over the keyword-matching baseline and cutting chain latency by 28%. Evaluation with RAGAS and LangSmith. FastAPI + Docker on AWS serving 10K+ resumes/day.

**Founder · [DevPath](https://dev-path.site)**

A learning platform for developers, built solo: curated roadmaps broken into focused daily tasks.

---

## Writing

I write up each project as I build it, bugs included. 20 articles so far across the inference and RL series.

[→ Read on X](https://x.com/GonnabeNikhil/articles) · [→ More on my site](https://tryingtobenikhil.space)

---

## Hackathons

**Smart India Hackathon 2024 · Finalist**
ML-based hospital queue prioritization, 28% predicted wait time reduction. The constraint that made it interesting: the model had to be explainable to non-technical hospital staff, not just accurate.

**IIIT Delhi Hackathon 2023 · Finalist**
ResNet50 classifier, 94% accuracy, 30% training time reduction via mixed-precision training. The win came from profiling the data loading bottleneck, not the model itself.

---

## Skills

**Core:** Python · C++20 · TypeScript · PyTorch · HuggingFace · scikit-learn  
**Inference:** Continuous batching · Paged KV cache · Pruning · ONNX · Ollama  
**LLMs & RAG:** LangGraph · PEFT · LoRA · ChromaDB · FAISS · Groq API  
**Eval & Observability:** RAGAS · LangSmith · OpenTelemetry  
**Deployment:** FastAPI · Docker · AWS · Redis · SQL  
**CP:** Codeforces Specialist (1400+) · 200+ problems solved  

---

## Connect

<p align="center">
  <a href="mailto:tsmftxnikhil14@gmail.com">
    <img src="https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white" />
  </a>
  <a href="https://www.linkedin.com/in/nikhil-mourya-36913a300/">
    <img src="https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white" />
  </a>
  <a href="https://tryingtobenikhil.space">
    <img src="https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=vercel&logoColor=white" />
  </a>
  <a href="https://x.com/GonnabeNikhil">
    <img src="https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white" />
  </a>
</p>

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=TryingtobeingNikhil&color=00ff41&style=flat-square&label=Profile+Views" alt="Profile Views">
</p>

<p align="center"><sub>⚡ Open to ML internships & full-time opportunities</sub></p>
<p align="center"><sub><i>P.S. If you've read this far, either my SEO worked or you're genuinely curious. Either way, hi, let's talk.</i></sub></p>
