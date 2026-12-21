"""LLM Fine-Tuning Frameworks Directory - curated registry.

A catalog of tools for fine-tuning and post-training large language models:
end-to-end frameworks and libraries, RLHF/alignment toolkits, distributed-
training infrastructure, no-code/GUI trainers, and managed fine-tuning services.
Entries are public projects/products catalogued with links - no third-party code
is vendored here.

Each entry records: name, organization, category, primary language, a short note
on supported methods (LoRA/QLoRA/full/DPO/RLHF/...), whether it is open-source,
license, and a link. Specs reflect public info at time of writing - verify
against the source. Curation is best-effort and community-correctable via PRs;
uncertain fields are omitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Category(Enum):
    framework = "framework"
    rl_alignment = "rl_alignment"
    scaling = "scaling"
    no_code = "no_code"
    managed = "managed"

    @property
    def label(self) -> str:
        return {
            "framework": "Fine-Tuning Frameworks & Libraries",
            "rl_alignment": "RLHF / Alignment",
            "scaling": "Distributed-Training Infrastructure",
            "no_code": "No-Code / GUI Trainers",
            "managed": "Managed Fine-Tuning Services",
        }[self.value]


@dataclass(frozen=True)
class Tool:
    name: str
    org: str
    category: Category
    language: str
    license: str               # "proprietary" for managed-only services
    methods: str = ""          # e.g. "LoRA, QLoRA, full, DPO"
    open_source: bool = False
    repo: str = ""
    homepage: str = ""
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Registry - curated, public fine-tuning tools (links only; no code vendored).
# ---------------------------------------------------------------------------
TOOLS: list[Tool] = [
    # --- Frameworks & libraries ---
    Tool("Axolotl", "Axolotl AI", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full, DPO/ORPO", open_source=True,
         repo="https://github.com/axolotl-ai-cloud/axolotl",
         note="Config-driven fine-tuning for many model families.",
         tags=("yaml-config", "popular")),
    Tool("Unsloth", "Unsloth AI", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA (2-5x faster, less VRAM)", open_source=True,
         repo="https://github.com/unslothai/unsloth",
         note="Memory- and speed-optimized fine-tuning with custom kernels.",
         tags=("fast", "low-vram")),
    Tool("LLaMA-Factory", "hiyouga", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full, DPO, PPO, KTO", open_source=True,
         repo="https://github.com/hiyouga/LLaMA-Factory",
         note="Unified fine-tuning for 100+ models, with a web UI.",
         tags=("many-models", "webui")),
    Tool("torchtune", "PyTorch", Category.framework, "Python", "BSD-3-Clause",
         methods="LoRA, QLoRA, full", open_source=True,
         repo="https://github.com/pytorch/torchtune",
         note="Native-PyTorch library for authoring fine-tuning recipes.",
         tags=("pytorch", "recipes")),
    Tool("LitGPT", "Lightning AI", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full, pretrain", open_source=True,
         repo="https://github.com/Lightning-AI/litgpt",
         note="20+ LLMs to pretrain/finetune/deploy from the command line.",
         tags=("lightning", "from-scratch")),
    Tool("XTuner", "InternLM / OpenMMLab", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full (text + VLM)", open_source=True,
         repo="https://github.com/InternLM/xtuner",
         note="Efficient toolkit incl. multimodal fine-tuning.",
         tags=("multimodal",)),
    Tool("ms-swift", "ModelScope (Alibaba)", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full, DPO, PPO (text + multimodal)", open_source=True,
         repo="https://github.com/modelscope/ms-swift",
         note="Fine-tune 400+ LLMs/MLLMs.",
         tags=("multimodal", "many-models")),
    Tool("Oumi", "Oumi", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full, pretrain", open_source=True,
         repo="https://github.com/oumi-ai/oumi",
         note="End-to-end platform for building foundation models.",
         tags=("end-to-end",)),
    Tool("PEFT", "Hugging Face", Category.framework, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, IA3, prefix/prompt tuning", open_source=True,
         repo="https://github.com/huggingface/peft",
         note="The standard parameter-efficient fine-tuning library.",
         tags=("library", "adapters")),
    Tool("mistral-finetune", "Mistral AI", Category.framework, "Python", "Apache-2.0",
         methods="LoRA", open_source=True,
         repo="https://github.com/mistralai/mistral-finetune",
         note="Official lightweight LoRA fine-tuning for Mistral models.",
         tags=("mistral", "lora")),
    Tool("nanoGPT", "Andrej Karpathy", Category.framework, "Python", "MIT",
         methods="full (train from scratch)", open_source=True,
         repo="https://github.com/karpathy/nanoGPT",
         note="Minimal, hackable GPT training repo - great for learning.",
         tags=("minimal", "educational")),

    # --- RLHF / alignment ---
    Tool("TRL", "Hugging Face", Category.rl_alignment, "Python", "Apache-2.0",
         methods="SFT, DPO, GRPO, PPO, reward modeling", open_source=True,
         repo="https://github.com/huggingface/trl",
         note="Transformer Reinforcement Learning - post-training library.",
         tags=("dpo", "grpo", "ppo")),
    Tool("OpenRLHF", "OpenRLHF", Category.rl_alignment, "Python", "Apache-2.0",
         methods="PPO, GRPO, DPO, reward modeling (Ray + vLLM)", open_source=True,
         repo="https://github.com/OpenRLHF/OpenRLHF",
         note="High-performance RLHF framework at scale.",
         tags=("ray", "scale")),
    Tool("veRL", "ByteDance Seed", Category.rl_alignment, "Python", "Apache-2.0",
         methods="PPO, GRPO, reinforce++ (HybridFlow)", open_source=True,
         repo="https://github.com/volcengine/verl",
         note="Volcano Engine RL framework for LLMs.",
         tags=("rl", "hybridflow")),
    Tool("trlX", "CarperAI", Category.rl_alignment, "Python", "MIT",
         methods="PPO, ILQL", open_source=True,
         repo="https://github.com/CarperAI/trlx",
         note="Distributed RLHF (earlier-generation).",
         tags=("rlhf",)),

    # --- Distributed-training infrastructure ---
    Tool("DeepSpeed", "Microsoft", Category.scaling, "Python/C++", "Apache-2.0",
         methods="ZeRO, offload (training optimization)", open_source=True,
         repo="https://github.com/deepspeedai/DeepSpeed",
         note="Memory/throughput optimizations powering large-scale training.",
         tags=("zero", "offload")),
    Tool("Megatron-LM", "NVIDIA", Category.scaling, "Python", "Other (NVIDIA)",
         methods="tensor/pipeline/sequence parallel", open_source=True,
         repo="https://github.com/NVIDIA/Megatron-LM",
         note="Large-scale transformer training with model parallelism.",
         tags=("model-parallel", "nvidia")),
    Tool("Colossal-AI", "HPC-AI Tech", Category.scaling, "Python", "Apache-2.0",
         methods="parallelism + memory optimization", open_source=True,
         repo="https://github.com/hpcaitech/ColossalAI",
         note="Toolkit to make large-model training cheaper/faster.",
         tags=("parallel", "efficient")),

    # --- No-code / GUI trainers ---
    Tool("AutoTrain Advanced", "Hugging Face", Category.no_code, "Python", "Apache-2.0",
         methods="LoRA, full (UI/CLI)", open_source=True,
         repo="https://github.com/huggingface/autotrain-advanced",
         note="No-code training for LLMs and other modalities.",
         tags=("no-code", "ui")),
    Tool("H2O LLM Studio", "H2O.ai", Category.no_code, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full, DPO (GUI)", open_source=True,
         repo="https://github.com/h2oai/h2o-llmstudio",
         note="Framework + no-code GUI for fine-tuning LLMs.",
         tags=("gui", "no-code")),
    Tool("Ludwig", "Ludwig (LF AI & Data)", Category.no_code, "Python", "Apache-2.0",
         methods="LoRA, QLoRA, full (declarative YAML)", open_source=True,
         repo="https://github.com/ludwig-ai/ludwig",
         note="Declarative, low-code framework for building/tuning models.",
         tags=("declarative", "low-code")),
    Tool("Kiln", "Kiln AI", Category.no_code, "Python/TS", "MIT",
         methods="fine-tuning + evals (desktop app)", open_source=True,
         repo="https://github.com/Kiln-AI/Kiln",
         note="Desktop app for datasets, fine-tuning, and evals.",
         tags=("desktop", "datasets")),

    # --- Managed fine-tuning services ---
    Tool("OpenAI Fine-tuning", "OpenAI", Category.managed, "-", "proprietary",
         methods="SFT, DPO, RFT (hosted)",
         homepage="https://platform.openai.com/docs/guides/fine-tuning",
         note="Managed fine-tuning for OpenAI models.", tags=("hosted",)),
    Tool("Together Fine-tuning", "Together AI", Category.managed, "-", "proprietary",
         methods="LoRA, full (hosted)",
         homepage="https://docs.together.ai/docs/fine-tuning-overview",
         note="Managed fine-tuning for open models with serving.", tags=("hosted", "open-models")),
    Tool("Predibase", "Predibase", Category.managed, "-", "proprietary",
         methods="LoRA, reinforcement fine-tuning (hosted)",
         homepage="https://predibase.com",
         note="Managed fine-tuning + serving (built on Ludwig/LoRAX).",
         tags=("hosted", "lorax")),
    Tool("Lamini", "Lamini", Category.managed, "-", "proprietary",
         methods="tuning + memory tuning (hosted)",
         homepage="https://www.lamini.ai",
         note="Enterprise LLM fine-tuning platform.", tags=("enterprise", "hosted")),
    Tool("Google Vertex AI Tuning", "Google", Category.managed, "-", "proprietary",
         methods="supervised tuning, distillation (hosted)",
         homepage="https://cloud.google.com/vertex-ai/generative-ai/docs/models/tune-models",
         note="Managed tuning for Gemini and open models on Vertex.", tags=("gcp", "hosted")),
]
