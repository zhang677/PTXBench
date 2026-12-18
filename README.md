<p align="center">
  <img src="img/ptxbench-logo-v3.png" alt="PTXBench logo" height="64" align="middle">
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2608.17379"><img src="https://img.shields.io/badge/arXiv-2608.17379-b31b1b.svg" alt="Paper"></a>
  <a href="https://zhang677.github.io/blog_md/ptxbench.html"><img src="https://img.shields.io/badge/Blog-ptxbench.html-blue" alt="Blog Post"></a>
  <a href="https://huggingface.co/collections/Genghan/ptxbench-qwen36-27b-sft-series"><img src="https://img.shields.io/badge/🤗-PTXBench-yellow" alt="HuggingFace"></a>
</p>

<div align="center">
    <img src="img/main.png" alt="Method" style="width:85%;">
</div> 


📊 Check the latest results on our [leaderboard](https://zhang677.github.io/ptxbench).

🤝 **We'd love your help growing PTXBench!** We welcome new workloads, models, and support for more GPUs and languages. Contributors whose work is validated will be invited to co-author our future publications. Get in touch with Genghan Zhang at [zgh23@stanford.edu](mailto:zgh23@stanford.edu).

PTXBench contains one GPU profiling service and two ways to run kernel agents:
the multiturn model loop and the coding-agent gateway. Fixit SFT and KernelGen
use the same multiturn runner and prompt registry for source and final evaluation.
This repository gives the experiment process and a small set of runnable examples.

| Directory | Purpose |
| --- | --- |
| `fib-profile/` | GPU profiling service |
| `multiturn/` | Model loop, CUDA/Triton evaluator tests, prompt registry, and runner |
| `ptxbench-eval/` | Coding-agent gateway, launcher, agent images, and examples |
| [`experiments/benchmark/`](experiments/benchmark/) | Modal benchmark scripts |
| `experiments/prepared/configs/` | One multiturn config example |
| `experiments/fixit/` | Failed-kernel repair, reasoning, SFT, serving, evaluation |
| `experiments/kernelgen/` | Correct-kernel reasoning, SFT, serving, evaluation |
| `experiments/shared/` | Run manifests, turn export, and shared training/serving code |

## Collaborators

<p align="left">
  <a href="https://ppl.stanford.edu/" title="Stanford University"><picture><source srcset="img/logos/stanford-white.svg" media="(prefers-color-scheme: dark)"><img src="img/logos/stanford.svg" alt="Stanford University" height="26" align="middle"></picture></a>&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://catalyst.cs.cmu.edu/" title="Carnegie Mellon University"><picture><source srcset="img/logos/cmu-white.svg" media="(prefers-color-scheme: dark)"><img src="img/logos/cmu.svg" alt="Carnegie Mellon University" height="28" align="middle"></picture></a>&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://radixark.ai/" title="RadixArk"><picture><source srcset="img/logos/radixark-white-text.svg" media="(prefers-color-scheme: dark)"><img src="img/logos/radixark.svg" alt="RadixArk" height="30" align="middle"></picture></a>
</p>