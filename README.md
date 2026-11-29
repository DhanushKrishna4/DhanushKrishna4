<a href="https://dhanushkrishna4.github.io/">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/DhanushKrishna4/DhanushKrishna4/landscape/header-still.webp">
    <img src="https://raw.githubusercontent.com/DhanushKrishna4/DhanushKrishna4/landscape/header.webp" width="100%" alt="Dhanush Krishna. Machine learning and cybersecurity. Behind the name, the loss landscape of a small neural network trained today, with light running down the paths gradient descent takes across it.">
  </picture>
</a>

<p align="center">
  <a href="https://dhanushkrishna4.github.io/"><b>Portfolio</b></a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="https://www.linkedin.com/in/dhanushkrishna0611/">LinkedIn</a>&nbsp;&nbsp;·&nbsp;&nbsp;<a href="mailto:dhanushk0611@gmail.com">Email</a>
</p>

I'm a Computer Science graduate from BITS Pilani Dubai, based in Abu Dhabi. I build machine learning and systems software from the bottom up, then check it against an independent reference. All eight projects below run in your browser, and each project's picture is that project's own output.

The header is drawn again every night. A workflow in this repository trains a new 16-layer network, works out its loss at 400,000 points on a plane through its weights, and runs 3.2 million gradient descents across them. The light moving through it follows real descent paths.

## Machine learning

<a href="https://dhanushkrishna4.github.io/Forge/"><img src="assets/forge.png" width="100%" alt="Forge: a deep-learning framework with its own autodiff, and a compiler from training steps to WebGPU kernels. One training step: 256 nodes become 86 WGSL kernels; 88 nodes fused, 35,912 bytes of scratch reused; checked against PyTorch, which it never imports. Picture: Forge's own training run on two spirals, its loss curves and its class probability over the plane."></a>

[Run Forge in your browser](https://dhanushkrishna4.github.io/Forge/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Forge)

<a href="https://dhanushkrishna4.github.io/Meridian/"><img src="assets/meridian.png" width="100%" alt="Meridian: observation alone can't tell three causal stories apart; one experiment can. PC-stable finds X — Y — Z with directions unknown; Meridian chooses the experiment do(Y = −1.11) with 100 outcomes; afterwards the support is 1 against 10^-71 and 10^-89, and the winner is the graph that generated the data."></a>

[Run Meridian in your browser](https://dhanushkrishna4.github.io/Meridian/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Meridian)

<a href="https://dhanushkrishna4.github.io/Mycelium/"><img src="assets/mycelium.png" width="100%" alt="Mycelium: every cell runs the same tiny network, and together they grow a rosette and grow it back after it is cut in half. Picture: the trained model's actual 32 by 32 output at steps 4, 32, 64 and 256, then with its right half erased, then at steps 268, 316 and 512."></a>

[Run Mycelium in your browser](https://dhanushkrishna4.github.io/Mycelium/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Mycelium)

<a href="https://dhanushkrishna4.github.io/Posterior/"><img src="assets/posterior.png" width="100%" alt="Posterior: a probabilistic programming engine with its own NUTS sampler, which says so when an answer can't be trusted. On Neal's funnel the centred version has 21 divergences and is flagged unreliable; the non-centred version has none and recovers a standard deviation of 2.95 against a true 3."></a>

[Run Posterior in your browser](https://dhanushkrishna4.github.io/Posterior/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Posterior)

## Systems

<a href="https://dhanushkrishna4.github.io/Loom/"><img src="assets/loom.png" width="100%" alt="Loom: a Rust engine that runs Qwen2.5-0.5B from its raw GGUF file, in your browser, with no ML libraries. Quantised weights unpacked bit-exactly against ggml; token IDs match Hugging Face; layers match PyTorch. Picture: every one of the model's 336 attention heads at every token of a real generation."></a>

[Run Loom in your browser](https://dhanushkrishna4.github.io/Loom/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Loom)

<a href="https://dhanushkrishna4.github.io/Escapement/"><img src="assets/escapement.png" width="100%" alt="Escapement: Raft inside a simulator that owns time, the network and every random number, so any failure replays exactly. Picture: five nodes' logs before, during and after a network split; 1,190 safety checks, 0 violations, and a linearizable client history."></a>

[Run Escapement in your browser](https://dhanushkrishna4.github.io/Escapement/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Escapement)

<a href="https://dhanushkrishna4.github.io/Orrery/"><img src="assets/orrery.png" width="100%" alt="Orrery: a SQL engine with a cost-based optimizer, a Parquet reader and vectorized operators, written from the parser up, with zero dependencies in the engine crate. Picture: its own plan for a three-table join over 1,000,000 rows, run in 169 ms, with each operator's rows and time."></a>

[Run Orrery in your browser](https://dhanushkrishna4.github.io/Orrery/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Orrery)

<a href="https://dhanushkrishna4.github.io/Lucida/"><img src="assets/lucida.png" width="100%" alt="Lucida: a physically based path tracer in WebGPU, checked against its own independent CPU renderer. Picture: its render of a glass box at 16,384 samples per pixel, and the same scene from both renderers, which differ by 0.0046 times the Monte Carlo noise floor."></a>

[Run Lucida in your browser](https://dhanushkrishna4.github.io/Lucida/) &nbsp;·&nbsp; [Source](https://github.com/DhanushKrishna4/Lucida)

<details>
<summary><b>How each project is checked</b></summary>
<br>

- **Forge:** gradients and whole training steps compared with PyTorch in a development-only test; compiled plans replayed against the plain interpreter.
- **Meridian:** exact fixtures for the equivalence puzzle, and discovery compared with external reference implementations in an optional native suite.
- **Mycelium:** native and browser runs compared for numerical parity; growth, persistence and repair scored for every model, including the ones that fail.
- **Posterior:** samplers compared with exact answers and independent references, with failed runs kept in the results.
- **Loom:** dequantisation bit-exact with ggml, token IDs identical to Hugging Face's, every layer compared with PyTorch.
- **Escapement:** safety invariants checked after every simulated event, client histories checked for linearizability, and a fuzzer that shrinks each failure it finds into a test that replays it.
- **Orrery:** a 938-query corpus run nine ways and tested differentially against SQLite, with benchmarks against sql.js in the same browser tab.
- **Lucida:** the white furnace test, chi-squared checks that each sampler matches its density, and an independent CPU renderer to compare against.

</details>

<details>
<summary><b>Also built</b></summary>
<br>

| Project | What it is |
| :--- | :--- |
| [Nexus](https://github.com/DhanushKrishna4/Nexus) | A private, self-hosted AI workbench, from my cybersecurity internship at exida Middle East |
| [VoiceGuide AI](https://github.com/DhanushKrishna4/VoiceGuideAI) | A voice-driven travel planner in 15+ languages, built in a team of five |
| [URL Shortener](https://github.com/DhanushKrishna4/URL-Shortener) | Short links with click counts, as a FastAPI service |
| [Stock Dashboard](https://github.com/DhanushKrishna4/Stock-Dashboard) | Price history and charts for any stock ticker |
| [AI Summarizer](https://github.com/DhanushKrishna4/AI-Summarizer) | Three-point summaries of a PDF |
| [Price Tracker](https://github.com/DhanushKrishna4/Price-Tracker) | Watches a product page for price drops |

</details>

---

**Open to software, machine learning and data roles.** [Get in touch](mailto:dhanushk0611@gmail.com), or see more on [my portfolio](https://dhanushkrishna4.github.io/).

<sub>The pictures above are drawn by the code in [tools](tools), from each project's own runs; the header by [a nightly workflow](.github/workflows/landscape.yml).</sub>
