# llama-cpp-windows-reasoning-bug
# Reproducing a runaway &lt;think> loop in llama.cpp (Qwen3.5) on Windows CPU-only — root cause, logs, and fix.

**TL;DR:** I built llama.cpp from source on a Windows laptop with no dedicated GPU, ran the Qwen3.5-0.8B reasoning model through the built-in server, and found that without a reasoning token budget set, the model can get stuck in an infinite self-questioning loop and never produce an answer. Setting `--reasoning-budget` fixes it cleanly. Below is the full build process, the bug, and the fix — plus what I learned digging into the upstream GitHub issue tracking this exact problem.

## Why I did this

I wanted to get into AI infrastructure work without going through a formal course — the idea being: find something real, break it, understand why, and document it. llama.cpp is a good target for this because it's the C/C++ inference engine that underlies a huge amount of the local-LLM ecosystem (Ollama and LM Studio both build on it), and it has a large, active contributor base.

I'm on a Lenovo IdeaPad 3, Windows, no dedicated GPU — a fairly under-tested configuration compared to the NVIDIA/Mac setups most contributors use, which made it a decent place to look for real, reproducible issues.

## Building from source (Windows, CPU-only, MSVC)

**Environment:**

- Windows 11
- No dedicated GPU (CPU inference only, AVX2/AVX512 detected)
- Visual Studio Build Tools (MSVC), CMake, Git
- OpenSSL (Win64, full — not "Light") for HTTPS model downloads

**Steps:**

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DOPENSSL_ROOT_DIR="C:\Program Files\OpenSSL-Win64"
cmake --build build --config Release -j
```

One real snag worth documenting: the default CMake configure did not find OpenSSL, and the build silently disabled HTTPS support:

```
Could NOT find OpenSSL, try to set the path to OpenSSL root folder in the system
variable OPENSSL_ROOT_DIR (missing: OPENSSL_CRYPTO_LIBRARY OPENSSL_INCLUDE_DIR)
```

This doesn't fail the build — it just means `llama-cli`/`llama-server` can't download models from Hugging Face later, and the resulting error message is not obvious to a first-time Windows builder:

```
E get_repo_commit: error: HTTPS is not supported. Please rebuild with one of:
  -DLLAMA_BUILD_BORINGSSL=ON
  -DLLAMA_BUILD_LIBRESSL=ON
  -DLLAMA_OPENSSL=ON (default, requires OpenSSL dev files installed)
```

**Fix:** install the full (non-"Light") Win64 OpenSSL build from slproweb.com, point `OPENSSL_ROOT_DIR` at it, and reconfigure. After that, cmake reports:

```
-- Found OpenSSL: ... (found version "4.0.1")
-- OpenSSL found: 4.0.1
```

and the full rebuild succeeds.

## Running the model

```bash
.\build\bin\Release\llama-server.exe -hf ggml-org/Qwen3.5-0.8B-GGUF
```

This downloads the model, starts an OpenAI-compatible server with a built-in web UI, and listens on `http://127.0.0.1:8080`.

## The bug: reasoning loop with no stop condition

Qwen3.5 is a reasoning model — before answering, it generates a `<think>...</think>` block of internal reasoning, then transitions to the actual answer. The `</think>` token is not guaranteed to ever be emitted; it's just another token sampled from a probability distribution at each decode step.

**Test:** sent a single message ("hi how are you", and separately a longer prompt) to a freshly started server with no `--reasoning-budget` flag set.

**Result:** the model entered a loop of repeatedly re-litigating its own reasoning — visibly stuck on phrases like "Wait, one more check... Actually, looking at the content... Wait, I need to check the instruction again..." — without ever emitting `</think>` or producing a final answer.

<img width="1017" height="550" alt="Screenshot 2026-08-16 201814" src="https://github.com/user-attachments/assets/a57b0d58-372e-4d26-a862-fbe6bf9dd4cb" />

Server log (`n_gen` = tokens generated so far for that task):

```
6.04.557.910 I slot launch_slot_: id  3 | task 0 | processing task, is_child = 0
6.12.360.276 I slot print_timing: id  3 | task 0 | n_gen =    100, tg =  15.22 t/s
7.46.429.833 I slot print_timing: id  3 | task 0 | n_gen =   1466, tg =  14.57 t/s
9.09.228.255 I slot print_timing: id  3 | task 0 | n_gen =   2217, tg =  12.08 t/s
12.20.363.699 I slot print_timing: id  3 | task 0 | n_gen =   3540, tg =   9.45 t/s
12.33.576.966 W srv          stop: cancel task, id_task = 0
12.33.733.888 I slot      release: id  3 | task 0 | stop processing: n_tokens = 3625, truncated = 0
```

Over 6 minutes and 3625+ tokens, generation never stopped on its own — it only ended because I manually cancelled it. No answer was ever produced.

This isn't a one-off fluke. Qwen's own team has measured this: ~17.4% of Qwen3.5 outputs on LiveCodeBench had truncated (never-completed) thinking, and 84% of those showed high repetition — i.e., the model stuck looping the same reasoning phrases, exactly like what I saw.

## The fix: `--reasoning-budget`

llama.cpp has a `--reasoning-budget N` flag that caps the number of tokens the model is allowed to spend inside `<think>...</think>` before it's forced to stop.

**Test 2:** restarted the server with a budget set:

```bash
.\build\bin\Release\llama-server.exe -hf ggml-org/Qwen3.5-0.8B-GGUF --reasoning-budget 512
```

Sent the same kind of prompts again. Result, from the server log:

```
1.14.340.141 I slot      release: id  3 | task 0   | stop processing: n_tokens = 535, truncated = 0
2.21.230.430 I slot      release: id  3 | task 527 | stop processing: n_tokens = 562, truncated = 0
```

Both requests stopped cleanly right around the 512-token budget (plus a small amount of pipeline lag), instead of running away indefinitely. More importantly, the output after the cutoff was a real, coherent answer, not garbled text — for example, a simple "how are you" produced:

> I'm doing well, thank you! How about you? 😊

...after burning 528 tokens reasoning about how to answer it, but with a clean transition into an actual response.

<img width="840" height="602" alt="2_fixed_clean_response png" src="https://github.com/user-attachments/assets/5ee929c4-b50c-43e8-9f06-5df22375c366" />


## What I learned digging into the upstream issue

I initially assumed this might be worth reporting as a new finding. Reading `ggml-org/llama.cpp#20632` — "Feature Request: Graceful reasoning budget termination" — showed this is a well-known, actively-worked problem:

- The `--reasoning-budget-message` mechanism (the predecessor to plain `--reasoning-budget`) was found by the original reporter to just be "truncation with a cosmetic suffix" — the model gets zero tokens to actually act on a wrap-up message injected right at the cutoff.
- Multiple contributors have since posted working prototypes: a two-phase "give it tokens to conclude" approach (merged as an in-progress PR, #21141), and a separate logit-biasing approach that gradually nudges the model toward `</think>` as the budget runs low, rather than forcing it abruptly.
- A maintainer confirmed in June that the project has a specific architectural direction in mind and is actively leading the implementation.
- As recently as two weeks before I found this thread, another contributor pushed a fresh commit referencing this exact issue.

**Takeaway:** this is a real, legitimate, and non-trivial problem in local LLM inference — not something obscure I stumbled into by accident — but it's also an area with active, experienced maintainer attention already. Rather than duplicate that effort with a "here's my confirmation" comment, I'm documenting my own reproduction and diagnosis here as a self-contained piece of work.

## Summary of findings

| Configuration | Behavior |
|---|---|
| No `--reasoning-budget` set | Model can loop indefinitely inside `<think>` and never produce an answer. Observed 3625+ tokens with no natural stop. |
| `--reasoning-budget 512` set | Model reliably stops reasoning near the budget and transitions into a coherent, complete answer. |

## What this demonstrates

- Building a large, real-world C++ project from source on Windows, including diagnosing and fixing a non-obvious dependency issue (OpenSSL)
- Reproducing a genuine model-behavior bug through direct testing, not just reading about it
- Reading server-level logs to understand what's actually happening at the token level during inference
- Researching and correctly assessing the state of an active open-source discussion before deciding how (or whether) to contribute to it

---

**Environment:** Windows 11, Lenovo IdeaPad 3 (CPU-only, AVX2/AVX512), llama.cpp build `b10454-4df29be4f`, model `ggml-org/Qwen3.5-0.8B-GGUF` (Q8_0).
