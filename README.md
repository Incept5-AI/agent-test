# agent-test

**How many tokens per second does an LLM server deliver when many agents work at once, each on its own long
context?** One file, standard-library Python, any OpenAI-compatible server.

```bash
python3 agent_test.py --url http://127.0.0.1:8000 --agents 32 --ctx 16k
```

## Why this test

Most LLM benchmarks measure one of two things: a single user's speed (tokens per second for one stream), or
throughput on short, independent prompts. Agentic work is neither:

- **Many agents at once.** A coding assistant, a team's agent fleet or an orchestrator running sub-agents keeps tens to
  hundreds of conversations alive on one server.
- **Each with its own long context.** Every agent carries its own instructions, files and history: thousands to tens of
  thousands of tokens, different from every other agent's.
- **Turn after turn.** An agent sends a short new message on top of a long, growing conversation, and every agent tends
  to do so at the same moment (a fan-out step, a tool result returning to all workers).

This stresses things the usual benchmarks never touch:

- **KV-cache capacity:** can N long contexts stay resident?
- **Prefix caching per conversation:** is turn k+1 cheap because turn k is cached, or is the whole context re-read?
- **Batching:** do the decodes really run together?
- **Correctness under load:** does every agent get its own answer back?

`agent-test` measures exactly that, and checks every reply.

## How it works

1. **Startup auto-configuration** (nothing to set per server):
   - **Model:** the first entry of `/v1/models`, unless you pass `--model`.
   - **Server:** identified where possible (`/version`, `/props`, `owned_by`) and recorded in the results.
   - **Request fields:** a tiny probe request finds out which optional fields the server accepts
     (`stream_options.include_usage`, `chat_template_kwargs`) and drops any it rejects.
   - **Prompt size:** two 1-token requests measure how many tokens a spec section costs on *this* server's tokenizer,
     so `--ctx 16k` means 16k real prompt tokens for any model.
   - **Thinking:** warns if the model thinks even though it was asked not to.
2. **Prime (prefill):**
   - Every agent sends its own context at once: a software specification of the target size, then a coding task.
   - Each prompt starts with a random id, so no agent can reuse another's cache: every token is really prefilled.
   - This phase is untimed for the score but reported as aggregate prefill tokens per second.
3. **Measured rounds** (`--rounds`, default 3):
   - All agents send their next turn at the same moment, behind a thread barrier.
   - Each turn is a follow-up coding request on top of the agent's own conversation, which grows round by round as a
     real agent's does.
   - Each agent generates `--max-tokens` tokens (default 512) per round, at temperature 0, with thinking off.
4. **Verification, on every reply:**
   - Each turn also asks for `ANSWER: <n>` on the first line, where n is a sum of two 3-digit numbers that differs for
     every agent and every round. A reply with the wrong sum is wrong; one without the line counts as missing.
   - This catches crossed streams (one agent receiving another's reply), dropped or corrupted output and broken
     streams, not just slow ones.
   - The sum is deliberately easy, so a wrong number points at the server, not the model's arithmetic.
   - Streams must end with a `finish_reason` or `[DONE]`; anything else is an error.
5. **The score:**
   - Per round: aggregate decode = completion tokens of all agents ÷ (last token − first request).
   - Headline: the mean over rounds.
   - Also reported:
     - time to first token (median, p90, max)
     - per-agent decode speed
     - how many agents were decoding at the same moment
     - prompt and cached tokens per turn
     - optionally, wall power and tokens per joule (`--power-cmd`)

The results are printed and appended as one JSON line per run to `--out` (default `agent-test-results.jsonl`). That
line holds every agent's verdict, timings and the first 120 characters of its reply.

## Usage

```bash
# any running server
python3 agent_test.py --url http://127.0.0.1:8000 --agents 32 --ctx 16k

# let the test start and stop the server
python3 agent_test.py --url http://127.0.0.1:8080 --agents 8 --ctx 16k \
  --launch "llama-server -m model.gguf --port 8080 -c 160000 -np 8"

# wall power from any command whose last printed number is watts (a smart plug, a meter's CLI)
python3 agent_test.py --agents 64 --ctx 8k --power-cmd "./my-plug-watts.sh"
```

`examples/compare_inferd_omlx.sh` runs inferd and then oMLX on the same MLX weights.

| Option | Default | Meaning |
|---|---|---|
| `--url` | `http://127.0.0.1:8000` | server base URL, with or without `/v1` |
| `--model` | first of `/v1/models` | model id |
| `--agents` | 32 | concurrent agents |
| `--ctx` | 16k | each agent's primed context: `4k`, `8k`, `16k`, `32k`, `65536`, … |
| `--rounds` | 3 | measured rounds |
| `--max-tokens` | 512 | tokens generated per agent per round |
| `--thinking` | off | `off`/`on` send `chat_template_kwargs.enable_thinking`; `default` sends nothing |
| `--prime-concurrency` | all | agents priming at once, for servers that refuse long queues |
| `--extra` | `{}` | JSON merged into every request, e.g. `'{"top_k": 1}'` |
| `--api-key` | `$OPENAI_API_KEY` | bearer token |
| `--launch` | | shell command that starts the server; waited for, stopped at the end |
| `--power-cmd` | | prints wall watts; sampled every `--power-interval` s |
| `--label`, `--out` | | tag and JSONL file for the results |

### Server notes

The server must be able to hold every agent's context at once, plus its growth (`rounds × (max-tokens + ~200)`
tokens), and run at least `--agents` sequences in parallel. Otherwise the test measures queueing, and the
"decoding at once" figure will show it.

| Server | Start it with enough room for N agents × C tokens each |
|---|---|
| **vLLM** | `vllm serve <model> --max-num-seqs N --max-model-len <C + 4k>`; prefix caching is on by default |
| **SGLang** | `python -m sglang.launch_server --model-path <model> --max-running-requests N` |
| **llama.cpp** (`llama-server`) | `-np N -c <N × (C + 4k)>` (the context is split between slots); add `--jinja` for chat templates with `chat_template_kwargs` |
| **mlx-lm** (`mlx_lm.server`) | `mlx_lm.server --model <model>`; check its batching options for your version, since older versions serve one request at a time |
| **oMLX** | `omlx serve --model-dir <dir> --max-concurrent-requests N` |
| **LM Studio / Ollama** | raise the parallel-request setting (`OLLAMA_NUM_PARALLEL`) and the context length |
| **inferd** | see below; `--inferd-start` does the sizing for you |

## inferd extras

[inferd](https://github.com/Incept5-AI/inferd) is a native Metal inference engine for Apple Silicon built for this
workload. The test detects it from `/version` (or use `--inferd`) and adds:

- **Server-side state during each round:** `/v1/memory` is sampled every second and reports the peak running and
  waiting sequences, preemptions and the KV cache in use (GiB and %). A preemption or a waiting queue explains a slow
  round.
- **`--inferd-start <release dir> --inferd-model <model>`:** starts an unpacked inferd release, sized for the test
  (`--agents N`, and a context of the primed size plus the rounds' growth), runs the test and stops it.
  - `--inferd-preset exact|fast` picks the numerics.
  - `--inferd-args` passes anything else to `run.sh start` (default `--draft none`).

```bash
python3 agent_test.py --url http://127.0.0.1:8390 --agents 32 --ctx 16k \
  --inferd-start ~/inferd-0.6.3 --inferd-model ~/models/Qwen3.6-35B-A3B-4bit --inferd-preset fast
```

## Results

### A first check of this tool: inferd and oMLX, 4 agents × 16k

- **Hardware:** Mac mini, Apple M6, 32 GB.
- **Model:** Qwen3.5-9B MLX 4-bit, the same weights for both servers.
- **Settings:** `agent-test` defaults otherwise, one run each.
- **Raw data:** `results/2026-12-05-m6/results.jsonl`.

| Server | Decode, aggregate (mean of 3 rounds) | Per agent | First token, median | Prefill while priming | Answers |
|---|---|---|---|---|---|
| inferd 0.6.3, `fast` | **78.9 tok/s** (83.5 / 76.6 / 76.7) | 21.1 tok/s | 0.65–2.4 s | 909 tok/s | 12/12 |
| oMLX 0.7.1.dev1, 4 concurrent requests | **42.1 tok/s** (44.3 / 41.4 / 40.5) | 11.4 tok/s | 2.2–4.6 s | 769 tok/s | 12/12 |

Both servers auto-configured with no changes:
- Both accepted `chat_template_kwargs`, so thinking was off.
- Both reported usage in the stream.
- Both cached each agent's earlier turns: about 16.5k of 16.7k prompt tokens were cached in round 1.

### Many agents with the same method: Qwen4-35B-A3B on inferd

These runs used inferd's `quick64.py`, from which `agent-test` is derived. It uses the same prompts, verification
and score, and repeats the same follow-up each round.

- **Model:** Unsloth's UD-IQ4_XS GGUF.
- **inferd:** 0.6.3, `fast` preset.
- **Runs:** 3 rounds of 512 tokens per agent, one run per cell.
- **Power:** at the wall, from a smart plug.

| Machine | Agents × context | Decode, aggregate | Answers correct | First token, median | Wall power | Tokens per joule |
|---|---|---|---|---|---|---|
| Mac Studio M5 Ultra, 256 GB | 384 × 4k | **3,288 tok/s** | 1,152 / 1,152 | 3.3–3.7 s | 287 W | 11.4 |
| Mac Studio M5 Ultra, 256 GB | 512 × 4k | 3,160 tok/s | 1,536 / 1,536 | 4.4–5.6 s | 270 W | 11.7 |
| Mac Studio M5 Ultra, 512 GB | 384 × 8k | **3,007 tok/s** | 1,151 / 1,152 | 3.1–3.9 s | 260 W | 11.6 |
| Mac Studio M5 Ultra, 512 GB | 512 × 8k | 2,848 tok/s | 1,534 / 1,536 | 5.0–5.8 s | 249 W | 11.4 |
| Mac mini M5 Pro, 64 GB | 64 × 4k | 578 tok/s | 192 / 192 | 2.1 s | 78 W | 7.4 |
| Mac mini M5 Pro, 64 GB | 64 × 8k | 579 tok/s | 192 / 192 | 2.2–2.5 s | 77 W | 7.5 |
| Mac mini M6, 32 GB (`GGUF_MID_BITS=4`) | 16 × 4k | 111 tok/s | 47 / 48 | 3–24 s | 38 W | 3.0 |
| Mac mini M6, 32 GB (`GGUF_MID_BITS=4`) | 16 × 8k | 94 tok/s | 48 / 48 | 5–13 s | 39 W | 2.4 |

- Every request in these runs completed with no errors.
- The three wrong answers were the 4-bit model's own arithmetic slips (for example 1736 for 1737), with intact
  streams.
- The M6 rows sit at the edge of a 32 GB machine's memory: agents are pushed out of the cache and re-read their
  context, which shows as long first-token times.

## Licence

Apache License 2.0; see `LICENSE`. Copyright 2026 Incept5.
