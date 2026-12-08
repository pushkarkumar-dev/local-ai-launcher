# local-ai-launcher

Run **Claude Code** and **OpenAI Codex** on models you host yourself, without changing anything in your normal `claude` / `codex` setup.

```bash
claude-local                 # pick a server and a loaded model, then start Claude Code on it
codex-local                  # the same for Codex
local-ai-launcher doctor     # check CLIs, servers, loaded models and API compatibility
```

| Provider | Status |
|---|---|
| **LM Studio** (local, LAN, or remote devices through LM Link) | ✅ Phase 1: built and tested |
| Ollama | Phase 2: planned. Shown by `doctor`; `--provider ollama` says "planned" |
| **vLLM** (`vllm serve`, any machine on the LAN) | ✅ Phase 2: built and tested (vLLM 0.30.0, 2026-11-05) |
| Hibana and **Basalt** servers (through the vLLM provider) | ✅ tested live (Hibana 2026-11-30, Basalt 0.6.2 2026-12-02, Basalt two-model swap 2026-12-04) |

Requirements: macOS or Linux, Python 3.9 or newer (standard library only), the `claude` and/or `codex` CLIs, and LM Studio 0.4 or newer or a vLLM server.

---

## Install

```bash
git clone https://github.com/pushkarkumar-dev/local-ai-launcher.git
cd local-ai-launcher
./install.sh
source ~/.zshrc          # or open a new terminal
local-ai-launcher doctor
```

`install.sh`:

- creates `~/bin/claude-local`, `~/bin/codex-local` and `~/bin/local-ai-launcher` as **symlinks** to `bin/` in this folder. It refuses to overwrite a file in `~/bin` that isn't a symlink.
- copies `config/config.example.json` to `config/config.json` if that file doesn't exist yet.
- adds `~/bin` to `PATH` in `~/.zshrc` only if no line for it exists yet. It backs up `~/.zshrc` first, and the added line also checks `PATH` at runtime, so the entry is never duplicated.
- never touches `~/.claude` or `~/.codex`.

Uninstall: `./install.sh --uninstall` removes only symlinks that point to this project.

---

## Usage

### Interactive

```text
$ claude-local
============================================
        LOCAL AI CODING AGENTS
        Claude Code · self-hosted models
============================================

Checking servers…
Inference servers:
  LM Studio · This machine         http://localhost:1234      ● [RUNNING] 2 models loaded
  LM Studio · LAN workstation      http://192.168.1.50:1234   ● [RUNNING] 2 models loaded
  vLLM · LAN GPU server            http://192.168.1.60:8000   ● [RUNNING] 1 model loaded · vLLM 0.30.0
  Ollama: planned (phase 2)

Select inference server:

❯ 1. LM Studio · This machine  [RUNNING]
     http://localhost:1234
     2 models loaded
  2. LM Studio · LAN workstation  [RUNNING]
  …
Select a loaded model:

  1. Qwen3 VL 8B Instruct
     ID: qwen3-vl-8b-instruct
     Params: 8B · Quantization: Q4_K_S · Format: GGUF
     Context: 23,808 loaded (max 256K) · Tools · Vision
     Size: 7.1 GB
     Device: gpu-box (via LM Link)
❯ 2. Qwen3.8 27B
     ID: qwen3.8-27b
     Params: 27B · Quantization: Q4_K_S · Format: GGUF
     Context: 256K loaded · Tools · Vision
     Size: 16.5 GB
     Device: gpu-box (via LM Link)

↑/↓ or j/k move · Enter select · number jump · q/Esc cancel
```

`claude-local` then asks about MCP servers (your MCP tools make every local request much bigger):

```text
MCP servers for this session:

❯ 1. All MCP servers
     Every MCP server Claude Code finds (11 in your config, plus plugin servers)
     Much larger prompt: slower replies on a local model

  2. No MCP servers  [FASTER]
     Built-in tools only (Bash, Read, Edit, Grep, …)
     Much smaller prompt: faster replies

  3. Choose MCP servers…
     Tick only the servers this session needs
     Last time: github, filesystem
```

**Choose MCP servers…** opens a checklist of the servers in your Claude Code config (user scope and this folder's local scope in `~/.claude.json`, plus this folder's `.mcp.json`):

```text
Tick the MCP servers to load:

❯  1. [x] github
           stdio · npx @modelcontextprotocol/server-github · user
   2. [ ] filesystem
   3. [ ] playwright
   …
↑/↓ move · Space tick · a all/none · Enter done · q/Esc cancel   1 of 11 ticked
```

Only the ticked servers are loaded: `claude-local` copies their entries into a session file and launches `claude --strict-mcp-config --mcp-config <file>`. That file can hold tokens from the servers' `env` / `headers`, so it is private (mode 600, in a 700 folder under `~/.local/state/local-ai-launcher/sessions/`), and a later launch removes it once its session has ended. Plugin servers are not in the list and are left out. claude.ai connectors are off in local sessions anyway. The menu remembers your last choice and starts on it, with the same servers ticked. Ticking nothing is the same as **No MCP servers**. Because of `--strict-mcp-config`, `/mcp` can't add another server during the session. To add one, quit and relaunch with `--continue`.

After that it shows a summary (agent, server, API, model, context, MCP on/off, every environment variable it sets with secrets hidden, and the exact command) and asks `Launch now? [Y/n]`.

- **No MCP question when you've already decided:** `--mcp`, `--no-mcp`, `--mcp-servers NAME,NAME`, `--mcp-tools SERVER:TOOL,…`, your own `--strict-mcp-config` / `--mcp-config`, or `"mcp": "on"` / `"off"` under `"claude"` in `config/config.json` (`"pick"` goes straight to the checklist). With `--yes`, or without a terminal, MCP stays on and a `--no-mcp` tip is printed. `codex-local` asks no MCP question: its MCP servers, plugins and apps stay on unless you pass `--no-mcp` or set `"mcp": "off"` under `"codex"`.

- **Only some tools of a server:** `--mcp-tools SERVER:TOOL,TOOL` keeps just those tools (see [Keeping only some tools](#keeping-only-some-tools-of-a-server---mcp-tools)).

- **Keys:** ↑/↓ or j/k move, Enter selects, a number jumps straight to an item, q / Esc / Ctrl-C cancel (exit code 130, nothing launched).
- **Only usable servers are offered:** the list and the server menu show only servers that are running with a model loaded (with `--model`, with that model loaded). The rest are counted in one line, e.g. `Not shown: 2 servers with no model loaded, 1 not reachable`; `local-ai-launcher doctor` lists them all.
- **One server or one model:** it is selected automatically and shown, so with a single usable server you go straight on.
- **Warnings:** if the loaded context is below 32K, or LM Studio says the model wasn't trained for tool use, you get a warning and the confirmation defaults to **No**.
- **Plain numbered menu:** used when there is no terminal for arrow keys (`TERM=dumb`), or forced with `LOCAL_AI_LAUNCHER_PLAIN_MENU=1`.
- **Input and output:** menus read from `/dev/tty` and write to stderr, so a piped prompt and the agent's stdout are left alone.

### Non-interactive

```bash
claude-local --provider lmstudio --model qwen3.8-27b
claude-local --provider vllm --no-mcp           # the vLLM server(s) only
claude-local --provider vllm --mcp-servers github,filesystem   # only these two MCP servers
claude-local --url http://192.168.1.50:1234 --model qwen3.8-27b --yes -p "explain this repo"
codex-local  --model qwen3.8-27b exec "summarise README.md"
codex-local  --no-mcp exec "summarise README.md"   # without MCP servers, plugins and apps
claude-local --mcp-tools 'comfy-gateway:queue_run,get_run,run_edit_image_qwen*'   # 7 of its 113 tools
codex-local  --mcp-tools 'comfy-gateway:queue_run,get_run'   # the same for Codex; the rest is off
claude-local --dry-run              # show everything, launch nothing
```

### Options

| Option | claude-local | codex-local | Meaning |
|---|---|---|---|
| `--provider NAME` | ✓ | ✓ | `lmstudio` or `vllm` (`ollama` planned) |
| `--url URL` | ✓ | ✓ | use this server (skips the server menu). Without `--provider`, the server type is detected |
| `--model ID` | ✓ | ✓ (also `-m`) | a model that is **already loaded** (skips the model menu) |
| `--yes` | ✓ | ✓ | skip the final confirmation (and the MCP question; MCP stays on) |
| `--dry-run` | ✓ | ✓ | print what would run, then exit |
| `--mcp` | ✓ | ✓ | load your MCP servers (skips the MCP question; for Codex, wins over `"mcp": "off"`) |
| `--no-mcp` | ✓ | ✓ | Claude: don't load MCP servers (adds `--strict-mcp-config`; skips the MCP question). Codex: turn off every MCP server and plugin in `~/.codex/config.toml` and ChatGPT apps, for this run only. Much smaller prompts either way |
| `--mcp-servers A,B` | ✓ | – | load only these MCP servers, by name (skips the MCP question); unknown names are an error that lists the available ones |
| `--mcp-tools SERVER:T,T` | ✓ | ✓ | keep only these tools of that server: names or shell wildcards (`*`, `?`, `[…]`). Repeat it for more servers. Alone, it loads only the servers it names (Codex: everything else off, as with `--no-mcp`); with `--mcp` or `--mcp-servers` it filters those. Command (stdio) servers only |
| `--no-shim` | ✓ | ✓ | talk to the server directly, without the compatibility shim |
| `--no-web-search` | ✓ | – | don't add the `web_search` tool (see [Web search](#web-search-claude-local)) |
| `-h`, `--help` | ✓ | ✓ | launcher help |

**Everything else is passed to the agent unchanged and in order**, for example `claude-local --resume`, `claude-local --continue`, `claude-local --dangerously-skip-permissions` (only if *you* type it), or `codex-local resume --last`. A lone `--` ends the launcher's options: `claude-local -- --help` shows Claude's own help, and `codex-local -- exec --help` shows Codex's.

---

## Configuring servers (LAN machines, vLLM servers)

Servers are listed in `config/config.json` (created by `install.sh`; git-ignored):

```json
{
  "timeout_seconds": 3,
  "min_context_tokens": 32768,
  "endpoints": [
    { "provider": "lmstudio", "name": "This machine",    "url": "http://localhost:1234" },
    { "provider": "lmstudio", "name": "LAN workstation", "url": "http://192.168.1.50:1234",
      "api_key_env": "LMSTUDIO_API_KEY" },
    { "provider": "ollama",   "name": "LAN workstation", "url": "http://192.168.1.50:11434" },
    { "provider": "vllm",     "name": "LAN GPU server",  "url": "http://192.168.1.60:8000",
      "api_key_env": "VLLM_API_KEY" },
    { "provider": "vllm",     "name": "Hibana server",   "url": "http://192.168.1.60:8888",
      "api_key_env": "VLLM_API_KEY", "context_tokens": 262144 }
  ]
}
```

- **Changing an IP:** edit the `url`. Add `"enabled": false` to hide an entry.
- **`context_tokens`** (optional): the context to assume when the server doesn't report one (Hibana, for example, doesn't). A value the server reports always wins.
- **Environment overrides:** `LMSTUDIO_URL`, `OLLAMA_URL` and `VLLM_URL` replace that provider's list for one command (comma-separated for several servers):

  ```bash
  LMSTUDIO_URL=http://192.168.1.50:1234 claude-local
  LMSTUDIO_URL=http://localhost:1234,http://192.168.1.50:1234 codex-local
  VLLM_URL=http://192.168.1.60:8000 claude-local --provider vllm
  ```

- **`--url`:** wins over both.
- **Tokens:** never go in the config. `api_key_env` names the environment variable that holds one (default `LMSTUDIO_API_KEY` for LM Studio, `VLLM_API_KEY` for vLLM). Export it in your shell, for example from the macOS Keychain:

  ```bash
  export LMSTUDIO_API_KEY="$(security find-generic-password -s lmstudio-api -w)"
  ```

  Or give the endpoint `"api_key_file": "~/.config/…/name.key"`, the **path** of a file that holds the token (mode 600). It is read at launch only when the `api_key_env` variable is unset, and never printed: the launcher shows only where the token came from.

- **MCP question:** `"claude": { "mcp": "ask" }` is the default. Use `"on"` or `"off"` to stop asking, or `"pick"` to go straight to the server checklist.
- **Tools per server:** a top-level `"mcp_tools": { "comfy-gateway": ["queue_run", "get_run", "run_edit_image_qwen*"] }` filters that server in every session of either launcher that loads it, except claude-local sessions with tool search on. `--mcp-tools` for the same server replaces the list for that run.
- **Other settings:** `LOCAL_AI_LAUNCHER_CONFIG=/path/to/config.json` uses another config file. `LOCAL_AI_LAUNCHER_TIMEOUT=5` changes the connection timeout in seconds.

### LM Studio and LM Link

With **LM Link**, your local LM Studio (`localhost:1234`) can be linked to other machines running LM Studio. Models loaded on a linked device appear in `loaded_instances` of the local API, and LM Studio routes requests to them. When the endpoint is the local LM Studio, the server list ("1 model loaded · on gpu-box") and the model menu show the device using the read-only `lms ps --json` and `lms link status --json`. Since every linked device's models already appear there, you don't need a second LM Studio entry for a linked machine: it would list the same models twice. Over plain LAN the device is unknown, so it isn't shown.

### vLLM

A `vllm serve` process serves one model (plus any LoRA adapters) for its whole life, so every model it lists is loaded. The launcher reads `GET /v1/models` and shows:

- the served name (`--served-model-name`), which is the model ID the agents use
- **Context:** `max_model_len`, the context vLLM runs with. Claude Code and Codex get it as `CLAUDE_CODE_MAX_CONTEXT_TOKENS` / `model_context_window`
- **Weights:** the Hugging Face repo it was started from (from the `models--org--name` cache path), and the base model of a LoRA adapter
- the vLLM version from `GET /version`

vLLM doesn't report parameter count, quantization, size or memory use per model, so those are left out. The provider only accepts a server whose models are `owned_by: "vllm"`, `"hibana"` or `"basalt"`. LM Studio also answers `/v1/models`, but lists downloaded models there, and asking for one would load it.

**Hibana** servers are used through the same `vllm` provider. A Hibana server serves one model, offers `/v1/messages` and `count_tokens`, and doesn't report `max_model_len`, so give its config entry a `"context_tokens"` value (e.g. `262144`). It has **no `/v1/responses`, so it works with `claude-local` only**; `codex-local` stops with an error. Tested 2026-11-30: `claude-local --provider vllm --no-mcp -p …` used the Read tool and answered correctly in 11 s.

**Basalt** servers are used through the same `vllm` provider too. A Basalt server offers `/v1/messages`, `/v1/responses` and `count_tokens`, and reports its context as `meta.n_ctx`, so no `context_tokens` is needed. It holds one model at a time and swaps in the model a request names. So besides the loaded model, the launcher offers the ones that are `unloaded`, `loading` or `asleep`, marked **[SWAPS IN]**. Picking one is the only way the launcher makes a server load a model:

- Your session's first request swaps the model in (Basalt says about 25 s for Qwen4 35B A3B and about 55 s for Inkling 2 Mini) and unloads the one that was loaded. The launcher warns you before it starts.
- Run one model at a time on a Basalt server. Two sessions on different models swap back and forth on every request.
- With `--yes`, or without a terminal, and no `--model`, the loaded model is used. Entries with any other status (such as `failed`) are never offered.
- The launcher's own checks never make it swap. Its route checks name only a model that is loaded already, with deliberately invalid fields, because Basalt checks the model before the path and generates a full reply to a body that only names a model.

Basalt accepts Claude Code's mid-conversation system messages and Codex's two developer messages directly. Model IDs with spaces (`Inkling 2 Mini`) work. Tested 2026-12-02 on Basalt 0.6.2 with Inkling 2 Mini (262K context):

| Check | Result |
|---|---|
| `local-ai-launcher doctor` | ✅ all four routes available, generation checks HTTP 200 in 0.1 s / 0.2 s |
| Live `claude-local --no-mcp -p …` (Read tool on a file) | ✅ correct answer in 7 s |
| Live `codex-local exec …` (shell `cat` on a file) | ❌ with every MCP server and ChatGPT app on, Codex 0.172's first request was 414K tokens (766 KB, 722 KB of it tool definitions), over the 262K context; Basalt refused it with `context_length_exceeded` |
| Live `codex-local --no-mcp exec …` (13 MCP servers, 13 plugins and apps off for the run) | ✅ first request 61 KB, correct answer in 4 s |
| `~/.claude/settings.json`, `~/.codex/config.toml`, `~/.codex/auth.json` | ✅ byte-identical before and after |

Tested again 2026-12-04 on Basalt main f374a95d, serving Qwen4 35B A3B and Inkling 2 Mini on one port (both 256K, image input):

| Check | Result |
|---|---|
| Route check with an empty body (before this change) | ❌ 404 "model is required" on every path, so `claude-local` stopped with "does not offer the Anthropic Messages API" |
| `local-ai-launcher doctor --quick` | ✅ Qwen4 loaded, Inkling listed as [SWAPS IN], all three routes available |
| Live `claude-local --model "Qwen4 35B A3B" --no-mcp -p …` (loaded) | ✅ shell command run, correct answer in 8 s |
| Live `codex-local --model "Qwen4 35B A3B" --no-mcp exec …` (loaded) | ✅ correct answer in 5 s |
| Live `claude-local --model "Inkling 2 Mini" --no-mcp -p …` (swap in) | ✅ warned, Inkling swapped in, Qwen4 unloaded, correct answer in 77 s |
| Live `codex-local --model "Qwen4 35B A3B" --no-mcp exec …` (swap back) | ✅ warned, Qwen4 swapped back in, correct answer |

**Tested 2026-11-05** on a LAN vLLM server (vLLM 0.30.0, `qwen3.8-flash-next` = `nvidia/Qwen3.8-Flash-Next-NVFP4`, 256K context, reasoning and tool-call parsers on):

| Check | Result |
|---|---|
| `/v1/messages`, `/v1/responses`, `/v1/messages/count_tokens` | ✅ all offered; tool calls work in both APIs, streaming too |
| Mid-conversation `system` message (Claude Code), two leading `developer` messages (Codex) | ✅ accepted directly, so the shim isn't required here. It stays on by default: it also answers Codex's model-catalog request |
| Live `claude-local --provider vllm --no-mcp -p …` | ✅ used the Read tool and answered correctly; 46 s, 2 turns |
| Live `codex-local --provider vllm exec …` | ✅ ran `cat` through its shell tool and answered correctly; 101 s, 2 turns of about 85K prompt tokens each (see Known limitations), 83K of the second served from vLLM's prefix cache |
| `~/.claude/settings.json`, `~/.codex/config.toml`, `~/.codex/auth.json` | ✅ byte-identical before and after |

### OpenAI-compatible cloud APIs (Nebius Token Factory), codex-local only

The `openai` provider is for a cloud service that speaks OpenAI's APIs and needs a token, such as [Nebius Token Factory](https://docs.tokenfactory.nebius.com/api-reference/introduction):

```json
{ "provider": "openai", "name": "Nebius Token Factory",
  "url": "https://api.tokenfactory.nebius.com",
  "api_key_env": "NEBIUS_API_KEY", "api_key_file": "~/.config/nebius/tokenfactory.key" }
```

- **codex-local only.** Nebius has no Anthropic Messages API (`/v1/messages` and the usual `/anthropic/…` paths answer 404), so claude-local leaves these servers out of its list and refuses `--provider openai`. doctor checks only `/v1/responses` on them.
- **Models:** every model the service lists, from `GET /v1/models?verbose=true`, with its context, image input, reasoning and price per million tokens. Models that report features without `tools` (embeddings, plain chat) are left out. Nothing is ever loaded: they all serve all the time. You pay per token.
- **Never guessed:** a `--url` without `--provider` doesn't try this provider (LM Studio and vLLM answer `/v1/models` too).
- **Token:** Codex reads it from the `api_key_env` variable (`env_key`). With `api_key_file`, the launcher puts it in that variable for the Codex process only.
- **Web search off:** codex-local sets `web_search="disabled"`. Codex's web search runs only on OpenAI's own servers, and Nebius rejected a request carrying it next to many other tools (`Unsupported tool type in client tool search`).

Tested 2026-12-08 (`codex-local --provider openai --no-mcp exec …`, "count the .py files with a shell command"):

| Model | Result |
|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | ✅ read a file and ran `git log`, correct, 8.5 s |
| `zai-org/GLM-5.3-Flash` | ✅ correct, 8 s (❌ before web search was turned off) |
| `moonshotai/Kimi-K3.1-Pro` | ✅ correct, 8 s |
| `MiniMaxAI/MiniMax-M3.1-Flash`, `Qwen/Qwen3.8-27B` | ✅ ran the command, 6-7 s (counted a little differently) |
| `nvidia/Nemotron-3_5-Lightning` | ❌ Nebius serves it with a stricter Responses API that rejects fields Codex always sends (`include`, and the `namespace` tool type) |
| `openai/gpt-oss-120b` | ❌ "This model does not support Responses API" on Nebius |

Those two work in tools that use Chat Completions (OpenCode).

---

## How it works, and why your normal setup is safe

### Claude Code (`claude-local`)

Claude Code speaks the **Anthropic Messages API** (`POST /v1/messages`), which LM Studio and vLLM serve.

- **Environment variables, child process only:** `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` (placeholder `lmstudio` / `vllm`, or the value of `$LMSTUDIO_API_KEY` / `$VLLM_API_KEY`), and `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU,FABLE}_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL` and `CLAUDE_CODE_SUBAGENT_MODEL`, all set to the selected model. Your `"model": "opus"` setting, `/model`, subagents and background tasks therefore all stay on the local model and never ask LM Studio to load another one.
- **Context:** `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is set to the loaded context. Claude Code doesn't recognise local model names and would otherwise guess.
- **Traffic:** `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` (telemetry, error reporting, auto-update checks). Both can be changed under `"claude"` in the config. On a Basalt server the first is replaced by `ENABLE_TOOL_SEARCH=true` (see [Tool search](#tool-search-claude-local)).
- **Removed from the child:** `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN`, the Bedrock/Vertex/Foundry switches and URLs, `ANTHROPIC_CUSTOM_HEADERS` and `ANTHROPIC_BETAS`.
- **`--settings '{"env":{…}}'`:** carries the same non-secret routing variables. Flag settings outrank `~/.claude/settings.json` and project settings, so an `env` block there can't send traffic back to Anthropic. The token never goes on the command line, where `ps` could show it.
- **Also passed:** `--model <id>`.
- **Nothing else is written to disk** (the only files are the launcher's own MCP choice and picked-server session files under `~/.local/state/local-ai-launcher`). Your claude.ai login stays in the Keychain; for this session Claude Code shows *"claude.ai connectors are disabled because … another auth source is set"*. That is expected and shows the login is not in use.

#### The compatibility shim (both launchers)

Many local chat templates accept exactly **one system message, first**. Qwen's raises `System message must be at the beginning` otherwise, and both agents tripped over this in the first live tests:

- **Claude Code 2.1.x** sends *mid-conversation system messages*: entries with `"role": "system"` inside `messages`, after the first user turn. Claude Code ignores its capability overrides for this feature when `ANTHROPIC_BASE_URL` is a custom server, so it can't be switched off from outside.
- **Codex 0.166** starts the Responses `input` with **two `developer` messages**, and LM Studio turns each into its own system message.

So both launchers start `launcher/compat_shim.py` right before launching the agent:

- It listens on **127.0.0.1 only**, on a random port, for this one session.
- `/v1/messages`: each mid-conversation system message becomes a `<system-reminder>` text block in the neighbouring user turn, the format Claude Code itself uses for reminders. Tool results stay first in their turn.
- `/v1/responses`: leading `developer`/`system` messages are merged into one (or into `instructions` when that is set). Later ones become `<system-reminder>` user messages.
- `/v1/models?client_version=…` is Codex's model-catalog request, a format LM Studio doesn't serve. The shim answers it with an empty catalog, so Codex stops logging decode errors.
- Everything else, streaming included, passes through byte for byte.
- It ignores Ctrl-C (that belongs to the agent), writes nothing to the terminal, and exits by itself when the agent process ends.

`--no-shim`, or `"compat_shim": false` under `"claude"` or `"codex"` in the config, turns it off, which is useful once LM Studio or your model's template handles these messages itself.

### Codex (`codex-local`)

Codex speaks the **OpenAI Responses API** (`POST /v1/responses`; this Codex version no longer supports `wire_api = "chat"`). `codex-local` defines a provider **only for this run** with `-c` overrides:

```bash
codex -c model_provider="local_ai_launcher" \
      -c model_providers.local_ai_launcher.name="LM Studio - LAN workstation (local-ai-launcher)" \
      -c model_providers.local_ai_launcher.base_url="http://127.0.0.1:<shim port>/v1" \
      -c model_providers.local_ai_launcher.wire_api="responses" \
      -c model="qwen3.8-27b" -c review_model="qwen3.8-27b" \
      -c model_context_window=262144 -c model_auto_compact_token_limit=209715 \
      <your arguments>
```

- **`base_url`** is the compatibility shim, which forwards to `http://<server>/v1` (with `--no-shim`, the server itself).
- **Nothing is written to `~/.codex`,** and no profile files are created. `-c` overrides apply to the launched process only and take precedence over `config.toml`.
- **Tokens:** if `$LMSTUDIO_API_KEY` (or `$VLLM_API_KEY` for vLLM) is set, the provider gets `env_key=` that variable's name, so Codex reads the token from the environment and it never appears in the command line.
- **No fallback to OpenAI:** the provider is always set explicitly. If the server fails, Codex reports the error.
- **Why not `codex --oss --local-provider lmstudio`?** In Codex 0.166 that start-up path can download a missing model (`lms get --yes`) and warm-load it, and it falls back to `openai/gpt-oss-20b` when no model is given. The launcher must never load models, so it doesn't use `--oss` and refuses it as an argument.
- **Also refused:** `-c model=…` and `-c model_provider…` arguments, because they would bypass the checks above.

### Models are never loaded or unloaded

- The launcher only *reads* `GET /api/v1/models` and keeps entries with `loaded_instances`. On vLLM it reads `GET /v1/models`, where everything listed is loaded already.
- `--model X` is rejected if X isn't loaded right now. It would otherwise trigger LM Studio's just-in-time loading. Downloaded-but-unloaded models get the hint `lms load X`.
- Route checks before launch POST an **empty** body (no model named, so nothing can load). LM Studio answers unknown routes with HTTP **200** and an "Unexpected endpoint" body, so the check reads the body, not just the status.

---

## Secure LAN access

Inference servers have no per-user permissions: anyone who can reach the port can use your GPUs, and they can read what other people's prompts produce. Keep them on the LAN.

1. **Never forward ports** 1234, 11434, 8000 (or whatever your servers use) on your router, and never put them on a public IP. The launcher warns if a configured URL is a public IP.
2. **LM Studio** (each machine): Developer → Server Settings.
   - Turn **Serve on Local Network** on only on machines that must serve others. `claude-local` reaches the LM Studio on the machine it runs on through `localhost`, so that machine doesn't need LAN serving unless others use it.
   - If your LM Studio version offers **API-token authentication**, turn it on and export the token as `LMSTUDIO_API_KEY` on the machine that runs the launcher.
3. **Windows server firewall:** allow the port only from the machine that runs the launcher (here `192.168.1.10`) and only on the Private profile. In an admin PowerShell:

   ```powershell
   # Make sure the LAN is a Private network (Settings → Network → Properties)
   New-NetFirewallRule -DisplayName "LM Studio API (launcher machine only)" -Direction Inbound `
     -Protocol TCP -LocalPort 1234 -RemoteAddress 192.168.1.10 -Profile Private -Action Allow
   # Phase 2, Ollama (also set OLLAMA_HOST=0.0.0.0:11434 for the Ollama service):
   New-NetFirewallRule -DisplayName "Ollama API (launcher machine only)" -Direction Inbound `
     -Protocol TCP -LocalPort 11434 -RemoteAddress 192.168.1.10 -Profile Private -Action Allow
   ```

   Remove broader rules LM Studio or Ollama may have added: `Get-NetFirewallRule -DisplayName "*LM Studio*"`.
4. **vLLM servers:** start vLLM with an API key and allow only the launcher machine (use the server's own port):

   ```bash
   vllm serve <model> --host 0.0.0.0 --port 8000 --api-key "$VLLM_API_KEY"
   sudo ufw allow from 192.168.1.10 to any port 8000 proto tcp
   sudo ufw deny 8000/tcp
   sudo ufw enable
   ```

   Then `export VLLM_API_KEY=…` on the launcher machine. Without `--api-key`, vLLM accepts any bearer token, so anyone on the LAN can use it.

5. **Away from home:** use LM Link or a VPN such as Tailscale, never an open port. Tailscale `100.x` addresses count as private for the launcher's warning.
6. **Give the launcher machine a fixed address:** a DHCP reservation on the router (here `192.168.1.10`), so the firewall rules keep matching.

---

## Diagnostics

```bash
local-ai-launcher doctor          # full check, including two tiny generation requests
local-ai-launcher doctor --quick  # skip the generation requests
```

It reports:

- the Python version, jq, the `~/bin` symlinks and `PATH`
- the Claude Code and Codex versions (compared with the tested 2.1.317 / 0.166.0)
- read-only isolation checks: `ANTHROPIC_*` entries in the `env` block of `~/.claude/settings.json`, `apiKeyHelper`, an active `model_provider` in `~/.codex/config.toml`
- the LM Link devices and what each has loaded
- each configured server: status, loaded models with metadata, low-context warnings
- API compatibility: `GET /v1/models`, `POST /v1/messages`, `/v1/responses` and `/v1/messages/count_tokens` (optional, not offered by LM Studio)
- vLLM servers: the version, the weights each served model came from, and the same API checks (vLLM also offers `count_tokens`)
- Ollama servers, marked as planned

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No inference server is reachable` | Start the LM Studio server (`lms server start`), check the IP and firewall, try `LMSTUDIO_URL=…`. |
| `No models currently loaded…` | Load a model in LM Studio (or `lms load <key>`). The launcher never loads models. |
| vLLM server `NOT RUNNING` / `TIMEOUT` | Start `vllm serve … --host 0.0.0.0 --port <port>` on that machine; check the port in the URL and its firewall. |
| vLLM `UNSUPPORTED … not from vLLM` | That URL is another kind of server (for example LM Studio). Use `--provider lmstudio`, or omit `--provider` with `--url` to detect it. |
| `codex-local`: `does not offer the OpenAI Responses API` | The server (for example Hibana) has no `/v1/responses`. Use `claude-local` with it. |
| `codex-local`: `Codex ran out of room in the model's context window` with `tokens used 0` | The first request is bigger than the model's context: Codex sends every MCP server's, plugin's and app's tool definitions. Use `codex-local --no-mcp`, or set `"mcp": "off"` under `"codex"` in the config. |
| vLLM tool calls come back as plain text | Start vLLM with `--enable-auto-tool-choice --tool-call-parser <parser for your model>`. |
| `downloaded but not loaded` | Same as above, for the model you named with `--model`. |
| `AUTH ERROR` | Export the server's token as `LMSTUDIO_API_KEY` (or the variable named in `api_key_env`). |
| `System message must be at the beginning` | You used `--no-shim` (or `"compat_shim": false`). Run with the shim. |
| First reply takes minutes | Claude Code's prompt is about 20K tokens with `--no-mcp`. With many MCP servers it can be far bigger (one test setup sent **196 tools, about 384 KB**). Pick **No MCP servers** or **Choose MCP servers…** in the menu, pass `--no-mcp` or `--mcp-servers NAME,NAME`, or set `"mcp": "off"`. Later turns are faster because LM Studio caches the prompt prefix. |
| Low-context warning | Reload the model in LM Studio with a context of at least 32K, ideally 64K or more (vLLM: restart with a larger `--max-model-len`). |
| `unrecognized_model` note in Claude Code | Informational. The launcher sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` for it. |

---

## Known limitations

- **Ollama is not built yet.** Its endpoints are configured and probed by `doctor`, but the launchers refuse them until the provider is implemented and tested.
- **Server-side Anthropic tools don't run locally:** web search, web fetch through the API, and claude.ai connectors. Claude Code's local tools (Bash, Read, Edit, …) work, WebFetch included, and claude-local replaces web search with its own `web_search` tool (next section).
- **Quality and speed depend on the model.** Coding agents need strong tool calling and a large context. Small models loaded with a short context (e.g. 8B at 24K) fall below the 32K minimum.
- **Startup is slower than the cloud.** The first Claude Code turn prefills about 20K tokens even with `--no-mcp` (85 s on the 27B model in testing; Codex: about 10K tokens, 50 s). The shim's local hop is negligible next to that.
- **Changing models inside the session** (`/model` in Codex) to a model that isn't loaded can make LM Studio load it, which is outside the launcher's control. Disable JIT loading in LM Studio if you want to rule that out.
- **Codex's MCP servers, plugins and apps make every request big.** Their tool definitions were **about 85K prompt tokens** per request in the vLLM test on 2026-11-05; with Codex 0.172 and more servers the first request reached **414K tokens** on 2026-12-02, more than a 262K context. `codex-local --no-mcp` (or `"mcp": "off"` under `"codex"`) turns off, for that run only, ChatGPT apps and every MCP server and plugin in `$CODEX_HOME/config.toml` (default `~/.codex/config.toml`), with `-c …enabled=false` overrides; that request then was 61 KB. Servers from a project's own `.codex/config.toml` are left on. A name `-c` can't express (one with a dot) stops the launch with an error, because Codex would otherwise add a new, empty entry and fail with `invalid transport`.
- **LM Studio's API doesn't report VRAM or RAM use** for loaded models, so the menu shows the model's file size instead. Other values are left out, never guessed.

### Permission mode (claude-local)

Claude Code 2.1.33x starts in **auto** mode by default. Auto mode asks a safety model about most tool calls, and in claude-local that request goes to the local model like every other one: on 2026-12-06 three checks of one `web_search` call took 2 min 25 s on Qwen4 35B A3B (LM Studio, via LM Link), then failed and blocked the call; a plain `ls` waited 31 s. So claude-local starts Claude Code with **`--permission-mode acceptEdits`**: file edits go through, commands outside your allow list ask. Shift+Tab still changes the mode inside the session.

- `--permission-mode MODE` (or `--dangerously-skip-permissions`) passed to claude-local wins; `auto` prints a warning.
- `"permission_mode"` under `"claude"` in the config: any mode, or `"keep"` for Claude Code's own default.
- With the same question in acceptEdits, LM Studio received no safety-check requests; the remaining time was the model itself (about 60 tokens/s on that server, against 300+ on Basalt).

### Web search (claude-local)

Claude Code's built-in **WebSearch** is a server tool: Anthropic's API runs the search. A local model can't, so the tool comes back empty, with no error, and the model concludes there is nothing on the web. **WebFetch** is different: Claude Code downloads the page itself and the local model reads it, so it works as is.

So claude-local hides the built-in WebSearch (`"permissions": {"deny": ["WebSearch"]}` in its `--settings`) and adds a **`web_search` tool**: `launcher/web_search_mcp.py`, a small stdio MCP server loaded in every session, also with `--no-mcp` (it adds a few hundred prompt tokens). Each search tries three backends in turn, until one gives results:

1. **Exa**: one request to Exa's hosted MCP endpoint (`https://mcp.exa.ai/mcp`, its `web_search_exa` tool). **Free without a key**, within Exa's rate limit (Exa doesn't publish the number; when it's reached, the next backend answers). With `$EXA_API_KEY` set, it uses your Exa account instead. Each result is the title, the URL and up to 1,500 characters of the page's highlights, so the answer is often in the result and the local model needs no WebFetch. Exa has no site filter, so `allowed_domains` is applied to its results here.
2. **Tavily**, when `$TAVILY_API_KEY` is set (skipped otherwise): one request to Tavily's search API (`https://api.tavily.com/search`), 1 credit a search (`"tavily_depth": "advanced"`: 2). Title, URL and up to 500 characters of page text per result.
3. **Headless Claude Code** (below): title, URL and one line per result.

When a later backend answers, its result starts with a note on why the earlier ones failed (rate limit, credits used up, key rejected, network). Keys stay in your environment: the session's MCP file only names the variables, and the server inherits them.

Exa first because, in a comparison on 2026-12-07 (three searches: the latest vLLM release, Claude Code's `acceptEdits`, LM Studio's load API), Exa returned the official page every time (GitHub releases with v0.34.0, Anthropic's docs, LM Studio's docs) in 0.3–0.5 s; Tavily (1.3–1.6 s) leaned on aggregator and SEO sites that disagreed on the vLLM version; the Claude search (10–21 s) found official docs for two but an outdated vLLM version.

The headless Claude Code search runs

```bash
claude -p "<search task>" --model haiku --tools WebSearch --strict-mcp-config --setting-sources "" …
```

with **your own Claude Code login** (your subscription; no API key, no separate bill; it counts towards your plan's usage), in an empty temporary folder, with no MCP servers or settings files, and with every `ANTHROPIC_*` / `CLAUDE_CODE_*` variable removed so it can't follow the local session's routing. Searches in parallel run in parallel.

- **Config**, under `"claude"`: `"web_search": {"enabled": true, "order": ["exa", "tavily", "claude"], "model": "haiku", "timeout_seconds": 120, "exa_key_env": "EXA_API_KEY", "tavily_key_env": "TAVILY_API_KEY", "tavily_depth": "basic"}`, or `"web_search": false`. `"order"` lists the backends to try, each once, in any order (`["claude"]` for the Claude search only). Tavily is skipped when its key is not set, and the launch stops if nothing else is left. `"exa_key_env"` / `"tavily_key_env"` name the variables that hold the keys; keys never go in the config. `"timeout_seconds"` is for the Claude search; Exa and Tavily get at most 30 s each. `--no-web-search` turns it off for one session. The built-in WebSearch stays hidden either way. The summary before launch shows the order the session uses.
- **Pre-approved** (`"permissions": {"allow": ["mcp__web-search__web_search"]}`), so it never waits for a prompt or an auto-mode check.
- **Not with your own `--mcp-config`**: then claude-local adds nothing to it.
- **Not signed in** (`claude` was never logged in to claude.ai): each search returns an error that says to run `claude` and `/login`. `--bare` can't be used for the search, because it never reads the subscription login.
- **Privacy:** the search queries go to Exa, and to Tavily or Anthropic when a later backend answers; your code, prompts and the local model's answers don't.

| Test (2026-12-05, Claude Code 2.1.337) | Result |
|---|---|
| Headless search alone (`claude -p … --model haiku --tools WebSearch`) | 5 real results with URLs in 10–12 s; Claude Code values it at about 1.3 US cents of plan usage |
| `claude-local --no-mcp -p` on Basalt, Qwen4 35B A3B: "latest vLLM release, 2 headline changes, read the release page" | `web_search` → `WebFetch` on the GitHub releases page → a correct answer with sources, 30 s, 3 turns; the built-in WebSearch was not offered |
| 2026-12-07, real Exa, Tavily and Claude: the chain alone, then with Exa unreachable, then with a wrong Tavily key | Exa 0.3–0.5 s; with Exa unreachable Tavily answered (0.3 s), with a wrong Tavily key Claude answered (19 s), each with the note |
| 2026-12-07, `claude-local --no-mcp -p` on LM Studio (Qwen4 35B A3B Uncensored on the Spark): "latest vLLM release and date" | one `web_search` (answered by Exa) → v0.34.0, 16 Nov 2026, with the GitHub source; 31 s, 2 turns, no WebFetch needed |

### Tool search (claude-local)

Claude Code can leave MCP tool definitions out of each request until the model asks for one: its `ToolSearch` tool answers `select:NAME` with `tool_reference` blocks, and the server adds those tools' definitions. That needs Claude Code's experimental betas, which claude-local otherwise turns off (`CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`) because not every server accepts the extra request fields; `ENABLE_TOOL_SEARCH=true` alone changes nothing while they are off.

- **When it is on:** `"tool_search"` under `"claude"`: `"auto"` (default) turns it on for Basalt servers (`owned_by: "basalt"` in `/v1/models`) and LM Studio, where it was tested; `true` for every server; `false` never. The launch summary shows a *Tool search* row.
- **What changes:** `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` is not set and `ENABLE_TOOL_SEARCH=true` is. The config's `"mcp_tools"` lists are not applied, since tool search already keeps the definitions out and the model then sees every tool with its own description. A `--mcp-tools` flag still applies. codex-local is unchanged.
- **Who adds a found tool:** Basalt does it itself. LM Studio refuses a `tool_reference` block inside a `tool_result` (`content.0.type: Invalid literal value, expected "text"`), and Claude Code then sends every tool in full for the rest of the session. So for LM Studio, and for other servers with `"tool_search": true`, the compatibility shim does the server's part (`--resolve-tool-refs`): each `tool_reference` becomes a short text block, the tools it names lose `defer_loading`, and deferred tools nobody asked for are left out of `tools`. Without the shim (`--no-shim`), `"auto"` leaves tool search off for LM Studio.
- **Cost of loading a tool:** the tool list changes, so the server's prompt cache misses once and the whole prompt is read again: about 15 s for 23K tokens on LM Studio (Spark), under 4 s on Basalt.
- **Weak models:** the model has to write `select:` queries with exact tool names. An 8B model got it wrong (`select:comfy-gateway get_queue`) and found nothing; the 35B models wrote them right every time.

| Test (2026-12-08, Claude Code 2.1.339, comfy-gateway's 114 tools, "call get_queue") | First prompt | Result |
|---|---|---|
| Basalt on the DGX Spark, Qwen4 35B A3B, `"mcp_tools"` cut to 6 tools, no tool search | 30,426 tokens | called `get_queue`; 13 s |
| The same, all 114 tools, tool search | 23,683 tokens | `ToolSearch` → `get_queue`; 10 s |
| Basalt on the Windows workstation, the same two runs | 30,426 / 23,683 tokens | both called `get_queue`; 3 s each |
| All 114 tools, no tool search (for scale) | 114,257 tokens | |
| LM Studio (Mac, qwen3-vl-8b), tool search | 27K tokens | request accepted; the model's search query was wrong |
| LM Studio (Spark, qwen4-35b-a3b-uncensored, 64K context), `"mcp_tools"` cut to 6 tools | 29,897 tokens | called `get_queue`; 20 s |
| The same, tool search, no shim fix | 23,445 tokens | search right, then LM Studio refused the `tool_reference`; Claude Code fell back to all tools: 113,911 tokens, over the 64K context (3 of 3 runs) |
| The same, tool search through the shim | 23,432 tokens | 4 of 4 runs right: `get_queue` by name (2 runs, 29 s and 82 s), found from a description of what it does (32 s), and `get_queue` + `describe_workflow` (141 s) |

### Keeping only some tools of a server (`--mcp-tools`)

Without tool search (see above; codex-local, and claude-local on servers other than Basalt), every tool of every loaded MCP server goes into every request in full. One server can be most of the prompt: comfy-gateway's 113 tools are 293 KB, about 77K tokens. `--mcp-tools` keeps only the tools a session needs:

```bash
claude-local --mcp-tools 'comfy-gateway:queue_run,get_run,describe_workflow,run_edit_image_qwen*'
```

- **How:** the server's command is wrapped in `launcher/mcp_filter.py`, a small stdio proxy that passes every message through but removes the other tools from the `tools/list` answer, and refuses a call to one of them. Patterns are shell wildcards, matched case-sensitively on the tool's own name (`queue_run`, not `mcp__comfy-gateway__queue_run`). A pattern that matches no tool is noted on the server's stderr.
- **Claude Code:** with `--mcp-tools` alone, or with `--mcp-servers`, the picked servers go into the session file, the filtered ones wrapped. With `--mcp` (or "All MCP servers"), only the filtered servers go into a session file passed with `--mcp-config`, without `--strict-mcp-config`: an entry there replaces the same-named server from your config, so the rest load as usual.
- **Codex:** the wrap is two `-c` overrides, `mcp_servers.NAME.command` and `.args`. With `--mcp-tools` alone, everything else is turned off as with `--no-mcp`, and the named servers are turned on. Reading the servers' commands from `config.toml` needs Python 3.11 or newer.
- **Limits:** URL (HTTP) servers can't be filtered: naming one with `--mcp-tools` is an error, and one in `"mcp_tools"` is skipped with a warning. The server's own instructions (comfy-gateway's are 4 KB) still describe all of its tools.

| Test (2026-12-03, Claude Code 2.1.335, Codex 0.172) | Result |
|---|---|
| Claude Code, comfy-gateway only, request recorded | 113 tools, 434 KB → `queue_run,get_run,describe_workflow,run_edit_image_qwen*`: 7 tools, 162 KB |
| Claude Code, all 13 servers, comfy-gateway filtered with `--mcp-config` (not strict) | comfy-gateway loaded once, with its 7 tools; the other 12 servers unchanged |
| Codex, comfy-gateway only, request recorded | the same 7 tools; request 79 KB |
| Live `claude-local --model "Inkling 2 Mini" --mcp-tools comfy-gateway:list_workflows,get_queue -p …` (Basalt) | called `list_workflows` through the filter and saw only those 2 tools; 13 s |

---

## Project layout

```text
local-ai-launcher/
  bin/claude-local, bin/codex-local, bin/local-ai-launcher   entry points (symlinked into ~/bin)
  launcher/common.py          errors, output, URL checks, HTTP, secret handling
  launcher/config.py          config file + environment overrides → endpoints
  launcher/providers.py       LM Studio, vLLM and cloud (OpenAI-compatible) providers, LM Link devices, planned Ollama
  launcher/models.py          model metadata and how it is shown
  launcher/terminal_ui.py     arrow-key / numbered menus, confirmation
  launcher/selection.py       shared argument splitting, server/model selection, summary
  launcher/claude.py          claude-local
  launcher/tool_filter.py     --mcp-tools / "mcp_tools": parsing and wrapping a server's command
  launcher/tool_search.py     claude-local: when Claude Code's tool search is turned on
  launcher/mcp_filter.py      stdio proxy that keeps only some tools of an MCP server
  launcher/compat_shim.py     127.0.0.1 compatibility shim (system/developer messages)
  launcher/web_search.py      claude-local's web_search settings and MCP server entry
  launcher/web_search_mcp.py  stdio MCP server: web search through Exa, Tavily or headless Claude Code
  launcher/codex.py           codex-local
  launcher/doctor.py          local-ai-launcher doctor
  config/config.example.json  template; config.json is your copy (git-ignored)
  tests/                      unit, end-to-end (fake LM Studio / vLLM + fake CLIs), pty menu and shim tests
  install.sh                  symlinks into ~/bin, PATH line, config copy
```

Adding a provider means a new class in `providers.py` (see `VLLMProvider`): `probe()` returns the loaded models, plus the two base URLs. Menus, launchers and doctor pick it up from `PROVIDERS`.

## Tests

```bash
python3 -m unittest discover -s tests -v      # 98 tests, about 65 s, no real servers needed
```
