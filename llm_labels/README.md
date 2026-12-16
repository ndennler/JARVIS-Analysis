# LLM labeling code

This folder shows how LLMs labeled the students' conversations with the AI assistant. There are three sets of labels:

- **AI fluency:** 11 behaviors, such as clarifying a goal or checking facts.
- **Engineering behaviors:** 17 kinds of request, such as calculations or design trade-offs. The code calls these
  "request types" or the "JARVIS score".
- **Engine architecture:** which messages discuss the choice of compressor, turbine, and combustor, and who proposed or
  recommended what.

**The code is here for reference and can't be run from this repository.** It needs the raw chats, which are not shared
because they could identify participants. You don't need it to reproduce the figures: the de-identified labels are in
[`../data/`](../data/), and `../run_all.py` uses only those.

## Where to find things

| Looking for | Go to |
|---|---|
| Short definitions of every behavior | [`../docs/behavior_definitions.md`](../docs/behavior_definitions.md) |
| AI-fluency prompts | [`data/metadata/labeling_utils.py`](data/metadata/labeling_utils.py): `BEHAVIOR_PROMPTS` (one per behavior) and `PROMPT_TEMPLATE` (the text around it) |
| Engineering prompts | [`data/metadata/request_type_prompts.py`](data/metadata/request_type_prompts.py): `REQUEST_TYPE_PROMPTS` and `PROMPT_TEMPLATE` |
| Engine-architecture prompts | `PROMPT_TEMPLATE` in [`label_engine_architecture.py`](label_engine_architecture.py) and [`label_engine_architecture_stances.py`](label_engine_architecture_stances.py) |
| Keywords that select architecture discussions | `COMPONENT_KEYWORDS` in [`label_engine_architecture.py`](label_engine_architecture.py) |
| Relevance-check and attachment-description prompts | `PROMPT_TEMPLATE` in [`check_conversation_relevance.py`](check_conversation_relevance.py) and [`describe_attachments.py`](describe_attachments.py) |
| How conversations are split by day | `split_by_day` in [`01_partition_conversations.py`](01_partition_conversations.py) |
| How a conversation is formatted for the LLM | `format_conversation` in [`02_calculate_AI_fluency.py`](02_calculate_AI_fluency.py) |
| Required format of the LLM's answer | `RESPONSE_SCHEMA` in [`data/metadata/labeling_utils.py`](data/metadata/labeling_utils.py) |
| API settings (token limits, reasoning effort, batching) | [`data/metadata/providers/`](data/metadata/providers/), one file per service |
| Local model settings (Qwen, Gemma) | [`llm_serving/`](llm_serving/) |
| Program dates | [`parameters.py`](parameters.py) |
| The resulting labels | [`../data/`](../data/): `conversation_labels_*.csv`; columns are described in the [main README](../README.md) |
| The human labeling interface | [`../interactive_labeling/`](../interactive_labeling/) |

**Withheld examples:** most examples in the engineering prompts quoted students. They are replaced here by
`[example withheld: student message]`, but the LLMs saw the originals. The rest of the prompt text is in the files above.

## How the labeling works

### 1. Prepare the conversations

| Script | What it does |
|---|---|
| `describe_attachments.py` | Has a local Qwen model write a short description of each uploaded file. |
| `01_partition_conversations.py` | Writes one CSV per user, adds the attachment descriptions, and shortens messages over 8,000 characters. Conversations that span several days are split into day-parts. A day starts at 6 am, and there is no split if the pause is under 30 minutes. |
| `check_conversation_relevance.py` | Has the local Qwen model decide whether each conversation is about the challenge. |

The relevance check only affects conversations from 31 January 2026 on, after the program ended. Script `01` is therefore
run twice: once to create the input for the check, and again to apply its result.

### 2. Label the behaviors

| Script | What it does |
|---|---|
| `02_calculate_AI_fluency.py` | Labels the 11 AI-fluency behaviors. |
| `03_compile_ai_fluency_labels.py` | Combines one model's AI-fluency labels into a CSV. |
| `04_calculate_JARVIS_score.py` | Labels the 17 engineering behaviors. |
| `05_compile_JARVIS_labels.py` | Combines one model's engineering labels into a CSV. |

- Each behavior gets its own LLM call, which sees the conversation and returns whether the behavior is present and in
  which user messages.
- A conversation too long for one call is split in half, repeatedly if needed. A behavior counts as present if it is
  found in any piece.
- The prompts ask for at most 10 message numbers, so a count of 10 can mean "10 or more".
- The scripts are run once per model. The released labels come from five: Claude Sonnet 4.5, Claude Sonnet 5,
  GPT-5.6 Luna, Qwen3.5-35B, and Gemma 4 26B.

For example, with the raw data in place:

```bash
python 02_calculate_AI_fluency.py --provider openai --model gpt-5.6-luna
python 03_compile_ai_fluency_labels.py --model gpt-5.6-luna
```

### 3. Label the engine-architecture discussions

| Script | What it does |
|---|---|
| `label_engine_architecture.py` | Finds candidate conversations by keyword, then has an LLM pick out the messages about choosing the architecture of each component. |
| `label_engine_architecture_stances.py` | Takes the week-1 messages found above and labels each one's option and stance, e.g. the AI recommends it or the student rejects it. |
| `label_compressor_architecture.py` | An earlier version covering only the compressor and turbine. Keep it: the two scripts above import functions from it. |

## Adapting it to other data

- **Behaviors:** edit `BEHAVIOR_PROMPTS` or `REQUEST_TYPE_PROMPTS`. The labeling scripts take their list of behaviors
  from these.
- **Models:** pass `--provider` and `--model` to scripts `02` and `04`. A provider is a file in
  `data/metadata/providers/`; `dummy` makes no API calls and is useful for testing.
- **API keys:** the scripts read a `.env` file in the repository root (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or
  `PARLEY_API_KEY` for MIT's AI gateway).
- **Local models:** start a server with `llm_serving/serve_qwen.py` or `serve_gemma.py`, then use `--provider vllm`. The
  settings are tuned for a GPU with 32 GB of memory.
- **Packages:** the main `requirements.txt` doesn't cover this folder. Check each script's imports; the labeling scripts
  need at least `pandas`, `tiktoken`, `tqdm`, `python-dotenv`, and the provider's SDK.
