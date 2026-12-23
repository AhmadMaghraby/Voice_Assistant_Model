# Surgery Voice Assistant

An offline voice pipeline for the operating room. It listens to the doctor, turns speech into text, and returns a structured **intent** as JSON. It understands Egyptian Arabic, Modern Standard Arabic, English and Arabic-English code-switching.

> **Status: prototype (2026-12-23).** The three models run end to end and are ready for integration. Accuracy and speed are **not** sufficient for real surgical use. See [Results](#results) and [Known limitations](#known-limitations).

## Contents

- [Pipeline](#pipeline)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Integration guide](#integration-guide)
- [Results](#results)
- [Project status](#project-status)
- [Known limitations](#known-limitations)
- [Repository layout](#repository-layout)
- [Development](#development)

## Pipeline

```mermaid
flowchart LR
    MIC[Microphone / WAV] --> VAD[1. VAD<br/>Silero]
    VAD --> ASR[2. ASR<br/>Whisper]
    ASR --> INT[3. Intent<br/>Rules]
    INT --> JSON[JSON]
    JSON -.-> BRAIN[Brain / LLM / Tools<br/>other team members]
```

| Stage | Model | What it does |
|---|---|---|
| 1. VAD | Silero VAD | Cuts the audio into spoken sentences |
| 2. ASR | [Egyptian code-switching Whisper large-v3-turbo](https://huggingface.co/mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching) (MIT), int8 on CPU with `faster-whisper` | Speech to text. Language detection is limited to Arabic and English |
| 3. Intent | Rule-based (text files, no LLM) | Intent, tool, negation and whether it is safe to act |

Speech processing runs locally. An internet connection is needed only to install packages and download models the first time.

**Design principle:** a wrong action is worse than a missed command. When in doubt, the system asks for confirmation or does nothing.

## Quick start

Tested on Windows x64 with Python 3.13.3.

```powershell
git clone https://github.com/AhmadMaghraby/Voice_Assistant_Model.git
cd Voice_Assistant_Model
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock-py313.txt
python -m pytest -q
```

Expected: `318 passed`. The tests need no models and no microphone.

Try the intent stage right away (no model download):

```powershell
python -m shared.intent_pipeline --text
```

### Speech model (required for the reported accuracy)

The default ASR model is about 820 MB and is **not stored in Git**. Get the folder from the project owner and place it here:

```
outputs/models/egyptian-turbo-int8/
```

Without it the code prints a warning and uses `large-v3-turbo` (about 1.6 GB, downloaded on first use), which is much weaker on mixed Egyptian-English speech. To build the folder yourself, see [model2_asr/README.md](model2_asr/README.md).

## Usage

| Command | Input |
|---|---|
| `python -m shared.intent_pipeline` | Microphone (`Ctrl+C` to stop) |
| `python -m shared.intent_pipeline --wav recording.wav` | Audio file |
| `python -m shared.intent_pipeline --text` | Typed sentences |
| `python -m shared.transcribe` | Microphone, prints only the transcript |
| `python -m shared.transcribe --wav recording.wav` | Audio file, prints only the transcript |

Useful options: `--model large-v3-turbo` (original Whisper), `--language ar|en` (default `auto`), `--device` (microphone).

## Integration guide

`shared.intent_pipeline` prints **one JSON object per sentence** on stdout. Logs and warnings go to stderr. Nothing is executed and nothing is spoken.

```json
{"event_id": "4b51de78...", "start_s": 0.0, "end_s": 0.0,
 "text": "turn on the suction", "raw_text": "turn on the suction",
 "language": "en", "uncertain": false,
 "intent": "equipment_action", "tool": "suction", "step": null,
 "params": {"power": "on"}, "negated": false,
 "needs_confirmation": false, "safe_to_act": true,
 "confidence": 1.0, "reasons": []}
```

| Field | Meaning |
|---|---|
| `text` / `raw_text` | Transcript after and before term normalization |
| `language` | `ar` or `en` |
| `uncertain` | The speech model is not confident |
| `intent`, `tool`, `step`, `params` | What the doctor asked for |
| `negated` | The sentence was a "don't". **Never execute it** |
| `needs_confirmation` | Ask the doctor before doing anything |
| `safe_to_act` | `true` only when no confirmation is needed, not negated, not uncertain, and the intent is known |
| `reasons` | Why the system is hesitating |

### Rules for the brain

1. Execute only when `safe_to_act` is `true`.
2. When `needs_confirmation` is `true` and `negated` is `false`, ask the doctor first.
3. The pipeline keeps **no state**. The brain must remember the pending question and apply the next `confirm` or `cancel` to it. A `confirm` with nothing pending must be ignored.
4. There is **no wake word** in this mode: every detected sentence is processed.

### Supported intents

| Intent | Example |
|---|---|
| `request_tool` | هات الـ clamp |
| `ask_tool_location` | فين المشرط |
| `equipment_action` | turn on the suction |
| `count_items` | كام gauze معانا |
| `ask_missing` | Did I forget anything |
| `ask_step` / `report_step` | إيه الخطوة اللي بعد كده / سجل إن الـ closure خلصت |
| `ask_vital` | What is the blood pressure |
| `set_reminder` | فكرني أشيل الـ drain |
| `repeat_last` | عيد آخر حاجة قلتها |
| `dismiss_alert` | وقف التنبيه |
| `close_checklist` | Close the checklist |
| `end_session` | خلصنا العملية |
| `confirm` / `cancel` | أيوه / لأ |
| `unclear` | هو الـ gauze ناقص (known tool, unclear request) |
| `other` | Not a command |

**Supported tools:** `clamp`, `scalpel`, `forceps`, `suture`, `retractor`, `suction`, `gauze`, `drain`.
Add tools and spellings in [model3_intent/tools.txt](model3_intent/tools.txt), and phrasings in [model3_intent/patterns.txt](model3_intent/patterns.txt).

## Results

All numbers are from 2026-12-23. **The samples are small, so differences of a few points can be chance.**

### Speech recognition (Word Error Rate, lower is better)

| Test set | Clips | `large-v3-turbo` | **Egyptian turbo (default)** |
|---|---|---|---|
| Egyptian mixed with English ([Perle-ai](https://huggingface.co/datasets/Perle-ai/ASR_Code_Switch)) | 15 | 52.7% | **26.7%** |
| Modern Standard Arabic (FLEURS) | 15 | 13.1% | **12.1%** |
| English (FLEURS) | 15 | 5.2% | **4.6%** |
| Our surgery commands (1 speaker) | 20 | 53.5% | **51.2%** |
| Tool names recognised in our commands | 14 | **5** | 4 |

### Speech recognition in noise (validation, first results)

Public data only, development half. The full comparison needs a GPU and has **not run yet**; the final test set is still unused.

WER, % [95% interval], average of mixed, MSA and English, 24 clips:

| Condition | Egyptian turbo (default) | Cohere Transcribe 2.0 nano (candidate) |
|---|---|---|
| Clean | 12.6 [7.5, 17.5] | 11.9 [8.7, 15.2] |
| Everyday noise, 5 dB | 27.9 [18.7, 40.7] | 21.0 [13.5, 29.5] |
| People talking, 5 dB | 37.6 [32.5, 42.6] | 20.2 [16.0, 24.9] |

The candidate is also about 5 times faster on the CPU, but it often writes English words in Arabic letters. The default stays until the full comparison is done.

The VAD loses 0.04% of the speech on clean audio, 1.7% over all noises, and 6.0% with people talking at 0 dB (90 clips). To repeat or finish the comparison, use [the notebook](finetuning/kaggle_asr_validation.ipynb) on Google Colab or Kaggle ([steps in Arabic](finetuning/README.md)).

### Intent (typed sentences, sealed held-out set)

| Language | Correct |
|---|---|
| Egyptian Arabic | 31/33 |
| Modern Standard Arabic | 27/29 |
| English | 33/33 |
| Mixed | 30/31 |
| **Total** | **121/126**, 0 wrong actions |

These sentences were written by the same developer as the rules, so real speech scores lower.

### End to end (VAD, ASR, Intent)

| Test | Result | Wrong actions |
|---|---|---|
| Our recorded commands (1 speaker) | 9/20 understood, 4 safe without asking | 0 |
| Synthesized English commands | 6/6 | 0 |

Time per command: about **35 seconds** on the development laptop (AMD CPU, 16 GB RAM, no GPU).

## Project status

### Done

- [x] VAD with Silero, on files and on a live audio stream
- [x] ASR with a public Egyptian code-switching Whisper model
- [x] Language detection restricted to Arabic and English
- [x] One encoder pass per command (about half the previous time)
- [x] Rule-based intent with negation and confirmation handling
- [x] JSON output for integration
- [x] Fine-tuning tooling (recording, splitting, LoRA training, export)
- [x] Transcript-only command (`shared.transcribe`)
- [x] Validation tooling for VAD and ASR in noise: fixed dev / final split, confidence intervals, GPU notebook
- [x] Automated tests (318)

### Not done

- [ ] Full comparison of speech models, noise reduction and public fine-tuning on a GPU ([notebook](finetuning/kaggle_asr_validation.ipynb) ready, not run yet)
- [ ] Fine-tuning on our own commands (the code is ready, more recordings are needed)
- [ ] Recordings from several speakers (only a small set from two speakers exists, not published)
- [ ] Integration with the brain, the LLM and the surgical tools
- [ ] Final command list and tool names from the team
- [ ] Validation after integration

### Not tested

- [ ] Live microphone session with the speech models
- [ ] Real operating room noise
- [ ] GPU or target hardware

## Known limitations

| Limitation | Impact | Suggested next step |
|---|---|---|
| Tool names are often misheard | 11 of 20 recorded commands were not understood | Record tool-rich commands from several speakers and fine-tune with LoRA ([finetuning/](finetuning/README.md)) |
| About 35 s per command on CPU | Too slow for live use | Run on an NVIDIA GPU and measure again |
| Small test sets, one speaker for our commands | Real accuracy is unknown | Build a larger test set that is never used for training |
| Only 8 tools | Other tools are ignored or unclear | Extend `tools.txt` from the team's list |
| Noise: people talking nearby | At 0 dB babble the VAD drops 6% of the speech, and other people's speech is transcribed as if it were the doctor's | Close-talking microphone; finish the GPU comparison |
| Not clinically validated | **Do not use on patients** | Validate with doctors after integration |

## Repository layout

| Path | Content |
|---|---|
| [model1_vad/](model1_vad/README.md) | Model 1: Silero VAD |
| [model2_asr/](model2_asr/README.md) | Model 2: Whisper ASR, term aliases, evaluation |
| [model3_intent/](model3_intent/README.md) | Model 3: intent rules and evaluation |
| `shared/` | Pipeline, data contracts, microphone, `intent_pipeline.py` |
| `asr_validation/` | Validation of VAD and ASR on public data, clean and in noise |
| [finetuning/](finetuning/README.md) | Data collection, LoRA training, GPU notebooks |
| [module4_assistant/](module4_assistant/README.md) | Demo reply logic. **Not part of the deliverable**: replies belong to the team's LLM and brain |

## Development

```powershell
python -m pytest -q                      # all tests
python -m model3_intent.evaluate         # intent accuracy; WRONG ACTIONS must stay 0
python -m model3_intent.robustness       # intent under noisy text
python -m asr_validation.run vad         # VAD settings in noise; the ASR steps (dev, final) need a GPU
python benchmark_latency.py --wav recording.wav
```

Further reading (some documents are in Arabic): [ARCHITECTURE.md](ARCHITECTURE.md), [ASR_STRATEGY.md](ASR_STRATEGY.md), [DEVELOPMENT.md](DEVELOPMENT.md).

Audio recordings, `data/` and `outputs/` are ignored by Git. Keep recordings and their transcripts private.
