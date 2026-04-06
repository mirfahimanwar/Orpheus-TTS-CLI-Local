# Orpheus TTS — One-Click Windows Installer

Local TTS with **genuine paralinguistic audio** — laughter, sighs, gasps, sobs, and more.  
Based on [canopylabs/orpheus-3b-0.1-ft](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft), a 3B LLaMA-3 fine-tune with SNAC audio codec.

---

## Quick Start

> **One-time prerequisite — HuggingFace access:**  
> Both model repos are gated. Before running `setup.ps1`, you must:
> 1. Create a HuggingFace account and visit these two pages to accept the license:
>    - https://huggingface.co/canopylabs/orpheus-3b-0.1-ft
>    - https://huggingface.co/canopylabs/orpheus-3b-0.1-pretrained
> 2. Create a token at https://huggingface.co/settings/tokens  
>    *(Fine-grained → check "Read access to contents of all public gated repos you can access")*
> 3. Run `huggingface-cli login` (inside the activated venv) and paste your token.

```powershell
# 1. Install (one-time, ~10 min + 6 GB download)
. .\setup.ps1

# 1b. First-time HuggingFace login (paste your HF token when prompted)
huggingface-cli login

# 2. Basic synthesis
python orpheus_tts.py "Hello there, nice to meet you."

# 3. With emotion tag + play immediately
python orpheus_tts.py "That is hilarious! <laugh> I cannot believe it." --play

# 4. Choose a voice + output file
python orpheus_tts.py "I am so tired. <sigh> Let us get this over with." --voice leah --out out.wav

# 5. Interactive mode
python orpheus_tts.py --interactive
```

WAV files are saved to `output/session_<timestamp>/NNN.wav` by default.

If you have already downloaded the model weights into a `model/` folder next
to this script (for example via `hf download ... --local-dir ./model`), the
CLI will prefer the local copy and will not attempt to fetch from HuggingFace.

---

## Emotion Tags

Orpheus produces **real audio events** — not just prosody changes. `<laugh>` makes the model emit an actual laugh sound.

| Tag | What it produces |
|---|---|
| `<laugh>` | Audible laugh (light to moderate) |
| `<chuckle>` | Quiet, brief chuckle |
| `<sigh>` | Exhale / sigh |
| `<cough>` | Cough |
| `<sniffle>` | Nasal sniff |
| `<groan>` | Frustrated or pained groan |
| `<yawn>` | Yawn before or after speech |
| `<gasp>` | Sudden intake of breath |
| `<giggle>` | Soft, light giggle |

### Placement rules

**Put the tag AFTER the phrase that triggers it**, not before — the model uses preceding context to generate the emotion:

```
✅  "That is so funny! <laugh> I cannot stop."
✅  "I cannot do this anymore. <sigh> It hurts too much."
✅  "<cough> Alright, let us begin."   ← start-of-utterance cough is fine
⚠️  "<laugh> That is so funny!"          ← less natural, model has no context yet
```

### Intensity tricks

Chain tags for stronger expression:
```
"No... <sigh> Please, no... <groan> Why did this happen?"
"Wait, what?! <gasp> Are you serious? <laugh> Oh wow."
```

---

## Voices

| Voice | Gender | Character |
|---|---|---|
| `tara` (default) | Female | Warm, natural, versatile |
| `leah` | Female | Clear, expressive — best for emotion tags |
| `jess` | Female | Bright, energetic |
| `zoe` | Female | Soft, calm |
| `leo` | Male | Deep, confident |
| `dan` | Male | Casual, natural |
| `mia` | Female | Gentle |
| `zac` | Male | Energetic |

> **Best for emotion tags:** `leah` and `tara` tend to produce the most convincing paralinguistic events.

---

## Voice Cloning (Zero-Shot)

Clone a voice from a short WAV file — no training needed.  
Requires `librosa` (`pip install librosa`) and an internet connection the first time (downloads the ~6 GB pretrained model separately from the default finetune model).

```powershell
# One-shot
python orpheus_tts.py "Say this in my voice!" `
    --ref-audio vivian.wav `
    --ref-text "Hello, my name is Vivian, and I am your assistant." `
    --play

# Interactive — load cloning reference at startup
python orpheus_tts.py --interactive `
    --ref-audio vivian.wav `
    --ref-text "Hello, my name is Vivian."
```

`--ref-audio` automatically selects `canopylabs/orpheus-3b-0.1-pretrained`. Override with `--model` if needed.

### Tips for best results

| Factor | Recommendation |
|---|---|
| Clip length | 5–20 seconds; longer = more reliable |
| Audio quality | Clean, minimal background noise |
| Transcript accuracy | Must match the audio **verbatim** |
| Variability | Results vary between runs — try `--seed 1`, `--seed 2`, etc. |
| Temperature | `--temp 0.5` gives more stable cloning |

---

## Full CLI Reference

```
python orpheus_tts.py <text> [options]
python orpheus_tts.py --interactive

Positional:
  text               Text to synthesize (use quotes)

Output:
  --out FILE, -o     Save to specific WAV path
  --play             Play audio immediately after generation (requires sounddevice)

Voice & model:
  --voice NAME       Voice name (default: tara)
                     Options: tara leah jess zoe leo dan mia zac
  --model MODEL_ID   HuggingFace model ID
                     (default: canopylabs/orpheus-tts-0.1-finetune-prod)
  --ref-audio FILE   Reference WAV for zero-shot voice cloning
                     (auto-selects canopylabs/orpheus-3b-0.1-pretrained)
  --ref-text TEXT    Verbatim transcript of the reference audio

Generation:
  --temp T           Sampling temperature (default: 0.6)
                     Higher = more varied/expressive, lower = more stable
  --top-p P          Nucleus sampling (default: 0.9)
  --rep-penalty R    Repetition penalty (default: 1.1)
  --max-tokens N     Max new tokens to generate (default: 8192 ≈ 15s)
  --seed N           Random seed for reproducibility

Mode:
  --interactive, -i  Interactive prompt loop with live commands
```

### Interactive mode commands

```
/voice <name>    Switch voice
/temp <value>    Change temperature
/top-p <value>   Change top-p
/seed <n>        Set seed
/noseed          Clear seed
/play            Enable auto-play
/noplay          Disable auto-play
/refaudio PATH   Set reference audio for voice cloning
/reftext TEXT    Set reference transcript
/noclone         Disable cloning, revert to named voice
/quit            Exit
```

---

## Requirements

| Component | Requirement |
|---|---|
| Python | 3.10+ |
| GPU | NVIDIA with CUDA 12.8 drivers (`nvidia-smi` should show 12.x) |
| VRAM | ~6–8 GB (BF16 weights) |
| Disk | ~6 GB for model weights (downloaded to HuggingFace cache on first run) |
| HuggingFace | Account + accepted license on both `canopylabs/orpheus-3b-0.1-ft` and `canopylabs/orpheus-3b-0.1-pretrained` |

---

## Generation Parameters — Tuning Guide

| Goal | Settings |
|---|---|
| Most stable, consistent | `--temp 0.4 --rep-penalty 1.2` |
| Default balance | `--temp 0.6 --rep-penalty 1.1` |
| More expressive / emotional | `--temp 0.8 --rep-penalty 1.05` |
| Reproduce a specific take | `--seed 42` + same text + same voice |

---

## How It Works

1. Text + voice name → formatted as a prompt for the LLaMA-3 backbone
2. The model generates **SNAC tokens** — a special token vocabulary that encodes 3 codebook levels of audio
3. SNAC decoder converts the token stream → PCM audio at 24 kHz
4. Emotion tags in the text condition the model to produce the corresponding paralinguistic audio events
