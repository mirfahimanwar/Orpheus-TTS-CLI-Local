"""
orpheus_tts.py -- CLI for Orpheus TTS (canopylabs/orpheus-tts-0.1-finetune-prod)

Uses transformers + SNAC for fully local inference (no vllm, no cloud API).

QUICK START:
  python orpheus_tts.py "Hello there, nice to meet you."
  python orpheus_tts.py "That is hilarious! <laugh> I cannot believe it." --play
  python orpheus_tts.py "I am so tired. <sigh> Let us just get this over with." --voice leah
  python orpheus_tts.py --interactive

FULL USAGE:
  python orpheus_tts.py <text>        [--out FILE] [--play] [--voice NAME]
                                       [--temp T] [--top-p P] [--rep-penalty R]
                                       [--max-tokens N] [--seed N] [--model MODEL_ID]
  python orpheus_tts.py --interactive [--voice NAME]

FIRST RUN:
  The model (~6 GB) and SNAC decoder (~50 MB) download from HuggingFace on first run.
  If the model requires gated agreement, log in first:
    huggingface-cli login

VOICES (built-in, no reference audio needed):
  tara   (default, female -- warm, natural)
  leah   (female -- clear, expressive)
  jess   (female -- bright, energetic)
  zoe    (female -- soft, calm)
  leo    (male -- deep, confident)
  dan    (male -- casual, natural)
  mia    (female -- gentle)
  zac    (male -- energetic)

EMOTION TAGS (use angle brackets, insert at the POINT the emotion occurs):
    <laugh>   <chuckle>   <sigh>    <cough>
    <sniffle> <groan>     <yawn>    <gasp>
    <giggle>

  PLACEMENT TIP: put the tag AFTER the phrase that triggers it, not before.
    GOOD: "That is so funny! <laugh> I cannot stop."
    WEAK: "<laugh> That is so funny!"

  CHAINING TAGS for stronger effect:
    "No... <sigh> I cannot believe this... <groan> Why?"

  MOST EXPRESSIVE VOICES: leah and tara.  Raise --temp to 0.8 for more variety.

GENERATION PARAMETERS:
  --temp        sampling temperature (default 0.6, range 0.1-1.0)
                higher = more varied/expressive, lower = more stable
  --top-p       nucleus sampling (default 0.9)
  --rep-penalty repetition penalty (default 1.1, raise to 1.3 for faster speech)
  --max-tokens  max new tokens to generate (default 8192 ≈ 15s audio)
  --seed        random seed for reproducibility

MODELS:
  canopylabs/orpheus-tts-0.1-finetune-prod  (default, best for tags)
  canopylabs/orpheus-3b-0.1-ft              (alternate; requires HF agreement)
"""

import argparse
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

# ── Optional playback ────────────────────────────────────────────────────────
try:
    import sounddevice as sd
    _HAS_SOUNDDEVICE = True
except ImportError:
    _HAS_SOUNDDEVICE = False

SAMPLE_RATE = 24000
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_LOCAL_MODEL = os.path.join(ROOT_DIR, "model")
# If a ./model folder exists (downloaded via `hf download --local-dir ./model`),
# use it directly. Otherwise fall back to HF IDs and let transformers use its cache.
DEFAULT_MODEL   = _LOCAL_MODEL if os.path.isdir(_LOCAL_MODEL) else "canopylabs/orpheus-tts-0.1-finetune-prod"
TOKENIZER_MODEL = _LOCAL_MODEL if os.path.isdir(_LOCAL_MODEL) else "canopylabs/orpheus-3b-0.1-pretrained"
SNAC_MODEL_ID = "hubertsiuzdak/snac_24khz"
DEFAULT_VOICE = "tara"
VOICES = ["tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe"]

# Orpheus audio token range:
#   <custom_token_N> has vocab ID = 128256 + N
#   Audio tokens start at <custom_token_10> = ID 128266
#   7 tokens per SNAC frame; offset per frame position = pos * 4096
AUDIO_TOKEN_BASE = 128266
AUDIO_TOKEN_MAX_ID = AUDIO_TOKEN_BASE + 7 * 4096 - 1  # 156929

# End-of-audio token (128258 = <custom_token_2>, eot_id = 128009)
STOP_TOKEN_IDS = [128258, 128009, 128001]

_llm = None
_tokenizer = None
_snac = None


def _check_transformers() -> None:
    try:
        import transformers  # noqa: F401
    except ImportError:
        print(
            "ERROR: transformers is not installed.\n"
            "  Run:  pip install transformers accelerate\n"
            "  Or re-run setup.ps1 (it now includes transformers).",
            file=sys.stderr,
        )
        sys.exit(1)


def _load_models(model_id: str) -> tuple:
    global _llm, _tokenizer, _snac

    if _llm is not None:
        return _llm, _tokenizer, _snac

    _check_transformers()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from snac import SNAC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    _GATED_MSG = (
        "\n  ERROR: Model access denied (403 Gated Repo).\n"
        "  1. Visit https://huggingface.co/canopylabs/orpheus-3b-0.1-ft\n"
        "     and click the access agreement button.\n"
        "  2. Run:  huggingface-cli login\n"
        "     (paste your token from huggingface.co/settings/tokens)\n"
        "  3. Retry this command.\n"
    )

    print(f"Loading tokenizer ({TOKENIZER_MODEL}) ...")
    try:
        _tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    except Exception as e:
        if "gated" in str(e).lower() or "403" in str(e):
            print(_GATED_MSG, file=sys.stderr)
            sys.exit(1)
        # Fall back to same model as LLM if pretrained tokenizer unavailable
        try:
            _tokenizer = AutoTokenizer.from_pretrained(model_id)
        except Exception as e2:
            if "gated" in str(e2).lower() or "403" in str(e2):
                print(_GATED_MSG, file=sys.stderr)
                sys.exit(1)
            raise

    print(f"Loading LLM ({model_id}) ...")
    print("  First run downloads ~6 GB.")
    try:
        # Use the newer 'dtype' kwarg (torch_dtype is deprecated)
        _llm = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
        )
    except Exception as e:
        if "gated" in str(e).lower() or "403" in str(e):
            print(_GATED_MSG, file=sys.stderr)
            sys.exit(1)
        raise
    _llm.eval()

    print(f"Loading SNAC decoder ({SNAC_MODEL_ID}) ...")
    _snac = SNAC.from_pretrained(SNAC_MODEL_ID).eval().to(device)

    # If tokenizer has no pad token set, make it equal to eos to avoid
    # the repeated attention/pad-token warnings during generation.
    try:
        if getattr(_tokenizer, "pad_token_id", None) is None:
            _tokenizer.pad_token_id = _tokenizer.eos_token_id
    except Exception:
        pass

    print("  Models loaded.\n")
    return _llm, _tokenizer, _snac


def _format_prompt(text: str, voice: str, tokenizer) -> torch.Tensor:
    """Build token IDs in the Orpheus prompt format."""
    adapted = f"{voice}: {text}"
    prompt_ids = tokenizer(adapted, return_tensors="pt").input_ids  # [1, L]
    # Wrap: <custom_token_3> + text_tokens + <eot_id> + <custom_token_4> + <custom_token_5> + <custom_token_1>
    start  = torch.tensor([[128259]], dtype=torch.int64)
    suffix = torch.tensor([[128009, 128260, 128261, 128257]], dtype=torch.int64)
    return torch.cat([start, prompt_ids, suffix], dim=1)


def _decode_audio_tokens(audio_ids: list, snac_model, device: str) -> np.ndarray:
    """Convert a list of audio token IDs into a float32 mono audio array."""
    n_frames = len(audio_ids) // 7
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)

    audio_ids = audio_ids[: n_frames * 7]

    codes0, codes1, codes2 = [], [], []
    for i in range(0, len(audio_ids), 7):
        f = audio_ids[i : i + 7]
        # Frame structure (matches encoder_class.py and decoder.py):
        #   pos 0 → CB0 (1 per frame);  offset = 0
        #   pos 1 → CB1;                offset = 4096
        #   pos 2 → CB2;                offset = 8192
        #   pos 3 → CB2;                offset = 12288
        #   pos 4 → CB1;                offset = 16384
        #   pos 5 → CB2;                offset = 20480
        #   pos 6 → CB2;                offset = 24576
        codes0.append(f[0] - AUDIO_TOKEN_BASE)
        codes1.append(f[1] - AUDIO_TOKEN_BASE - 4096)
        codes1.append(f[4] - AUDIO_TOKEN_BASE - 16384)
        codes2.append(f[2] - AUDIO_TOKEN_BASE - 8192)
        codes2.append(f[3] - AUDIO_TOKEN_BASE - 12288)
        codes2.append(f[5] - AUDIO_TOKEN_BASE - 20480)
        codes2.append(f[6] - AUDIO_TOKEN_BASE - 24576)

    t0 = torch.tensor(codes0, dtype=torch.int32, device=device).unsqueeze(0).clamp(0, 4095)
    t1 = torch.tensor(codes1, dtype=torch.int32, device=device).unsqueeze(0).clamp(0, 4095)
    t2 = torch.tensor(codes2, dtype=torch.int32, device=device).unsqueeze(0).clamp(0, 4095)

    with torch.inference_mode():
        audio_hat = snac_model.decode([t0, t1, t2])  # [1, 1, T]

    return audio_hat.squeeze().cpu().float().numpy()


def _generate(
    text: str,
    voice: str,
    temp: float,
    top_p: float,
    rep_penalty: float,
    max_tokens: int,
    seed: int | None,
    model_id: str,
) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    llm, tokenizer, snac = _load_models(model_id)
    input_ids = _format_prompt(text, voice, tokenizer).to(device)
    # Explicit ones mask suppresses the attention_mask/pad_token warnings
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        generated = llm.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temp,
            top_p=top_p,
            repetition_penalty=rep_penalty,
            eos_token_id=STOP_TOKEN_IDS,
        )

    new_tokens = generated[0][input_ids.shape[1]:]
    audio_ids = [t.item() for t in new_tokens if AUDIO_TOKEN_BASE <= t.item() <= AUDIO_TOKEN_MAX_ID]

    if not audio_ids:
        raise RuntimeError(
            "No audio tokens produced. The model may still be downloading, "
            "or the text is too short. Try a longer sentence."
        )

    audio = _decode_audio_tokens(audio_ids, snac, device)
    return audio


def _save(audio: np.ndarray, out_path: str | None) -> str:
    if out_path is None:
        session = int(time.time())
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", f"session_{session}")
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if f.endswith(".wav")]
        idx = len(existing) + 1
        out_path = os.path.join(out_dir, f"{idx:03d}.wav")
    else:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sf.write(out_path, audio, SAMPLE_RATE)
    duration = len(audio) / SAMPLE_RATE
    print(f"  Saved -> {out_path}  ({duration:.2f}s)")
    return out_path


def _play(audio: np.ndarray) -> None:
    if not _HAS_SOUNDDEVICE:
        print("  (install sounddevice for --play support:  pip install sounddevice)")
        return
    sd.play(audio, SAMPLE_RATE)
    sd.wait()


def _run_once(args) -> None:
    t0 = time.time()
    audio = _generate(
        text=args.text,
        voice=args.voice,
        temp=args.temp,
        top_p=args.top_p,
        rep_penalty=args.rep_penalty,
        max_tokens=args.max_tokens,
        seed=args.seed,
        model_id=args.model,
    )
    _save(audio, args.out)
    print(f"  Generated in {time.time() - t0:.1f}s")
    if args.play:
        _play(audio)


def _run_interactive(args) -> None:
    print("Orpheus TTS -- interactive mode")
    print("  Emotion tags: <laugh>  <chuckle>  <sigh>   <cough>")
    print("                <sniffle> <groan>   <yawn>   <gasp>  <giggle>")
    print("  Tip: place tags AFTER the phrase, e.g. 'That is funny! <laugh>'")
    print("  Commands:  /voice <name>   /temp <value>   /top-p <value>")
    print("             /seed <n>       /noseed         /play  /noplay")
    print("             /quit")
    print(f"  Current voice: {args.voice}")
    print()

    voice = args.voice
    temp = args.temp
    top_p = args.top_p
    rep_penalty = args.rep_penalty
    max_tokens = args.max_tokens
    seed = args.seed
    play = args.play

    _load_models(args.model)

    while True:
        try:
            line = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        if line.startswith("/"):
            parts = line.split(None, 1)
            cmd = parts[0].lower()
            val = parts[1].strip() if len(parts) > 1 else ""

            if cmd == "/quit":
                break
            elif cmd == "/voice":
                if val in VOICES:
                    voice = val
                    print(f"  voice -> {voice}")
                else:
                    print(f"  Unknown voice. Options: {', '.join(VOICES)}")
            elif cmd == "/temp":
                try:
                    temp = float(val)
                    print(f"  temp -> {temp}")
                except ValueError:
                    print("  Usage: /temp <float>")
            elif cmd == "/top-p":
                try:
                    top_p = float(val)
                    print(f"  top_p -> {top_p}")
                except ValueError:
                    print("  Usage: /top-p <float>")
            elif cmd == "/seed":
                try:
                    seed = int(val)
                    print(f"  seed -> {seed}")
                except ValueError:
                    print("  Usage: /seed <int>")
            elif cmd == "/noseed":
                seed = None
                print("  seed cleared")
            elif cmd == "/play":
                play = True
                print("  playback enabled")
            elif cmd == "/noplay":
                play = False
                print("  playback disabled")
            else:
                print(f"  Unknown command: {cmd}")
            continue

        t0 = time.time()
        try:
            audio = _generate(
                text=line,
                voice=voice,
                temp=temp,
                top_p=top_p,
                rep_penalty=rep_penalty,
                max_tokens=max_tokens,
                seed=seed,
                model_id=args.model,
            )
            _save(audio, args.out)
            print(f"  Generated in {time.time() - t0:.1f}s")
            if play:
                _play(audio)
        except Exception as e:
            print(f"  Error: {e}")

    print("Bye!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orpheus TTS CLI — local inference via transformers + SNAC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("text", nargs="?", help="Text to synthesize")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive prompt loop")
    parser.add_argument("--out", "-o", metavar="FILE", help="Output WAV path")
    parser.add_argument("--play", action="store_true", help="Play audio immediately after generation")
    parser.add_argument("--voice", default=DEFAULT_VOICE, choices=VOICES, metavar="NAME",
                        help=f"Voice to use (default: {DEFAULT_VOICE}). Options: {', '.join(VOICES)}")
    parser.add_argument("--temp", type=float, default=0.6, metavar="T",
                        help="Sampling temperature (default: 0.6)")
    parser.add_argument("--top-p", type=float, default=0.9, metavar="P", dest="top_p",
                        help="Nucleus sampling probability (default: 0.9)")
    parser.add_argument("--rep-penalty", type=float, default=1.1, metavar="R", dest="rep_penalty",
                        help="Repetition penalty (default: 1.1)")
    parser.add_argument("--max-tokens", type=int, default=8192, metavar="N", dest="max_tokens",
                        help="Max new tokens to generate (default: 8192 ≈ 15s audio)")
    parser.add_argument("--seed", type=int, default=None, metavar="N",
                        help="Random seed for reproducibility")
    parser.add_argument("--model", default=DEFAULT_MODEL, metavar="MODEL_ID",
                        help=f"HuggingFace model ID (default: {DEFAULT_MODEL})")

    args = parser.parse_args()

    if not args.interactive and not args.text:
        parser.print_help()
        sys.exit(0)

    if args.interactive:
        _run_interactive(args)
    else:
        _run_once(args)


if __name__ == "__main__":
    main()
