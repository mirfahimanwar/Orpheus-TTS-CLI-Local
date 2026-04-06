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

VOICE CLONING (zero-shot):
  Requires the pretrained model (~6 GB, separate from the default finetune model)
  and a reference WAV file with a verbatim transcript:

    python orpheus_tts.py "Say this in my voice." \
        --ref-audio vivian.wav --ref-text "Hello, my name is Vivian." --play

  The pretrained model is selected automatically when --ref-audio is used.
  Override with:  --model canopylabs/orpheus-3b-0.1-pretrained

  TIPS:
    - 5-20 second reference clip works best; clear speech, minimal noise.
    - Emotion tags still work in the target text.
    - Results are somewhat variable; try different --seed values.
    - Longer reference clips give more reliable cloning.

MODELS:
  canopylabs/orpheus-tts-0.1-finetune-prod  (default, best for emotion tags)
  canopylabs/orpheus-3b-0.1-ft              (alternate; requires HF agreement)
  canopylabs/orpheus-3b-0.1-pretrained      (required for voice cloning)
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
PRETRAINED_MODEL_ID = "canopylabs/orpheus-3b-0.1-pretrained"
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
_loaded_model_id: str | None = None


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
    global _llm, _tokenizer, _snac, _loaded_model_id

    if _llm is not None and _loaded_model_id == model_id:
        return _llm, _tokenizer, _snac

    # Switching to a different model — unload the cached LLM.
    _llm = None
    _tokenizer = None
    # _snac is model-agnostic; keep it if already loaded.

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
    _loaded_model_id = model_id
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


def _load_audio(path: str) -> np.ndarray:
    """Load an audio file and return a float32 mono array resampled to 24 kHz."""
    try:
        import librosa
    except ImportError:
        raise ImportError(
            "librosa is required for voice cloning.\n"
            "  Run:  pip install librosa"
        )
    audio, _sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def _encode_audio(audio: np.ndarray, snac_model, device: str) -> list:
    """Encode a float32 mono 24 kHz array into a list of Orpheus audio token IDs."""
    waveform = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).to(torch.float32).to(device)
    with torch.inference_mode():
        codes = snac_model.encode(waveform)  # list of 3 code tensors: [CB0, CB1, CB2]
    audio_ids = []
    for i in range(codes[0].shape[1]):
        audio_ids.append(codes[0][0][i].item()           + AUDIO_TOKEN_BASE)
        audio_ids.append(codes[1][0][2 * i].item()       + AUDIO_TOKEN_BASE + 4096)
        audio_ids.append(codes[2][0][4 * i].item()       + AUDIO_TOKEN_BASE + 2 * 4096)
        audio_ids.append(codes[2][0][4 * i + 1].item()   + AUDIO_TOKEN_BASE + 3 * 4096)
        audio_ids.append(codes[1][0][2 * i + 1].item()   + AUDIO_TOKEN_BASE + 4 * 4096)
        audio_ids.append(codes[2][0][4 * i + 2].item()   + AUDIO_TOKEN_BASE + 5 * 4096)
        audio_ids.append(codes[2][0][4 * i + 3].item()   + AUDIO_TOKEN_BASE + 6 * 4096)
    return audio_ids


def _format_prompt_clone(
    ref_text: str, ref_audio_ids: list, target_text: str, tokenizer
) -> torch.Tensor:
    """Build the conditioned prompt for zero-shot voice cloning (pretrained model).

    Prompt structure (discovered via community experimentation, issue #6):
      [target_ids] <ct3> [ref_text_ids] <eot><ct4><ct5><ct1>
      [ref_audio_token_ids] <ct2><ct6> <ct3> [target_ids] <eot><ct4><ct5><ct1>

    The leading target_ids act as a warmup that anchors the generation to the
    target text rather than a continuation of the reference transcription.
    """
    start   = torch.tensor([[128259]], dtype=torch.int64)                     # <custom_token_3>
    end     = torch.tensor([[128009, 128260, 128261, 128257]], dtype=torch.int64)  # eot+ct4+ct5+ct1
    final   = torch.tensor([[128258, 128262]], dtype=torch.int64)             # end-of-audio + ct6

    ref_ids    = tokenizer(ref_text,    return_tensors="pt").input_ids
    target_ids = tokenizer(target_text, return_tensors="pt").input_ids
    audio_t    = torch.tensor([ref_audio_ids], dtype=torch.int64)

    return torch.cat(
        [target_ids, start, ref_ids, end, audio_t, final, start, target_ids, end],
        dim=1,
    )


def _generate(
    text: str,
    voice: str,
    temp: float,
    top_p: float,
    rep_penalty: float,
    max_tokens: int,
    seed: int | None,
    model_id: str,
    ref_audio: str | None = None,
    ref_text: str | None = None,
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
    if ref_audio and ref_text:
        print(f"  Encoding reference audio: {ref_audio}")
        ref_arr = _load_audio(ref_audio)
        ref_ids = _encode_audio(ref_arr, snac, device)
        print(f"  Reference: {len(ref_ids) // 7} frames ({len(ref_ids)} tokens)")
        input_ids = _format_prompt_clone(ref_text, ref_ids, text, tokenizer).to(device)
    else:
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
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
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
    print("             /refaudio PATH  /reftext TEXT   /noclone")
    print("             /quit")
    print(f"  Current voice: {args.voice}")
    if args.ref_audio:
        print(f"  Clone ref:     {args.ref_audio}")
        print(f"  Clone text:    {args.ref_text or '(not set)'}")
    print()

    voice = args.voice
    temp = args.temp
    top_p = args.top_p
    rep_penalty = args.rep_penalty
    max_tokens = args.max_tokens
    seed = args.seed
    play = args.play
    ref_audio = args.ref_audio
    ref_text = args.ref_text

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
            elif cmd == "/refaudio":
                if val:
                    ref_audio = val
                    print(f"  ref_audio -> {ref_audio}")
                else:
                    print("  Usage: /refaudio <path>")
            elif cmd == "/reftext":
                if val:
                    ref_text = val
                    print(f"  ref_text -> {ref_text}")
                else:
                    print("  Usage: /reftext <text>")
            elif cmd == "/noclone":
                ref_audio = None
                ref_text = None
                print("  voice cloning disabled")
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
                ref_audio=ref_audio,
                ref_text=ref_text,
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
    parser.add_argument("--ref-audio", metavar="FILE", dest="ref_audio", default=None,
                        help="Reference WAV for zero-shot voice cloning (auto-selects pretrained model)")
    parser.add_argument("--ref-text", metavar="TEXT", dest="ref_text", default=None,
                        help="Verbatim transcript of the reference audio (required with --ref-audio)")

    args = parser.parse_args()

    if args.ref_audio:
        # Auto-select pretrained model for cloning unless user explicitly passed --model
        if args.model == DEFAULT_MODEL:
            args.model = PRETRAINED_MODEL_ID
            print(f"  (Voice cloning: auto-selected {PRETRAINED_MODEL_ID})")
        if not args.ref_text:
            print("  WARNING: --ref-audio given without --ref-text.  Cloning needs both.", file=sys.stderr)

    if not args.interactive and not args.text:
        parser.print_help()
        sys.exit(0)

    if args.interactive:
        _run_interactive(args)
    else:
        _run_once(args)


if __name__ == "__main__":
    main()
