"""
Educational Image Generator — x/flux2-klein:4b-bf16 via Ollama (Local)
-----------------------------------------------------------------------
NO API KEY REQUIRED — runs entirely on your local machine via Ollama.

Requirements:
    pip install requests Pillow

Usage:
    # Make sure Ollama is running first:
    #   ollama serve
    #
    python run_image_gen_ollama.py

Optional flags:
    --csv      Path to prompts CSV          (default: edu_prompts.csv)
    --outdir   Output folder for images     (default: ./generated_images)
    --model    Ollama model name            (default: x/flux2-klein:4b-bf16)
    --host     Ollama host URL              (default: http://localhost:11434)
    --delay    Seconds between generations  (default: 2)
    --start    Start from prompt id         (default: 1)
    --end      End at prompt id             (default: 10)
"""

import os
import csv
import time
import json
import base64
import argparse
import requests
from pathlib import Path
from datetime import datetime

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_MODEL  = "x/flux2-klein:4b-bf16"
DEFAULT_HOST   = "http://localhost:11434"
DEFAULT_CSV    = "edu_prompts.csv"
DEFAULT_OUTDIR = "generated_images"


# ── Argument parser ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch educational image generator using local Ollama"
    )
    parser.add_argument("--csv",    default=DEFAULT_CSV,    help="Path to prompts CSV")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory for images")
    parser.add_argument("--model",  default=DEFAULT_MODEL,  help="Ollama model name")
    parser.add_argument("--host",   default=DEFAULT_HOST,   help="Ollama server URL")
    parser.add_argument("--delay",  type=float, default=2.0,help="Delay (s) between generations")
    parser.add_argument("--start",  type=int,   default=1,  help="Start from prompt id (inclusive)")
    parser.add_argument("--end",    type=int,   default=10, help="End at prompt id (inclusive)")
    return parser.parse_args()


# ── Load CSV ─────────────────────────────────────────────────────────────────
def load_prompts(csv_path: str) -> list[dict]:
    prompts = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompts.append(row)
    return prompts


# ── Build full prompt ─────────────────────────────────────────────────────────
def build_prompt(row: dict) -> str:
    system   = row["system_prompt"].strip()
    semantic = row["semantic_prompt"].strip()
    negative = row["negative_prompt"].strip()
    return (
        f"{system}. "
        f"{semantic}. "
        f"Negative: {negative}."
    )


# ── Check Ollama is reachable ─────────────────────────────────────────────────
def check_ollama(host: str) -> None:
    try:
        r = requests.get(f"{host}/api/tags", timeout=5)
        r.raise_for_status()
        print(f"✅  Ollama is reachable at {host}")
    except requests.exceptions.ConnectionError:
        raise SystemExit(
            f"\n❌  Cannot connect to Ollama at {host}\n"
            "    Make sure Ollama is running:  ollama serve\n"
        )


# ── Check model is available ──────────────────────────────────────────────────
def check_model(host: str, model: str) -> None:
    r = requests.get(f"{host}/api/tags", timeout=10)
    tags = r.json().get("models", [])
    names = [m.get("name", "") for m in tags]
    # Fuzzy match — model name may appear without tag suffix
    base = model.split(":")[0]
    if not any(base in n for n in names):
        print(f"\n⚠️   Model '{model}' not found in Ollama. Available models:")
        for n in names:
            print(f"      • {n}")
        print(f"\n    Pull it with:  ollama pull {model}\n")
    else:
        print(f"✅  Model '{model}' is available")


# ── Generate image via Ollama ─────────────────────────────────────────────────
def generate_image_ollama(host: str, model: str, prompt: str) -> bytes | None:
    """
    Calls the Ollama /api/generate endpoint.

    Flux-style image models in Ollama typically return the image
    as base64-encoded bytes in the response JSON under 'images' key,
    or as raw bytes in the response body depending on the model version.

    This function handles both cases.
    """
    url = f"{host}/api/generate"

    payload = {
        "model":  model,
        "prompt": prompt,
        "stream": False,   # Wait for full response
        "options": {
            # Ollama image model options (adjust if model exposes these)
            # "num_steps": 30,
            # "guidance_scale": 7.5,
        }
    }

    response = requests.post(url, json=payload, timeout=300)  # 5 min timeout for local gen
    response.raise_for_status()

    data = response.json()

    # ── Case 1: 'image' key (singular) — x/flux2-klein Ollama format ─────────
    if "image" in data and data["image"]:
        return base64.b64decode(data["image"])

    # ── Case 2: 'images' key (plural list) — other Ollama model variants ─────
    if "images" in data and data["images"]:
        return base64.b64decode(data["images"][0])

    # ── Case 3: Base64 or URL inside 'response' field ────────────────────────
    if "response" in data and data["response"]:
        raw = data["response"].strip()
        if raw.startswith("http"):
            img_r = requests.get(raw, timeout=60)
            img_r.raise_for_status()
            return img_r.content
        try:
            decoded = base64.b64decode(raw)
            if decoded[:4] in (b'\x89PNG', b'\xff\xd8\xff', b'RIFF'):
                return decoded
        except Exception:
            pass

    # ── Case 4: Raw image bytes in HTTP response body ─────────────────────────
    ct = response.headers.get("Content-Type", "")
    if "image" in ct:
        return response.content

    # Nothing recognized
    print(f"\n  ⚠️  Unexpected response structure: {list(data.keys())}")
    print(f"      Raw response preview: {str(data)[:300]}")
    return None


# ── Save image bytes to disk ──────────────────────────────────────────────────
def save_image(img_bytes: bytes, save_path: Path) -> None:
    with open(save_path, "wb") as f:
        f.write(img_bytes)


# ── Main runner ───────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Startup checks
    print("\n" + "=" * 60)
    print("  🎨  Educational Image Generator — Ollama (Local)")
    print("=" * 60)
    check_ollama(args.host)
    check_model(args.host, args.model)

    # Create output directory
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"❌  CSV file not found: {csv_path}")

    all_prompts = load_prompts(str(csv_path))
    prompts = [
        p for p in all_prompts
        if args.start <= int(p["id"]) <= args.end
    ]

    print(f"\n📋  Loaded {len(prompts)} prompt(s)  (id {args.start}–{args.end})")
    print(f"🤖  Model : {args.model}")
    print(f"📁  Output: {out_dir.resolve()}")
    print("=" * 60)

    success_count = 0
    fail_count    = 0
    log_rows      = []

    for idx, row in enumerate(prompts, start=1):
        prompt_id = row["id"]
        subject   = row["subject"]
        prompt    = build_prompt(row)

        print(f"\n[{idx}/{len(prompts)}]  📌 {subject}  (id={prompt_id})")
        print(f"  Prompt ({len(prompt)} chars): {prompt[:120]}...")

        try:
            start_time = time.time()
            print("  ⏳ Generating...", end="", flush=True)

            img_bytes = generate_image_ollama(args.host, args.model, prompt)

            elapsed = time.time() - start_time

            if img_bytes is None:
                raise ValueError("Model returned no image data")

            # Detect format from magic bytes
            ext = "png"
            if img_bytes[:3] == b'\xff\xd8\xff':
                ext = "jpg"
            elif img_bytes[:4] == b'RIFF':
                ext = "webp"

            # Build filename
            slug      = subject.lower().replace(" ", "_").replace("/", "-")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename  = f"{int(prompt_id):02d}_{slug}_{timestamp}.{ext}"
            save_path = out_dir / filename

            save_image(img_bytes, save_path)
            size_kb = len(img_bytes) / 1024

            print(f" ✅  {filename}  ({size_kb:.1f} KB, {elapsed:.1f}s)")

            log_rows.append({
                "id": prompt_id, "subject": subject,
                "status": "success", "file": str(save_path),
                "size_kb": f"{size_kb:.1f}", "time_s": f"{elapsed:.1f}"
            })
            success_count += 1

        except Exception as e:
            print(f" ❌  FAILED — {e}")
            log_rows.append({
                "id": prompt_id, "subject": subject,
                "status": "failed",  "file": "",
                "size_kb": "0", "time_s": "0"
            })
            fail_count += 1

        if idx < len(prompts):
            time.sleep(args.delay)

    # ── Write run log ─────────────────────────────────────────────────────────
    log_path = out_dir / "run_log.csv"
    fields   = ["id", "subject", "status", "file", "size_kb", "time_s"]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log_rows)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  ✅  Succeeded : {success_count}")
    print(f"  ❌  Failed    : {fail_count}")
    print(f"  📄  Log saved : {log_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
