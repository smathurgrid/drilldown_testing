"""
Educational Image Generator — x/flux2-klein:4b-bf16
----------------------------------------------------
Reads prompts from edu_prompts.csv, sends each to the model via Replicate API,
and saves the generated images into the ./generated_images/ folder.

Requirements:
    pip install replicate pandas Pillow requests

Usage:
    export REPLICATE_API_TOKEN=<your_token>
    python run_image_gen.py

Optional flags:
    --csv      Path to CSV file          (default: edu_prompts.csv)
    --outdir   Output folder for images  (default: ./generated_images)
    --delay    Seconds between API calls (default: 3)
"""

import os
import time
import argparse
import csv
import requests
from pathlib import Path
from datetime import datetime

# ── Try importing Replicate ──────────────────────────────────────────────────
try:
    import replicate
except ImportError:
    raise SystemExit(
        "❌  'replicate' package not found.\n"
        "    Run:  pip install replicate"
    )

# ── Model identifier ─────────────────────────────────────────────────────────
MODEL_ID = "x/flux2-klein:4b-bf16"

# ── Argument parser ──────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Batch educational image generator")
    parser.add_argument("--csv",    default="edu_prompts.csv",    help="Path to prompts CSV")
    parser.add_argument("--outdir", default="generated_images",   help="Output directory for images")
    parser.add_argument("--delay",  type=float, default=3.0,      help="Delay (seconds) between API calls")
    parser.add_argument("--start",  type=int,   default=1,        help="Start from prompt id (inclusive)")
    parser.add_argument("--end",    type=int,   default=10,       help="End at prompt id (inclusive)")
    return parser.parse_args()


# ── Load CSV ─────────────────────────────────────────────────────────────────
def load_prompts(csv_path: str) -> list[dict]:
    prompts = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            prompts.append(row)
    return prompts


# ── Build the final prompt string ─────────────────────────────────────────────
def build_prompt(row: dict) -> str:
    """Combine system_prompt + semantic_prompt into one rich prompt string."""
    system   = row["system_prompt"].strip()
    semantic = row["semantic_prompt"].strip()
    return f"{system}. {semantic}."


# ── Download image from URL ───────────────────────────────────────────────────
def download_image(url: str, save_path: Path) -> None:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with open(save_path, "wb") as f:
        f.write(response.content)


# ── Call the Replicate model ──────────────────────────────────────────────────
def generate_image(prompt: str, negative_prompt: str) -> str | None:
    """
    Calls x/flux2-klein via Replicate and returns the output image URL.
    Adjust the input parameters below to match the model's schema.
    """
    output = replicate.run(
        MODEL_ID,
        input={
            "prompt":          prompt,
            "negative_prompt": negative_prompt,
            "width":           1344,   # 16:9 — adjust if model has fixed sizes
            "height":          768,
            "num_outputs":     1,
            "guidance_scale":  7.5,    # prompt adherence; raise for stricter follow
            "num_inference_steps": 30,
        }
    )

    # Replicate returns a list of URLs or a single URL depending on version
    if isinstance(output, list):
        return output[0] if output else None
    return str(output) if output else None


# ── Main runner ───────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Validate API token
    if not os.environ.get("REPLICATE_API_TOKEN"):
        raise SystemExit(
            "❌  REPLICATE_API_TOKEN environment variable is not set.\n"
            "    Run:  export REPLICATE_API_TOKEN=<your_token>"
        )

    # Create output directory
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"❌  CSV file not found: {csv_path}")

    prompts = load_prompts(str(csv_path))
    print(f"\n📋  Loaded {len(prompts)} prompts from '{csv_path}'")
    print(f"🎨  Model : {MODEL_ID}")
    print(f"📁  Output: {out_dir.resolve()}\n")
    print("=" * 60)

    # Filter by start/end id
    prompts = [
        p for p in prompts
        if args.start <= int(p["id"]) <= args.end
    ]

    success_count = 0
    fail_count    = 0
    log_rows      = []

    for idx, row in enumerate(prompts, start=1):
        prompt_id = row["id"]
        subject   = row["subject"]
        prompt    = build_prompt(row)
        neg_prompt = row["negative_prompt"].strip()

        print(f"\n[{idx}/{len(prompts)}]  📌 Subject: {subject}  (id={prompt_id})")
        print(f"  Prompt preview: {prompt[:120]}...")

        try:
            print("  ⏳ Generating image...", end="", flush=True)
            image_url = generate_image(prompt, neg_prompt)

            if not image_url:
                raise ValueError("Model returned no output URL")

            # Build a clean filename: id_subject_slug.png
            slug      = subject.lower().replace(" ", "_").replace("/", "-")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename  = f"{prompt_id:02d}_{slug}_{timestamp}.png"
            save_path = out_dir / filename

            download_image(image_url, save_path)
            print(f" ✅  Saved → {filename}")

            log_rows.append({
                "id": prompt_id, "subject": subject,
                "status": "success", "file": str(save_path), "url": image_url
            })
            success_count += 1

        except Exception as e:
            print(f" ❌  FAILED — {e}")
            log_rows.append({
                "id": prompt_id, "subject": subject,
                "status": "failed", "file": "", "url": str(e)
            })
            fail_count += 1

        # Polite delay between calls
        if idx < len(prompts):
            time.sleep(args.delay)

    # ── Write run log ────────────────────────────────────────────────────────
    log_path = out_dir / "run_log.csv"
    log_fields = ["id", "subject", "status", "file", "url"]
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        writer.writeheader()
        writer.writerows(log_rows)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"✅  Succeeded : {success_count}")
    print(f"❌  Failed    : {fail_count}")
    print(f"📄  Log saved : {log_path}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
