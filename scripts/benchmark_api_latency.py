import argparse
import json
import math
import mimetypes
import statistics
import time
from pathlib import Path

import httpx


def percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summarize(values):
    return {
        "mean_ms": round(statistics.mean(values), 3),
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": round(percentile(values, 0.95), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="baseline_v1")
    parser.add_argument("--device-label", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    root = Path(args.image_dir).expanduser()
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_images = sorted(
        path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in extensions
    )

    if not all_images:
        raise SystemExit(f"No supported images found under: {root}")
    if args.limit < 1 or args.repeats < 1 or args.warmup < 0:
        raise SystemExit("limit and repeats must be positive; warmup cannot be negative.")

    if len(all_images) > args.limit:
        if args.limit == 1:
            indices = [0]
        else:
            indices = [
                round(i * (len(all_images) - 1) / (args.limit - 1)) for i in range(args.limit)
            ]
        images = [all_images[i] for i in indices]
    else:
        images = all_images

    url = f"{args.base_url.rstrip('/')}/api/detect"
    api_times = []
    round_trip_times = []

    def send_image(client, path):
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        started = time.perf_counter()
        with path.open("rb") as image_file:
            response = client.post(
                url,
                data={"model_name": args.model},
                files={"image": (path.name, image_file, content_type)},
            )
        elapsed_ms = (time.perf_counter() - started) * 1000

        if response.status_code != 200:
            raise RuntimeError(
                f"API returned HTTP {response.status_code} for {path}:\n{response.text[:1000]}"
            )

        payload = response.json()
        if "processing_time_ms" not in payload:
            raise RuntimeError(f"Response from {path} has no processing_time_ms: {payload}")

        return float(payload["processing_time_ms"]), elapsed_ms

    with httpx.Client(timeout=180.0) as client:
        health = client.get(f"{args.base_url.rstrip('/')}/api/health")
        health.raise_for_status()
        print(f"API health: {health.json()}")

        for i in range(args.warmup):
            path = images[i % len(images)]
            send_image(client, path)

        for _ in range(args.repeats):
            for path in images:
                api_ms, round_trip_ms = send_image(client, path)
                api_times.append(api_ms)
                round_trip_times.append(round_trip_ms)

    result = {
        "device": args.device_label,
        "model": args.model,
        "image_directory": str(root.resolve()),
        "available_images": len(all_images),
        "sampled_images": len(images),
        "warmup_requests_excluded": args.warmup,
        "measured_requests": len(api_times),
        "api_processing_time": summarize(api_times),
        "client_round_trip_time": summarize(round_trip_times),
    }

    print("\nBENCHMARK RESULTS")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
