"""
Download helper for the official SPMiner pretrained social-network model.

Usage examples:

- Provide an explicit URL (recommended):
  python scripts/get_pretrained_model.py --url https://example.com/spminer_social.pt

- Specify output path:
  python scripts/get_pretrained_model.py --url <URL> --output pretrained_model/spminer_social.pt

If you don't have the official model URL, ask the project maintainer or place the model
manually inside `pretrained_model/`.
"""

import argparse
import os
import sys

try:
    import requests
except Exception:
    requests = None


def download_with_requests(url, out_path):
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(out_path, "wb") as f:
            downloaded = 0
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        sys.stdout.write(f"\rDownloaded {downloaded}/{total} bytes ({pct:.1f}%)")
                        sys.stdout.flush()
    if total:
        print("\nDownload complete")


def download_with_urllib(url, out_path):
    from urllib.request import urlopen
    with urlopen(url) as r:
        with open(out_path, "wb") as f:
            chunk_size = 8192
            downloaded = 0
            while True:
                chunk = r.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                sys.stdout.write(f"\rDownloaded {downloaded} bytes")
                sys.stdout.flush()
    print("\nDownload complete")


def main():
    p = argparse.ArgumentParser(description="Download SPMiner pretrained social network model")
    p.add_argument("--url", type=str, help="URL of the pretrained model file (required unless you already have the file)")
    p.add_argument("--output", type=str, default=os.path.join("pretrained_model", "spminer_social.pt"),
                   help="Output path to save the pretrained model (default: pretrained_model/spminer_social.pt)")
    args = p.parse_args()

    if not args.url:
        print("No URL provided. Please supply the official SPMiner pretrained model URL using --url")
        print("If you already have the model, place it inside the `pretrained_model/` directory manually.")
        sys.exit(1)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Downloading from: {args.url}")
    print(f"Saving to: {args.output}")

    try:
        if requests is not None:
            download_with_requests(args.url, args.output)
        else:
            print("`requests` not available; falling back to urllib")
            download_with_urllib(args.url, args.output)
    except Exception as e:
        print(f"Download failed: {e}")
        sys.exit(2)

    print("Done.")


if __name__ == '__main__':
    main()
