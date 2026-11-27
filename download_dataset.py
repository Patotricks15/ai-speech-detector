"""Downloads a small, stratified speech test set from public Hugging Face mirrors.

* WaveFake (Frank & Schönherr, NeurIPS 2021) — LJSpeech utterances (real, "R") and the SAME
  utterances re-synthesised by 7 neural vocoders ("WF1".."WF7"). Paired design: same text,
  speaker, timing and silences; only the vocoder differs.
* ASVspoof 2019 LA eval (Wang et al., 2020) — bona fide VCTK speech vs 13 unseen TTS / voice
  conversion systems (A07–A19), many speakers.

Only the requested rows are fetched through the datasets-server API (no multi-GB parquet
download). Files are stored untouched (WAV/FLAC) so container details are preserved.

Usage:  python download_dataset.py --wavefake-utts 50 --asv-per-attack 12
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import requests

API = "https://datasets-server.huggingface.co"
UA = "ai-speech-detector/0.1 (research notebook; python-requests)"
WAVEFAKE = "ajaykarthick/wavefake-audio"
ASVSPOOF = "Bisher/ASVspoof_2019_LA"
ASV_ATTACKS = [f"A{i:02d}" for i in range(7, 20)]


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def _get_json(s: requests.Session, path: str, retries: int = 5, **params) -> dict:
    for attempt in range(retries):
        try:
            r = s.get(f"{API}/{path}", params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"datasets-server request failed: {path} {params}")


def _download(s: requests.Session, url: str, dest: Path, retries: int = 4) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(retries):
        try:
            r = s.get(url, timeout=120)
            if r.status_code == 200 and r.content:
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return True
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return False


def _audio_src(row: dict) -> tuple[str, str]:
    a = row["audio"][0]
    ext = ".flac" if "flac" in a.get("type", "") else ".wav"
    return a["src"], ext


def fetch_wavefake(s: requests.Session, root: Path, n_utts: int, rng: random.Random) -> list[dict]:
    total = _get_json(s, "size", dataset=WAVEFAKE)["size"]["dataset"]["num_rows"]
    blocks = rng.sample(range(total // 8), n_utts)        # rows come in blocks of 8 per utterance
    out = []
    dest = root / "wavefake"
    dest.mkdir(parents=True, exist_ok=True)
    for i, b in enumerate(sorted(blocks)):
        rows = _get_json(s, "rows", dataset=WAVEFAKE, config="default", split="train",
                         offset=8 * b, length=8)["rows"]
        ids = {r["row"]["audio_id"] for r in rows}
        if len(ids) != 1 or len(rows) != 8:                # defensive: skip a misaligned block
            continue
        for r in rows:
            row = r["row"]
            src, ext = _audio_src(row)
            name = f"{row['audio_id']}_{row['real_or_fake']}{ext}"
            if _download(s, src, dest / name):
                out.append(dict(path=f"wavefake/{name}", dataset="wavefake",
                                label="real" if row["real_or_fake"] == "R" else "ai",
                                system=row["real_or_fake"], utterance=row["audio_id"],
                                speaker="LJ", source=f"hf://{WAVEFAKE}/train/{r['row_idx']}"))
        print(f"  [wavefake] {i + 1}/{n_utts} {ids.pop()}", flush=True)
    return out


def fetch_asvspoof(s: requests.Session, root: Path, per_attack: int, rng: random.Random) -> list[dict]:
    dest = root / "asvspoof2019"
    dest.mkdir(parents=True, exist_ok=True)
    groups = [("-", per_attack * len(ASV_ATTACKS))] + [(a, per_attack) for a in ASV_ATTACKS]
    out = []
    for system, n in groups:
        where = f"\"system_id\"='{system}'"
        total = _get_json(s, "filter", dataset=ASVSPOOF, config="default", split="test",
                          where=where, length=1)["num_rows_total"]
        picked = 0
        for off in rng.sample(range(total), n):
            row = _get_json(s, "filter", dataset=ASVSPOOF, config="default", split="test",
                            where=where, offset=off, length=1)["rows"][0]["row"]
            src, ext = _audio_src(row)
            name = f"{row['audio_file_name']}{ext}"
            if _download(s, src, dest / name):
                picked += 1
                out.append(dict(path=f"asvspoof2019/{name}", dataset="asvspoof2019",
                                label="real" if system == "-" else "ai",
                                system="bonafide" if system == "-" else system,
                                utterance=row["audio_file_name"], speaker=row["speaker_id"],
                                source=f"hf://{ASVSPOOF}/test/{json.dumps(where)}#{off}"))
        print(f"  [asvspoof] {system}: {picked}/{n}", flush=True)
    return out


def build(root: Path, wavefake_utts: int, asv_per_attack: int, seed: int = 0) -> Path:
    rng = random.Random(seed)
    s = _session()
    rows = fetch_wavefake(s, root, wavefake_utts, rng) + fetch_asvspoof(s, root, asv_per_attack, rng)
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument("--wavefake-utts", type=int, default=50)
    ap.add_argument("--asv-per-attack", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("manifest:", build(a.root, a.wavefake_utts, a.asv_per_attack, a.seed))
