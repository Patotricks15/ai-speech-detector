# AI-generated speech detector (forensic signals, NumPy)

An **explainable** detector for synthetic speech (TTS, voice conversion, neural vocoders), written in
pure **NumPy/SciPy**. It includes a reproducible experiment on two public benchmarks, an LFCC
baseline, a shortcut audit and a WhatsApp-like voice-note robustness test.

The 14 signals are independent pure functions. They run in parallel on a shared precomputed
context, and their scores are combined into a verdict: **Real / Inconclusive / AI**. A pure-NumPy
logistic calibrator learns each signal's weight and direction from labelled data.

Companion projects, same design: [ai-image-detector](https://github.com/Patotricks15/ai-image-detector) · [ai-music-detector](https://github.com/Patotricks15/ai-music-detector) · [ai-text-detector](https://github.com/Patotricks15/ai-text-detector) · [cross-modal report](https://github.com/Patotricks15/ai-detection-report) · related: [llm-contamination-audit](https://github.com/Patotricks15/llm-contamination-audit)

> **TL;DR of the experiment:**
> - **Fixed thresholds fail.** Calibrated explainable signals reach AUC ≈ 0.73–0.74 within a benchmark but do not transfer across benchmarks. Each generator leaves a strong but *different* fingerprint.
> - **The LFCC baseline** reaches 0.97 on vocoders.
> - **Shortcuts beat everything:** one integer (sample count % 256) gives AUC 1.00 on WaveFake, and leading/trailing silence gives 0.88 on ASVspoof (reproducing Müller et al. 2021). The silence shortcut **survives Opus compression**.
>
> See [Results](#results).

![Spectrograms](docs/spectrograms.png)

## Signals

| Key | Measurement | Literature / rationale |
|---|---|---|
| `BANDWIDTH` | steepest spectral drop / Nyquist | TTS trained at lower rates and upsampled leave a brick wall |
| `UPSAMPLE_PEAKS` | comb of peaks at m·sr/k in the detrended PSD (dB) | transposed-conv upsampling artefacts (Afchar et al. 2024; Sun et al. 2023) |
| `HF_RATIO` | E[0.75–0.97 Nyq] / E[1–4 kHz] (dB) | vocoders deviate mostly in the high bands (Frank & Schönherr, WaveFake 2021) |
| `BICOHERENCE` | bias-corrected mean bicoherence, 0–sr/4 | higher-order spectral correlations (AlBadawy, Lyu & Farid 2019) |
| `GLOBAL_VARIANCE` | temporal std of log-mel (dB) | over-smoothing of synthetic spectra (Toda & Tokuda 2007) |
| `NOISE_FLOOR` | speech level − silence level (dB) | synthetic silence is "too clean" |
| `SILENCE_FLATNESS` | Wiener entropy of the silence spectrum | sensor/room noise is broadband |
| `DIGITAL_SILENCE` | fraction of samples in exact-zero runs | an ADC always records noise |
| `ENF` | 50/60 Hz hum peak (dB) | electric-network-frequency forensics; one-sided evidence of a real recording |
| `F0_JITTER` | median \|Δ² log₂ F0\| in voiced runs (cents/10 ms) | pitch micro-variation |
| `SHIMMER` | median \|Δ² frame level\| in voiced runs (dB/10 ms) | amplitude micro-variation |
| `METADATA` | generator / recorder tags (RIFF INFO, ID3, Vorbis comments) | container |
| `EDGE_SILENCE` ⚠ | leading + trailing silence (s) | **known shortcut** (Müller et al., Interspeech 2021) — weight 0, diagnostic only |
| `LENGTH_QUANT` ⚠ | largest vocoder hop size dividing the sample count | **container shortcut** — weight 0, diagnostic only |

The LFCC baseline is also computed: a 60-d embedding with the mean, std and mean |Δ| of 20 linear-frequency cepstral coefficients. This is the ASVspoof reference front-end (Todisco et al.).

**Lossy-codec guard.** For MP3/Opus input, BANDWIDTH, UPSAMPLE_PEAKS and HF_RATIO are marked *not applicable* and fine-structure signals are down-weighted, because the codec rewrites exactly those bands. It is the audio analogue of disabling the VAE-grid test on JPEGs.

Every signal was validated on synthetic audio with known physics:
- **F0_JITTER:** 16 vs 0.1 cents for natural vs perfectly smooth pitch.
- **BANDWIDTH:** an 8→16 kHz upsampled signal gives 0.57, full-band noise gives 1.0.
- **UPSAMPLE_PEAKS:** monotonic in the amplitude of an 8-sample periodic artefact (1 → 4 → 14 dB).
- **ENF:** detects a 50/60 Hz hum.
- **BICOHERENCE:** positive only for quadratically phase-coupled tones.

![Per-signal scores and timing for a real/vocoded pair](docs/signal_scores.png)

## Performance techniques

- **Single precomputation per clip** (`Context`), shared by all signals:
  - at most 30 s are decoded;
  - one STFT over a zero-copy `sliding_window_view` with a batched `rfft`;
  - VAD, log-mel (cached filterbank), F0, Welch PSD and LFCC (cached linear filterbank + DCT matrix).
- **F0 for all frames at once:** autocorrelation via Wiener–Khinchin (one batched FFT), with the Boersma window correction and parabolic peak refinement.
- **Bicoherence of ~1000 frequency pairs in one vectorised product**, using cached index triplets, plus an analytic bias correction (√(π/4T)) so clips of different length are comparable.
- **Run-length encoding with `np.diff`** for zero runs and voiced segments; no Python loops over samples.
- **Parallelism:**
  - signals of a clip run in a `ThreadPoolExecutor`;
  - clips run in a `ProcessPoolExecutor`, where scipy.fft is forced to 1 thread per worker (without it, 13 processes × 14 FFT threads made the context ~8× slower in batch mode);
  - a failing signal degrades to "not applicable".
- **Memory:** ~26 MiB peak for a 10 s clip.
- **Speed:** process batch ≈ 23 ms per clip (mean clip 4.7 s, ≈ 200× real time) on a lightly loaded 14-core machine, and 65–80 ms per clip under heavy shared load (load average > 60). Threads inside one clip do not help: the signals are too light.

## Quick start

```bash
git clone https://github.com/Patotricks15/ai-speech-detector.git
cd ai-speech-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python detector.py path/to/clip.wav           # rule-based verdict + per-signal breakdown
```

```python
import detector as D

res = D.analyze("clip.wav")                    # WAV / FLAC / OGG-Opus / MP3
print(res.verdict, res.score)
print(D.explain(res))

cal = D.Calibrator.load("calibrator.json")     # data-calibrated verdict
res = D.analyze("clip.wav", calibrator=cal)

results = D.analyze_batch(paths)               # multi-process batch
X = [D.feature_vector(r) for r in results]     # raw signal values
E = [r.lfcc for r in results]                  # LFCC baseline embedding
```

## Reproducing the experiment

```bash
python download_dataset.py --wavefake-utts 50 --asv-per-attack 12    # ~120 MB into data/
jupyter nbconvert --to notebook --execute --inplace ai_speech_detector_experiment.ipynb
```

The downloader fetches **only the sampled rows** through the Hugging Face datasets-server API; no
multi-GB parquet download is needed. It builds two test sets:

| Set | Content | Why |
|---|---|---|
| **WaveFake** (Frank & Schönherr, NeurIPS 2021) | 50 LJSpeech utterances, each real + re-synthesised by 7 vocoders (400 clips, 22.05 kHz) | **paired**: same text, speaker and silences; only the vocoder differs |
| **ASVspoof 2019 LA** eval (Wang et al. 2020) | 156 bona fide + 12 clips of each of the 13 unseen attacks A07–A19 (312 clips, 16 kHz) | the canonical anti-spoofing benchmark, many speakers |

The notebook (executed, with all outputs) contains:
1. a per-signal visual walkthrough;
2. timing and memory benchmarks;
3. per-signal and per-generator AUCs;
4. the rule-based verdict;
5. grouped cross-validation, where no utterance (WaveFake) or speaker (ASVspoof) is ever in both train and test;
6. cross-benchmark transfer;
7. the voice-note simulation (16 kHz, Opus ≈ 22 kbps);
8. a `test_audio(path_or_url)` helper.

## Results

**Grouped cross-validated AUC:**

| Feature set | WaveFake | ASVspoof 2019 LA |
|---|---|---|
| Rule-based verdict (prior thresholds) | 0.45 | 0.42 |
| Explainable signals (calibrated) | 0.74 | 0.73 |
| LFCC baseline | 0.97 | 0.71 |
| LFCC + explainable signals | 0.98 | 0.80 |
| Explainable signals **+ shortcuts** ⚠ | 1.00 | 0.89 |

**Generalisation and robustness:**

| | WaveFake | ASVspoof |
|---|---|---|
| Explainable signals, trained on the *other* benchmark | 0.52 | 0.51 |
| LFCC, trained on the *other* benchmark | 0.79 | 0.61 |
| Explainable signals, train original → test voice note (CV) | 0.73 | 0.62 |
| LFCC, train original → test voice note (CV) | 0.76 | 0.71 |
| LFCC + signals, train original → test voice note (CV) | 0.82 | 0.77 |

![Out-of-sample ROC and learned weights](docs/calibrated_roc.png)

Each generator leaves a strong but different fingerprint:
- **ASVspoof:** NOISE_FLOOR reaches 1.00 against A09/A12, BICOHERENCE 0.97 (inverted) against the Griffin-Lim system A11, and GLOBAL_VARIANCE 0.95 against A08.
- **WaveFake:** UPSAMPLE_PEAKS reaches 0.98 against WF1.

Pooled over generators these fingerprints average out. Several learned weights even flip sign between benchmarks (GLOBAL_VARIANCE, NOISE_FLOOR, ENF, UPSAMPLE_PEAKS).

Two learned weights had the same sign in both benchmarks, but not the sign the priors assumed:
- AI speech has **lower bicoherence**.
- AI speech has **more** frame-level pitch jitter, not less.

![Per-generator AUC of every signal](docs/per_generator_auc.png)

**Shortcuts.** Every WaveFake fake has a sample count that is a multiple of 256 (the vocoder hop), because vocoders output `n_frames × hop` samples. That gives AUC 1.00 from one integer, and it vanishes on resampling. On ASVspoof, leading and trailing silence alone gives AUC 0.88. This reproduces Müller et al. (2021, *Speech is silver, silence is golden*), and it survives Opus compression (0.88). A detector evaluated on these benchmarks without a shortcut audit can look excellent while listening to nothing.

![Shortcut audit](docs/shortcuts.png)

| Spectral analysis (paired vocoder − real, PSD, upsampling comb) | Bicoherence maps |
|---|---|
| ![Spectral](docs/spectral.png) | ![Bicoherence](docs/bicoherence.png) |

![Global variance, F0 and VAD](docs/prosody_noise.png)

## Limitations

- Small sample (712 clips). The generators are from 2019–2021, and WaveFake has a single speaker.
- Modern zero-shot voice cloning (codec language models, commercial TTS) needs newer sets such as MLAAD, ASVspoof 5 or In-the-Wild.
- The state of the art uses self-supervised front-ends (wav2vec 2.0 / XLS-R + AASIST). These hand-crafted signals are best used as a **diagnostic layer** and a **shortcut audit** next to such a model, not as a standalone verdict.
- Rule thresholds are priors. There is no reference threshold table for speech forensics.

## Project layout

```
detector.py                           signals, LFCC, parallel runner, verdict, NumPy logistic/calibrator, CLI
download_dataset.py                   stratified WaveFake + ASVspoof 2019 LA sampler (writes data/manifest.csv)
ai_speech_detector_experiment.ipynb   full experiment with plots and results
calibrator.json                       calibrator fitted on both benchmarks (explainable signals)
data/manifest.csv                     exact clip list (dataset, system/attack, utterance, speaker, source row)
docs/                                 figures used in this README
```

## License

Code: [MIT](LICENSE). Audio is **not** included in this repository; `download_dataset.py` fetches it from the public mirrors.
- **WaveFake:** CC BY-SA 4.0.
- **LJSpeech:** public domain.
- **ASVspoof 2019:** ODC-By, © the ASVspoof consortium.

Please cite the original datasets and papers if you use these results.
