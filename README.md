# Emotion-Aware Text-to-Speech (TTS)

A text-to-speech project that trains an **emotion-conditioned Transformer TTS model** and evaluates TTS outputs (including **Suno/Bark**) using intelligibility (WER/CER), audio quality, and prosody metrics.

---

## Project structure

| File | Description |
|------|-------------|
| **TTS_Emotion_Aware.ipynb** | Train the custom Transformer TTS model on LJSpeech + ESD (emotion labels). |
| **evalmetrics_sunobarkmodel.ipynb** | Generate audio with Suno/Bark, then evaluate with WER/CER, quality, and prosody. |
| **hf_sunobark_eval.csv** | Evaluation results for Suno/Bark–generated samples. |
| **tts_evaluation_results.csv** | Evaluation results for an alternate TTS run (e.g. custom model). |

---

## Architecture (from code)

### 1. Emotion-Aware Transformer TTS (`TTS_Emotion_Aware.ipynb`)

The model is a **Transformer-based TTS** (Tacotron2-inspired) that predicts **mel spectrograms** from text and an **emotion ID**. It does not use an external vocoder in the notebook; mel → waveform uses Griffin-Lim for demo.

#### High-level flow

```
Text (string) → text_to_seq() → symbol IDs
                                    ↓
Emotion ID (0..4) ──────────────→ emotion_embedding
                                    ↓
              EncoderPreNet → + position + emotion → 3× EncoderBlock → memory
                                    ↓
              DecoderPreNet(mel) → + position + emotion → 3× DecoderBlock(cross-attn to memory)
                                    ↓
              linear → mel_linear; PostNet(mel_linear) → mel_postnet; linear → stop_token
                                    ↓
              mel_postnet (refined mel), mel_linear, stop_token
```

#### Components (from code)

- **Text → sequence**  
  - `text_to_seq()` maps characters to symbol IDs from a fixed `symbols` list (EOS, space, punctuation, a–z, and a few accented chars).  
  - Output is an integer tensor with EOS appended.

- **Encoder**
  - **EncoderPreNet**: Embedding → linear → 3× (Conv1d + BatchNorm + ReLU + dropout) → linear to `embedding_size`.  
  - Encoder input = prenet output + **positional embedding** (from `pos_encoding`) + **emotion embedding** (from `emotion_embedding(emotions)` broadcast over sequence).  
  - **3× EncoderBlock**: Each block = LayerNorm → MultiheadAttention (4 heads, dropout 0.1) → residual → LayerNorm → FFN (linear → ReLU → dropout → linear) → residual.  
  - Final encoder output is layer-normalized (“memory”) and used as keys/values in decoder cross-attention.

- **Decoder**
  - **DecoderPreNet**: Linear(mel_freq → embedding_size) → ReLU → dropout → Linear → ReLU → dropout.  
  - Decoder input = prenet(mel) + positional embedding + emotion embedding.  
  - **3× DecoderBlock**: Self-attention (causal mask) → residual + norm → cross-attention to encoder memory → residual + norm → FFN → residual + norm.  
  - Output heads:  
    - `linear_1`: decoder hidden → **mel_linear** (mel_freq channels).  
    - **PostNet**: 6× Conv1d (mel_freq → postnet_embedding → … → mel_freq) with BatchNorm and tanh; **mel_postnet = mel_linear + PostNet(mel_linear)**.  
    - `linear_2`: decoder hidden → **stop_token** (scalar per frame).

- **Emotion conditioning**  
  - `NUM_EMOTIONS = 5`: neutral, angry, happy, sad, surprise.  
  - `emotion_embedding`: Embedding(5, embedding_size).  
  - Same emotion vector is added to every encoder and decoder position (broadcast).

- **Training**
  - **TextMelDataset**: Loads (text, wav path, emotion) from the combined ESD+LJ metadata; resolves paths for ESD vs LJ; returns (text_ids, mel, stop_token, emotion_id).  
  - **Loss (TTSLoss)**: MSE(mel_linear, mel_target) + MSE(mel_postnet, mel_target) + BCE(stop_token, stop_target) × `r_gate`.

- **Inference**  
  - Autoregressive: start with SOS mel frame; at each step run forward, append last mel frame to decoder input, check stop_token; stop when sigmoid(stop_token) > threshold or max length.

#### Main hyperparameters (from `Hyperparams`)

| Parameter | Value |
|-----------|--------|
| Sample rate | 22050 |
| Mel bins | 128 |
| Max mel time | 1024 |
| Embedding size | 256 |
| Encoder embedding size | 512 |
| Feedforward dim | 1024 |
| PostNet embedding size | 1024 |
| Encoder/PostNet kernel sizes | 3 / 5 |
| Attention heads | 4 |
| Batch size | 32 |
| Learning rate | 2e-4 |

---

### 2. Evaluation pipeline (`evalmetrics_sunobarkmodel.ipynb`)

- **TTS model**: Hugging Face `text-to-audio` pipeline with **`suno/bark-small`**.  
- **Prompts**: Five fixed (text, emotion) pairs; audio is generated and saved as MP3.  
- **Intelligibility**: **Whisper** ASR transcribes each file; **WER** and **CER** are computed against the reference text (jiwer).  
- **Quality**: Duration (s), **RMS**, **Peak**.  
- **Prosody**: **Mean F0 (Hz)**, **F0 range (Hz)** (e.g. via librosa).  
- Results are merged and saved to CSV; the notebook can also export mel-spectrograms.

---

## Generated samples

The following samples are produced by the evaluation notebook using **Suno/Bark** (`suno/bark-small`) with one prompt per emotion. Place the corresponding MP3s in a `samples/` folder in the repo to have them playable below.

### Sample prompts and reference text

| Emotion | Reference text |
|--------|----------------|
| **Angry** | *I hate that the job market is so bad right now!!* |
| **Happy** | *Yaay I am so happy that my exams are almost over. I will go for a vacation soon.* |
| **Neutral** | *I am a student of the Department of Applied Data Science at San Jose State University. Currently I am studying artificial intelligence.* |
| **Sad** | *Oh no my text to speech model is not working well.* |
| **Surprise** | *Oh my god what a pleasant surprise!* |

### Audio

Place the generated MP3s in a `samples/` folder to listen in-repo. In viewers that support HTML audio (e.g. some IDEs), the players below will work; on GitHub, download the files from `samples/` to play.

| Emotion | File | Play |
|---------|------|------|
| Angry | `samples/gen_sample_angry2.mp3` | <audio src="samples/gen_sample_angry2.mp3" controls preload="none"></audio> |
| Happy | `samples/gen_sample_happy.mp3` | <audio src="samples/gen_sample_happy.mp3" controls preload="none"></audio> |
| Neutral | `samples/gen_sample_neutral.mp3` | <audio src="samples/gen_sample_neutral.mp3" controls preload="none"></audio> |
| Sad | `samples/gen_sample_sad.mp3` | <audio src="samples/gen_sample_sad.mp3" controls preload="none"></audio> |
| Surprise | `samples/gen_sample_surprise2.mp3` | <audio src="samples/gen_sample_surprise2.mp3" controls preload="none"></audio> |

### Evaluation results (Suno/Bark)

Metrics for the generated samples above (`hf_sunobark_eval.csv`):

| File | Emotion | WER (%) | CER (%) | Duration (s) | RMS | Peak | Mean F0 (Hz) | F0 Range (Hz) |
|------|---------|---------|---------|--------------|-----|------|--------------|---------------|
| gen_sample_angry2.mp3 | angry | 9.09 | 4.17 | 2.56 | 0.112 | 0.9439 | 309.28 | 289.45 |
| gen_sample_happy.mp3 | happy | 5.56 | 3.75 | 10.01 | 0.0788 | 0.9104 | 373.08 | 378.62 |
| gen_sample_neutral.mp3 | neutral | 27.27 | 9.63 | 12.45 | 0.0516 | 0.9621 | 285.09 | 403.90 |
| gen_sample_sad.mp3 | sad | 27.27 | 18.00 | 3.83 | 0.1132 | 0.9511 | 213.09 | 374.97 |
| gen_sample_surprise2.mp3 | surprise | 28.57 | 5.71 | 5.12 | 0.1163 | 0.924 | 243.51 | 302.10 |

- **WER/CER**: Lower is better (happy and angry are most intelligible in this run).  
- **Duration**: Varies by prompt and model behavior.  
- **F0**: Reflects pitch (e.g. higher mean F0 for happy, lower for sad).

---

## Setup and data

- **TTS_Emotion_Aware.ipynb**: Uses **LJSpeech** and **ESD** (Emotional Speech Dataset) via `kagglehub`; builds `processed_metadata/esd_ljs_combined.csv`.  
- **evalmetrics_sunobarkmodel.ipynb**: Requires `transformers`, `librosa`, `jiwer`, `openai-whisper`, `pydub`, and a GPU for faster inference.  
- Both notebooks target **Python 3** and **GPU** (e.g. Colab/Kaggle).

---

## Quick start

1. **Train emotion-aware TTS**: Run `TTS_Emotion_Aware.ipynb` (download datasets, build metadata, train Transformer TTS, save checkpoint).  
2. **Generate and evaluate**: Run `evalmetrics_sunobarkmodel.ipynb` (load Suno/Bark, generate the 5 samples, run WER/CER + quality + prosody, save CSV and optional mel-spectrograms).  
3. **Add samples to the README**: Copy the generated MP3s into a `samples/` folder so the audio players above work when viewing the README (e.g. on GitHub/GitLab, if they support `<audio>` in Markdown).
