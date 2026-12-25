import os
import io
import glob
import csv
import hashlib
from collections import Counter

import numpy as np
import soundfile as sf
from scipy import signal

# Pemetaan kode emosi pada dataset RAVDESS (sama dengan processmetadata_ravdess.py)
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised',
}
ALLOWED_EMOTIONS = {'neutral', 'happy', 'sad', 'angry'}


def _make_rng(file_name: str, base_seed: int = 42) -> np.random.Generator:
    """Membuat generator acak deterministik berdasarkan nama file."""
    digest = hashlib.sha256(f"{base_seed}:{file_name}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def apply_debate_reverb(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Menambahkan pantulan ruangan (reverberation) ala aula debat."""
    rt60 = float(rng.uniform(0.45, 0.75))
    rir_len = int(sr * rt60)
    t = np.arange(rir_len, dtype=np.float64) / sr

    # Peluruhan eksponensial agar energi turun 60 dB pada t = RT60
    decay_rate = 6.907755 / rt60
    envelope = np.exp(-decay_rate * t)

    # Ekor pantulan difus + pantulan awal diskrit (10-80 ms)
    tail = rng.standard_normal(rir_len) * envelope * 0.25
    sos_damp = signal.butter(2, 6500.0, btype='low', fs=sr, output='sos')
    tail = signal.sosfilt(sos_damp, tail)

    rir = tail
    rir[0] = 1.0  # sinyal langsung
    num_early = int(rng.integers(4, 8))
    for _ in range(num_early):
        delay_idx = int(rng.uniform(0.010, 0.080) * sr)
        if delay_idx < rir_len:
            rir[delay_idx] += rng.uniform(0.15, 0.35) * np.exp(-decay_rate * (delay_idx / sr))

    # Normalisasi energi RIR dan campur (wet/dry) agar karakter mic debat tetap jelas
    rir = rir / np.sqrt(np.sum(rir ** 2) + 1e-12)
    wet = signal.fftconvolve(y, rir, mode='full')[:len(y)]
    wet_mix = float(rng.uniform(0.35, 0.55))
    out = (1.0 - wet_mix) * y + wet_mix * wet
    return out


def _generate_colored_noise(length: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Membuat derau latar ruangan/penonton (pink noise + low rumble)."""
    white = rng.standard_normal(length)
    # Filter pendekatan pink noise (-3 dB/oktaf)
    b_pink = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
    a_pink = np.array([1.0, -2.494956002, 2.017265875, -0.522189400])
    pink = signal.lfilter(b_pink, a_pink, white)

    # Tambahan derau frekuensi rendah (HVAC / gema aula)
    sos_rumble = signal.butter(2, 350.0, btype='low', fs=sr, output='sos')
    rumble = signal.sosfilt(sos_rumble, rng.standard_normal(length))

    noise = 0.75 * pink + 0.25 * rumble + 0.10 * white
    return noise


def add_background_noise(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Menambahkan derau latar dengan SNR acak antara 15 hingga 20 dB."""
    snr_db = float(rng.uniform(15.0, 20.0))
    noise = _generate_colored_noise(len(y), sr, rng)

    # Hitung RMS bicara aktif (frame di atas -35 dB dari puncak) agar jeda hening RAVDESS tidak menipu SNR
    peak = np.max(np.abs(y)) + 1e-12
    active_mask = np.abs(y) > (peak * 10 ** (-35.0 / 20.0))
    if np.any(active_mask):
        sig_rms = np.sqrt(np.mean(y[active_mask] ** 2))
    else:
        sig_rms = np.sqrt(np.mean(y ** 2)) + 1e-12

    noise_rms = np.sqrt(np.mean(noise ** 2)) + 1e-12
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_noise_rms / noise_rms)
    return y + scaled_noise


def apply_lossy_compression(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Simulasi pemangkasan frekuensi tinggi & kompresi lossy MP3 (YouTube/TV)."""
    # Pangkas frekuensi tinggi ala codec/transmisi broadcast (~14.5 kHz)
    cutoff_hz = min(float(rng.uniform(13500.0, 15500.0)), 0.45 * sr)
    sos_lp = signal.butter(6, cutoff_hz, btype='low', fs=sr, output='sos')
    y_lp = signal.sosfilt(sos_lp, y)

    # Cegah clipping sebelum encoding MP3
    peak = np.max(np.abs(y_lp))
    scale = 1.0
    if peak > 0.95:
        scale = 0.95 / peak
        y_lp = y_lp * scale

    # Encode lalu decode melalui MP3 nyata via libsndfile
    comp_level = float(rng.uniform(0.65, 0.85))
    buf = io.BytesIO()
    sf.write(buf, y_lp.astype(np.float32), sr, format='MP3', subtype='MPEG_LAYER_III', compression_level=comp_level)
    buf.seek(0)
    y_mp3, _ = sf.read(buf, dtype='float64')

    if y_mp3.ndim > 1:
        y_mp3 = y_mp3[:, 0]

    # Samakan panjang dan kompensasi encoder delay MP3 lewat korelasi silang singkat
    orig_len = len(y)
    if len(y_mp3) > orig_len:
        max_lag = min(2048, len(y_mp3) - orig_len)
        ref = y_lp[:min(8192, orig_len)]
        best_lag = 0
        best_corr = -np.inf
        for lag in range(0, max_lag + 1, 16):
            seg = y_mp3[lag:lag + len(ref)]
            corr = float(np.dot(ref, seg))
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
        y_mp3 = y_mp3[best_lag:best_lag + orig_len]
    elif len(y_mp3) < orig_len:
        y_mp3 = np.pad(y_mp3, (0, orig_len - len(y_mp3)))

    if scale != 1.0:
        y_mp3 = y_mp3 / scale

    # Safety limiter agar aman disimpan ke PCM_16
    final_peak = np.max(np.abs(y_mp3))
    if final_peak > 0.99:
        y_mp3 = y_mp3 * (0.99 / final_peak)

    return y_mp3


def process_single_file(args: tuple[str, str]) -> tuple[str, str]:
    """Memproses satu file RAVDESS dan menyimpannya ke direktori tujuan."""
    src_path, dst_path = args
    file_name = os.path.basename(src_path)
    rng = _make_rng(file_name)

    y, sr = sf.read(src_path, dtype='float64')
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    y_reverb = apply_debate_reverb(y, sr, rng)
    y_noisy = add_background_noise(y_reverb, sr, rng)
    y_degraded = apply_lossy_compression(y_noisy, sr, rng)

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    sf.write(dst_path, y_degraded, sr, subtype='PCM_16')
    return file_name, dst_path


def generate_metadata(degraded_root: str, output_csv: str) -> None:
    """Membuat metadata CSV untuk dataset RAVDESS yang sudah dimodifikasi."""
    wav_files = sorted(glob.glob(os.path.join(degraded_root, "**", "*.wav"), recursive=True))
    data_list = []

    for file_path in wav_files:
        file_name = os.path.basename(file_path)
        try:
            parts = os.path.splitext(file_name)[0].split('-')
            emotion_label = EMOTION_MAP.get(parts[2], 'unknown')
            actor = parts[6]
            gender = "female" if int(actor) % 2 == 0 else "male"
        except (IndexError, ValueError):
            emotion_label = 'unknown'
            gender = 'unknown'
            actor = 'unknown'

        if emotion_label in ALLOWED_EMOTIONS:
            data_list.append({
                'File_Name': file_name,
                'File_Path': file_path,
                'Emotion': emotion_label,
                'Gender': gender,
                'Actor': f"Actor_{actor}",
            })

    if data_list:
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=data_list[0].keys())
            writer.writeheader()
            writer.writerows(data_list)

        counts = Counter(row['Emotion'] for row in data_list)
        print(f"\nMetadata tersimpan ke: {output_csv} (total {len(data_list)} baris)")
        for emo, cnt in counts.items():
            print(f"- {emo}: {cnt}")


if __name__ == "__main__":
    SRC_ROOT = r"C:\Users\Risyad\Documents\teze\Eksperimen_Jurnal\Dataset_Asli\Ravdess"
    DST_ROOT = r"C:\Users\Risyad\Documents\teze\Eksperimen_Jurnal\Dataset_Asli\Ravdess_Degraded"
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    META_CSV = os.path.join(SCRIPT_DIR, "ravdess_degraded_metadata.csv")

    src_files = sorted(glob.glob(os.path.join(SRC_ROOT, "**", "*.wav"), recursive=True))
    tasks = [
        (src, os.path.join(DST_ROOT, os.path.relpath(src, SRC_ROOT)))
        for src in src_files
    ]

    print(f"Memproses {len(tasks)} file audio RAVDESS...")
    for idx, task in enumerate(tasks, start=1):
        process_single_file(task)
        if idx % 300 == 0 or idx == len(tasks):
            print(f"Progres: {idx}/{len(tasks)} file selesai")

    print(f"Salinan terdegradasi selesai dibuat di: {DST_ROOT}")
    generate_metadata(DST_ROOT, META_CSV)
