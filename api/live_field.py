import asyncio
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import sounddevice as sd
import soundfile as sf
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
import io
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel
from scipy.signal import butter, lfilter
from tensorflow import lite as tflite
from tensorflow.nn import softmax


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "shared"))

from shared import functions
from shared.classifier import Classifier
from shared.classifier_config import ClassifierConfig, ResultFormat
from shared.gpio_control import FieldGPIOController

DATA_DIR = REPO_ROOT / "field_data"
AUDIO_DIR = DATA_DIR / "audio"
DB_PATH = DATA_DIR / "detections.db"
BSG_MODEL_DIR = REPO_ROOT / "models" / "bsg_v4"
BIRDNET_MODEL_PATH = REPO_ROOT / "models" / "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"

# Raspberry Pillä oletus on "mic_boost". Tietokoneella voi antaa polun äänitiedostoon (esim. varis.mp3).
AUDIO_SOURCE = os.getenv("AUDIO_SOURCE", "mic_boost")

DATA_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 48000
CLIP_DUR = 3.0
STEP_SECONDS = 1.5
CONFIDENCE_THRESHOLD = 0.70

app = FastAPI(title="LintuTutka API")
gpio = FieldGPIOController()
state = {"lat": 61.4978, "lon": 23.7610}
ws_clients: list[WebSocket] = []
event_loop: asyncio.AbstractEventLoop | None = None


def highpass_filter(data: np.ndarray, cutoff: float = 250.0) -> np.ndarray:
    b, a = butter(4, cutoff / (0.5 * SAMPLE_RATE), btype="high")
    return lfilter(b, a, data).astype(np.float32)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                scientific TEXT NOT NULL,
                finnish TEXT NOT NULL,
                confidence REAL NOT NULL,
                lat REAL,
                lon REAL,
                audio_file TEXT NOT NULL
            )
        """)


async def broadcast(payload: dict) -> None:
    dead = []
    for ws in ws_clients:
        try:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_clients.remove(ws)


def save_detection(scientific: str, finnish: str, confidence: float, audio: np.ndarray) -> dict:
    now_iso = datetime.now(timezone.utc).isoformat()
    filename = f"{int(time.time() * 1000)}_{scientific.replace(' ', '_')}.ogg"
    sf.write(AUDIO_DIR / filename, audio, SAMPLE_RATE, format="OGG", subtype="VORBIS")

    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "INSERT INTO detections (timestamp, scientific, finnish, confidence, lat, lon, audio_file) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (now_iso, scientific, finnish, round(confidence, 4), state["lat"], state["lon"], filename),
        )
        row_id = cur.lastrowid

    return {
        "type": "detection",
        "id": row_id,
        "timestamp": now_iso,
        "scientific": scientific,
        "finnish": finnish,
        "confidence": round(confidence, 3),
        "lat": state["lat"],
        "lon": state["lon"],
        "audio_url": f"/api/detections/{row_id}/audio",
    }


def load_bsg_v4_pipeline():
    with open(BSG_MODEL_DIR / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    cfg_dict = meta["config"]
    cfg_dict["model_path"] = str(BSG_MODEL_DIR / meta["model_file"])
    cfg_dict["tflite_threads"] = 4
    cfg_dict.setdefault("raw_config", {})["birdnet_model_path"] = str(BIRDNET_MODEL_PATH)

    classifier = Classifier(ClassifierConfig.from_dict(cfg_dict))
    classifier.birdnet_interpreter = tflite.Interpreter(
        model_path=str(BIRDNET_MODEL_PATH),
        num_threads=4,
        experimental_preserve_all_tensors=True,
    )
    classifier.birdnet_interpreter.allocate_tensors()

    calibration_params = np.load(BSG_MODEL_DIR / meta["calibration_file"])
    classes_df = pd.read_csv(BSG_MODEL_DIR / meta["classes_file"])
    classes_df["noise"] = classes_df["noise"].astype(bool)

    return classifier, calibration_params, classes_df



def audio_chunk_generator(step_samples: int):
    import glob
    source = os.getenv("AUDIO_SOURCE", "").strip()

    if not (source and os.path.isfile(source)):
        device = None if AUDIO_SOURCE == "default" else AUDIO_SOURCE
        try:
            sd.query_devices(device)
            print(f"Kuunnellaan mikrofonia: {AUDIO_SOURCE}")
            with sd.InputStream(device=device, samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
                while True:
                    chunk, _ = stream.read(step_samples)
                    yield chunk.flatten()
            return
        except Exception:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            downloads_dir = os.path.join(os.path.expanduser("~"), "Downloads")
            matches = (
                glob.glob(os.path.join(base_dir, "**", "*lintu*.*"), recursive=True)
                + glob.glob(os.path.join(downloads_dir, "*lintu*.*"))
            )
            audio_matches = [
                f for f in matches
                if os.path.isfile(f) and f.lower().endswith((".wav", ".mp3", ".ogg", ".flac"))
            ]
            if audio_matches:
                source = audio_matches[0]
            else:
                print(f"Virhe: Ei löydetty yhtään *lintu*-äänitiedostoa kansiosta {base_dir} tai Downloads.")
                return

    if source and os.path.isfile(source):
        print(f"Luetaan äänitiedosto kerran alusta loppuun: {source}")
        data, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True)
        pos = 0
        while pos < len(data):
            chunk = data[pos : pos + step_samples]
            if len(chunk) < step_samples:
                chunk = np.pad(chunk, (0, step_samples - len(chunk)))
            yield chunk.astype(np.float32)
            pos += step_samples
            time.sleep(step_samples / SAMPLE_RATE)
        print("Äänitiedosto käyty kokonaan läpi. Tunnistus pysäytetty.")



def audio_worker() -> None:
    print("Ladataan BirdNET + BSG V4 -malleja...")
    classifier, calibration_params, classes_df = load_bsg_v4_pipeline()
    bird_mask = ~classes_df["noise"].values
    bird_rows = classes_df[bird_mask].reset_index(drop=True)
    print("Mallit ladattu ja valmiina tunnistukseen!")

    ring_buffer = np.zeros(int(SAMPLE_RATE * CLIP_DUR), dtype=np.float32)
    step_samples = int(SAMPLE_RATE * STEP_SECONDS)
    cooldown: dict[str, float] = {}

    for chunk in audio_chunk_generator(step_samples):
        ring_buffer = np.roll(ring_buffer, -step_samples)
        ring_buffer[-step_samples:] = chunk

        filtered = highpass_filter(ring_buffer)
        rms = float(np.sqrt(np.mean(np.square(filtered))))

        t0 = time.perf_counter()
        raw_pred, _ = classifier._classify_raw_waveform(filtered, overlap=0.0, max_pred=False)
        if classifier.config.result_format == ResultFormat.LOGITS:
            raw_pred = softmax(raw_pred, axis=-1).numpy()

        probs = np.asarray(functions.calibrate(np.array(raw_pred)[0, :], calibration_params), dtype=np.float32)

        inference_ms = int((time.perf_counter() - t0) * 1000)

        bird_probs = probs[bird_mask]
        best_idx = int(np.argmax(bird_probs))
        best_prob = float(bird_probs[best_idx])
        best_row = bird_rows.iloc[best_idx]

        def get_finnish_name(row) -> str:
            fi = row["suomenkielinen_nimi"]
            return str(fi).strip() if pd.notna(fi) and str(fi).strip() else str(row["common_name"])

        if best_prob >= 0.05:
            top = {
                "scientific": str(best_row["scientific_name"]),
                "finnish": get_finnish_name(best_row),
                "confidence": round(best_prob, 3),
            }
        else:
            top = {"scientific": "", "finnish": "Hiljaista", "confidence": round(best_prob, 3)}

        if event_loop and ws_clients:
            telemetry = {
                "type": "telemetry",
                "rms_level": round(rms, 4),
                "inference_ms": inference_ms,
                "top_candidate": top,
            }
            asyncio.run_coroutine_threadsafe(broadcast(telemetry), event_loop)

        hit_indices = np.where(bird_probs >= CONFIDENCE_THRESHOLD)[0]
        for idx in hit_indices:
            row = bird_rows.iloc[int(idx)]
            sci = str(row["scientific_name"])
            fi = get_finnish_name(row)
            conf = float(bird_probs[int(idx)])

            now = time.time()
            if (now - cooldown.get(sci, 0)) > 15:
                cooldown[sci] = now
                gpio.signal_detection()
                msg = save_detection(sci, fi, conf, filtered)
                print(f"HAVAINTO: {fi} ({sci}) - {round(conf * 100)} %")
                if event_loop and ws_clients:
                    asyncio.run_coroutine_threadsafe(broadcast(msg), event_loop)


class LocationPayload(BaseModel):
    lat: float
    lon: float


@app.on_event("startup")
async def on_startup():
    global event_loop
    event_loop = asyncio.get_running_loop()
    init_db()
    threading.Thread(target=audio_worker, daemon=True).start()
    gpio.signal_ready()


@app.on_event("shutdown")
def on_shutdown():
    gpio.cleanup()


@app.get("/api/status")
def get_status():
    free_mb = shutil.disk_usage(DATA_DIR).free // (1024 * 1024)
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    return {"status": "recording", "total_detections": count, "disk_free_mb": free_mb}

@app.delete("/api/detections")
def clear_detections():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM detections")
    conn.commit()
    conn.close()
    for audio_file in AUDIO_DIR.glob("*.ogg"):
        try:
            audio_file.unlink()
        except Exception:
            pass
    return {"status": "cleared"}



@app.post("/api/location")
def set_location(loc: LocationPayload):
    state["lat"] = loc.lat
    state["lon"] = loc.lon
    return {"ok": True, "location": state}


@app.get("/api/detections")
def get_detections(since_id: int = 0):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, timestamp, scientific, finnish, confidence, lat, lon FROM detections WHERE id > ? ORDER BY id ASC",
            (since_id,),
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/detections/{detection_id}/audio")
def get_detection_audio(detection_id: int):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT audio_file FROM detections WHERE id = ?", (detection_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Havaintoa ei löydy")
    return FileResponse(AUDIO_DIR / row[0], media_type="audio/ogg")

def _apply_bioacoustic_colormap(norm: np.ndarray) -> np.ndarray:
    """Muuntaa 0..1 matriisin esimerkkikuvan mukaiseksi RGB-lämpökartaksi (musta -> sinivioletti -> magenta -> punainen -> keltainen)."""
    h, w = norm.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # Väripysäkit: (arvo, R, G, B)
    stops = [
        (0.00,   4,   4,  16),  # lähes musta tausta
        (0.22,  14,   8,  68),  # tumma syvänsininen
        (0.45,  88,  12, 132),  # violetti
        (0.65, 195,  22, 110),  # kirkas magenta / purppura
        (0.82, 245,  65,  20),  # hehkuva punainen / oranssi
        (1.00, 255, 235,  50),  # kirkas keltainen (huippuintensiteetti)
    ]

    for i in range(len(stops) - 1):
        v0, r0, g0, b0 = stops[i]
        v1, r1, g1, b1 = stops[i + 1]
        mask = (norm >= v0) & (norm <= v1)
        if np.any(mask):
            t = (norm[mask] - v0) / (v1 - v0)
            rgb[mask, 0] = (r0 + t * (r1 - r0)).astype(np.uint8)
            rgb[mask, 1] = (g0 + t * (g1 - g0)).astype(np.uint8)
            rgb[mask, 2] = (b0 + t * (b1 - b0)).astype(np.uint8)

    return rgb


@app.get("/api/detections/{detection_id}/spectrogram")
def get_detection_spectrogram(detection_id: int):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT audio_file FROM detections WHERE id = ?", (detection_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Havaintoa ei löydy")

    audio_path = AUDIO_DIR / row[0]
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Äänitiedostoa ei löydy")

    # Ladataan 22050 Hz näytteenottotaajuudella -> Nyquist-raja 11 025 Hz (kuten esimerkkikuvassa)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    if len(y) == 0:
        raise HTTPException(status_code=400, detail="Tyhjä äänitiedosto")

    # Korkearesoluutioinen lineaarinen STFT (ei karkeaa Mel-ruudukkoa)
    stft = np.abs(librosa.stft(y, n_fft=1024, hop_length=128))
    S_db = librosa.amplitude_to_db(stft, ref=np.max)

    # Leikataan taustakohina pois (-62 dB -> 0.0, 0 dB -> 1.0), jolloin tausta pysyy syvän mustana
    S_norm = np.clip((S_db + 62.0) / 62.0, 0.0, 1.0)
    # Loiva gammakorjaus korostaa harmonisia yläsäveliä ja trillejä
    S_norm = np.power(S_norm, 1.15)

    # Käännetään pystyakseli (korkeat taajuudet 11 kHz ylös, 0 Hz alas)
    S_flipped = np.flipud(S_norm)
    rgb_array = _apply_bioacoustic_colormap(S_flipped)

    img = Image.fromarray(rgb_array, mode="RGB")
    # Skaalataan pehmeästi mobiilinäytön tarkkuuteen (640 x 320 px)
    img = img.resize((640, 320), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")




@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    ws_clients.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in ws_clients:
            ws_clients.remove(websocket)
