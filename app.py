import asyncio
import csv
import json
import logging
import os
import time
import queue
import requests
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import io
import soundfile as sf

# --- Configuration & Logging Setup ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI()

# Global tracking for active recording state
active_stream_task = None
audio_queue = queue.Queue()
zoom_seq_counter = 0

def get_input_devices():
    """Fetches list of available microphone options from sounddevice."""
    devices_list = []
    try:
        device_info = sd.query_devices()
        default_input = sd.default.device[0]
        for idx, dev in enumerate(device_info):
            if dev['max_input_channels'] > 0:
                devices_list.append({
                    "id": idx,
                    "name": f"{dev['name']} ({int(dev['default_samplerate'])}Hz)",
                    "default": idx == default_input
                })
    except Exception as e:
        logger.error(f"Error querying audio devices: {e}")
    return devices_list


def send_sync_to_ws(websocket: WebSocket, data: dict):
    """Helper to send JSON from a synchronous context using the event loop."""
    loop = asyncio.get_event_loop()
    if loop.is_running():
        asyncio.run_coroutine_threadsafe(websocket.send_json(data), loop)


def post_to_zoom(zoom_url: str, text: str, websocket: WebSocket = None):
    """Sends transcribed text payload securely to Zoom Closed Caption Token URL endpoint."""
    global zoom_seq_counter
    if not text.strip():
        return
    if not zoom_url:
        logger.warning("Zoom URL is empty, skipping caption push.")
        return

    seq = zoom_seq_counter
    zoom_seq_counter += 1

    # Zoom CC API requires seq as URL query param, raw text as plain-text body
    separator = '&' if '?' in zoom_url else '?'
    url_with_seq = f"{zoom_url}{separator}seq={seq}&lang=en-US"
    headers = {'Content-Type': 'text/plain; charset=utf-8'}

    try:
        response = requests.post(
            url_with_seq,
            data=f"{text} ".encode('utf-8'),
            headers=headers,
            timeout=5
        )
        if response.status_code == 200:
            logger.info(f"✅ Zoom CC posted [{seq}]: '{text}'")
        elif response.status_code == 400:
            msg = "⚠️ Zoom CC Token URL is INVALID or EXPIRED. Get a fresh token URL from inside your active Zoom meeting."
            logger.error(msg)
            if websocket:
                try:
                    send_sync_to_ws(websocket, {"type": "status_log", "message": msg})
                    send_sync_to_ws(websocket, {"type": "status_change", "status": "error", "message": msg})
                except Exception:
                    pass
        elif response.status_code == 403:
            msg = "⚠️ Zoom CC: Token URL is expired or your account lacks permission. Generate a fresh token from Live Transcript → Set up/manual captioner in your meeting. Some Zoom license tiers (Basic/Free) do not support the CC API."
            logger.error(msg)
            if websocket:
                try:
                    send_sync_to_ws(websocket, {"type": "status_log", "message": msg})
                    send_sync_to_ws(websocket, {"type": "status_change", "status": "error", "message": msg})
                except Exception:
                    pass
        elif response.status_code == 404:
            msg = "⚠️ Zoom CC: Meeting not found or has ended. Get a new token URL."
            logger.error(msg)
            if websocket:
                try:
                    send_sync_to_ws(websocket, {"type": "status_log", "message": msg})
                except Exception:
                    pass
        else:
            msg = f"Zoom CC API error {response.status_code}: {response.text[:200]}"
            logger.warning(msg)
            if websocket:
                try:
                    send_sync_to_ws(websocket, {"type": "status_log", "message": msg})
                except Exception:
                    pass
    except Exception as e:
        logger.error(f"Failed to reach Zoom API: {e}")
        if websocket:
            try:
                send_sync_to_ws(websocket, {"type": "status_log", "message": f"Zoom API Connection Error: {e}"})
            except Exception:
                pass


async def audio_processing_loop(websocket: WebSocket, config: dict):
    """Asynchronous background worker mapping hardware input stream to transcription loops."""
    zoom_url = config.get("zoom_url")
    mic_index = config.get("mic_index")
    stt_engine = config.get("stt_engine", "google")
    openai_key = config.get("openai_key")
    silence_threshold = config.get("silence_threshold", 0.010)
    silence_duration = config.get("silence_duration", 0.8)

    sample_rate = 16000
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 300

    recording_buffer = []
    silent_chunks_limit = int((silence_duration * sample_rate) / 1024)
    silent_chunks_counter = 0
    is_speaking = False

    def audio_callback(indata, frames, time_info, status):
        if status:
            logger.warning(f"Sounddevice warning encountered: {status}")
        audio_queue.put(indata.copy())

    try:
        stream = sd.InputStream(
            device=mic_index,
            channels=1,
            samplerate=sample_rate,
            blocksize=1024,
            callback=audio_callback
        )
        
        with stream:
            await websocket.send_json({"type": "status_change", "status": "listening", "message": "Microphone pipeline open. Streaming active..."})
            
            while True:
                await asyncio.sleep(0.001)
                
                while not audio_queue.empty():
                    try:
                        data_chunk = audio_queue.get_nowait()
                    except queue.Empty:
                        break
                    rms = np.sqrt(np.mean(data_chunk**2))
                    
                    try:
                        await websocket.send_json({"type": "audio_level", "rms": float(rms)})
                    except Exception:
                        pass
                    
                    if rms > silence_threshold:
                        if not is_speaking:
                            is_speaking = True
                        silent_chunks_counter = 0
                        recording_buffer.append(data_chunk)
                    else:
                        if is_speaking:
                            recording_buffer.append(data_chunk)
                            silent_chunks_counter += 1
                            
                            if silent_chunks_counter >= silent_chunks_limit:
                                is_speaking = False
                                silent_chunks_counter = 0
                                
                                if len(recording_buffer) > 8:
                                    full_phrase_audio = np.concatenate(recording_buffer, axis=0)
                                    recording_buffer = []
                                    
                                    full_phrase_audio = np.clip(full_phrase_audio, -1.0, 1.0)
                                    full_phrase_audio = full_phrase_audio - np.mean(full_phrase_audio)
                                    peak = np.max(np.abs(full_phrase_audio))
                                    if peak > 0.001:
                                        full_phrase_audio = full_phrase_audio / peak * 0.95
                                    
                                    raw_data = (full_phrase_audio * 32767).astype(np.int16).tobytes()
                                    audio_data = sr.AudioData(raw_data, sample_rate, 2)
                                    
                                    asyncio.create_task(TranscribeAndEmit(audio_data, recognizer, stt_engine, openai_key, zoom_url, websocket))
                                else:
                                    recording_buffer = []

    except Exception as e:
        logger.error(f"Critical execution fault triggered inside internal device capture thread loops: {e}")
        await websocket.send_json({"type": "status_log", "message": f"Hardware Configuration Error: {str(e)}"})
        await websocket.send_json({"type": "status_change", "status": "ready", "message": "System idle."})


async def TranscribeAndEmit(audio_data, recognizer, engine, api_key, zoom_url, websocket: WebSocket):
    """Performs extraction against remote recognition providers without locking the server loop thread."""
    text_output = ""
    try:
        if engine == "openai_api":
            if not api_key:
                await websocket.send_json({"type": "status_log", "message": "Error: Whisper configuration missing valid API Key authorization strings."})
                return
            text_output = recognizer.recognize_whisper_api(audio_data, api_key=api_key)
        else:
            text_output = recognizer.recognize_google(audio_data)

        text_output = text_output.strip()
        if text_output:
            await websocket.send_json({"type": "transcription", "text": text_output})
            post_to_zoom(zoom_url, text_output, websocket)

    except sr.UnknownValueError:
        logger.info("Speech processing failed to parse structural tokens (Unrecognized sentence audio frame fragment).")
    except sr.RequestError as req_err:
        await websocket.send_json({"type": "status_log", "message": f"Provider API Network Connectivity Interruption Exception: {req_err}"})
    except Exception as gen_err:
        logger.error(f"Underlying processing failure trace caught during parsing conversions execution: {gen_err}")


# --- Correction Tool Configuration ---
CSV_PATH = r"C:\Users\umern\Downloads\v2_transcripts_to_correct.csv"
AUDIO_DIR = r"C:\Users\umern\Downloads\Input_v2\input_v2"

def load_transcripts():
    rows = []
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def save_transcripts(rows):
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "rough_transcript", "corrected_transcript"])
        writer.writeheader()
        writer.writerows(rows)

# --- Correction Tool API ---

@app.get("/api/transcripts")
async def get_transcripts(category: str = "", status: str = ""):
    rows = load_transcripts()
    if category:
        rows = [r for r in rows if r["file"].startswith(category)]
    if status == "done":
        rows = [r for r in rows if r["corrected_transcript"].strip()]
    elif status == "pending":
        rows = [r for r in rows if not r["corrected_transcript"].strip()]
    return JSONResponse(rows)

# In‑memory config store (Zoom token, mic, etc.)
_runtime_config = {
    "zoom_url": "",
    "mic_index": None,
    "stt_engine": "google",
    "openai_key": "",
    "silence_threshold": 0.010,
    "silence_duration": 0.8,
}

@app.post("/api/config")
async def set_config(config: dict):
    """Update runtime configuration used by the audio pipeline.
    Expected keys: zoom_url, mic_index, stt_engine, openai_key,
    silence_threshold, silence_duration.
    """
    for key, val in config.items():
        if key in _runtime_config:
            _runtime_config[key] = val
    return JSONResponse({"status": "ok", "config": _runtime_config})

class UpdatePayload(BaseModel):
    file: str
    corrected_transcript: str

@app.post("/api/transcripts/update")
async def update_transcript(payload: UpdatePayload):
    rows = load_transcripts()
    for row in rows:
        if row["file"] == payload.file:
            row["corrected_transcript"] = payload.corrected_transcript
            save_transcripts(rows)
            return JSONResponse({"status": "ok", "file": payload.file})
    return JSONResponse({"status": "error", "message": "File not found"}, status_code=404)

@app.get("/api/audio/{filename:path}")
async def serve_audio(filename: str):
    filepath = os.path.join(AUDIO_DIR, filename)
    if not os.path.exists(filepath):
        return JSONResponse({"error": "File not found"}, status_code=404)
    with open(filepath, "rb") as f:
        content = f.read()
    return Response(content=content, media_type="audio/wav")

@app.get("/api/categories")
async def get_categories():
    rows = load_transcripts()
    cats = {}
    for r in rows:
        prefix = r["file"].split("_")[0]
        cats[prefix] = cats.get(prefix, 0) + 1
    return JSONResponse(cats)

@app.get("/api/stats")
async def get_stats():
    rows = load_transcripts()
    total = len(rows)
    done = sum(1 for r in rows if r["corrected_transcript"].strip())
    return JSONResponse({"total": total, "done": done, "pending": total - done})

# --- Upload & Bulk Import ---

@app.post("/api/transcripts/upload")
async def upload_audio(file: UploadFile = File(...), rough_transcript: str = Form("")):
    if not file.filename.lower().endswith(".wav"):
        return JSONResponse({"status": "error", "message": "Only WAV files are supported"}, status_code=400)
    
    rows = load_transcripts()
    existing_names = {r["file"] for r in rows}
    
    dest_path = os.path.join(AUDIO_DIR, file.filename)
    if os.path.exists(dest_path):
        base, ext = os.path.splitext(file.filename)
        counter = 1
        while os.path.exists(os.path.join(AUDIO_DIR, f"{base}_{counter}{ext}")):
            counter += 1
        file.filename = f"{base}_{counter}{ext}"
        dest_path = os.path.join(AUDIO_DIR, file.filename)
    
    content = await file.read()
    with open(dest_path, "wb") as f:
        f.write(content)
    
    if not rough_transcript:
        try:
            data, sr_rate = sf.read(io.BytesIO(content))
            if len(data.shape) > 1:
                data = data.mean(axis=1)
            raw_int16 = (data * 32767).astype(np.int16).tobytes()
            audio_data = sr.AudioData(raw_int16, sr_rate, 2)
            recognizer = sr.Recognizer()
            rough_transcript = recognizer.recognize_google(audio_data)
        except Exception as e:
            logger.warning(f"Auto-transcribe failed for {file.filename}: {e}")
            rough_transcript = ""
    
    rows.append({
        "file": file.filename,
        "rough_transcript": rough_transcript,
        "corrected_transcript": ""
    })
    save_transcripts(rows)
    return JSONResponse({"status": "ok", "file": file.filename, "rough_transcript": rough_transcript})

@app.post("/api/transcripts/bulk-import")
async def bulk_import(source_dir: str = Form("")):
    if not source_dir or not os.path.isdir(source_dir):
        return JSONResponse({"status": "error", "message": "Invalid directory path"}, status_code=400)
    
    rows = load_transcripts()
    existing_names = {r["file"] for r in rows}
    added = 0
    
    recognizer = sr.Recognizer()
    
    for fname in os.listdir(source_dir):
        if not fname.lower().endswith(".wav"):
            continue
        if fname in existing_names:
            continue
        
        filepath = os.path.join(source_dir, fname)
        dest_path = os.path.join(AUDIO_DIR, fname)
        
        import shutil
        shutil.copy2(filepath, dest_path)
        
        rough = ""
        try:
            data, sr_rate = sf.read(filepath)
            if len(data.shape) > 1:
                data = data.mean(axis=1)
            raw_int16 = (data * 32767).astype(np.int16).tobytes()
            audio_data = sr.AudioData(raw_int16, sr_rate, 2)
            rough = recognizer.recognize_google(audio_data)
        except Exception as e:
            logger.warning(f"Auto-transcribe failed for {fname}: {e}")
        
        rows.append({
            "file": fname,
            "rough_transcript": rough,
            "corrected_transcript": ""
        })
        existing_names.add(fname)
        added += 1
    
    if added:
        save_transcripts(rows)
    
    return JSONResponse({"status": "ok", "added": added})


# --- Correction Tool Frontend ---
@app.get("/correct", response_class=HTMLResponse)
async def get_correction_tool():
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Transcript Correction Tool</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700" rel="stylesheet" />
    <style>
        :root { --bg: #0b0c10; --card: rgba(22,26,35,0.65); --primary: #4f46e5; --primary-glow: rgba(79,70,229,0.4); --accent: #00f2fe; --text: #f3f4f6; --muted: #9ca3af; --success: #10b981; --error: #ef4444; --border: rgba(255,255,255,0.08); }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Inter', sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; background-image: radial-gradient(circle at 10% 20%, rgba(79,70,229,0.15) 0%, transparent 40%); }
        header { padding: 1.5rem 2rem; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); background: rgba(11,12,16,0.5); backdrop-filter: blur(12px); flex-wrap: wrap; gap: 0.75rem; }
        .logo { font-weight: 700; font-size: 1.3rem; display: flex; align-items: center; gap: 0.5rem; }
        .header-actions { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; }
        .stats { display: flex; gap: 1.5rem; font-size: 0.85rem; color: var(--muted); }
        .stats span strong { color: var(--text); }
        .container { display: flex; height: calc(100vh - 70px); }
        .sidebar { width: 300px; min-width: 300px; border-right: 1px solid var(--border); overflow-y: auto; padding: 1rem; background: rgba(22,26,35,0.3); }
        .main-panel { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 2rem; }
        .card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 2rem; width: 100%; max-width: 700px; backdrop-filter: blur(16px); box-shadow: 0 8px 32px 0 rgba(0,0,0,0.3); display: flex; flex-direction: column; gap: 1.5rem; }
        .btn { padding: 0.75rem 2rem; border: none; border-radius: 8px; font-size: 0.9rem; font-weight: 600; cursor: pointer; transition: all 0.3s; display: flex; align-items: center; gap: 0.5rem; justify-content: center; }
        .btn-primary { background: linear-gradient(135deg, var(--primary), #4facfe); color: #fff; }
        .btn-secondary { background: rgba(255,255,255,0.05); color: var(--text); border: 1px solid var(--border); }
        .toast { position: fixed; bottom: 2rem; right: 2rem; background: var(--success); color: #fff; padding: 0.75rem 1.5rem; border-radius: 8px; font-weight: 500; font-size: 0.85rem; transform: translateY(100px); opacity: 0; transition: all 0.3s ease; z-index: 100; }
        .toast.show { transform: translateY(0); opacity: 1; }
    </style>
</head>
<body>
<header>
    <div class="logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/></svg>
        Transcript Corrector
    </div>
    <div class="header-actions">
        <input type="text" id="zoomUrlInput" placeholder="Zoom Closed‑Caption token URL" style="flex:1;padding:0.5rem 0.75rem;background:rgba(255,255,255,0.05);border:1px solid var(--border);border-radius:8px;color:var(--text);font-size:0.85rem;" />
        <button class="btn btn-primary" id="connectBtn" onclick="connectZoom()">Connect</button>
        <button class="btn btn-secondary" id="startBtn" onclick="startStreaming()" disabled>Start</button>
        <button class="btn btn-secondary" id="stopBtn" onclick="stopStreaming()" disabled>Stop</button>
        <button class="btn btn-secondary" style="padding:0.5rem 1rem;font-size:0.8rem;" onclick="document.getElementById('uploadInput').click()">Upload</button>
        <button class="btn btn-secondary" style="padding:0.5rem 1rem;font-size:0.8rem;" onclick="bulkImport()">Import Folder</button>
        <input type="file" id="uploadInput" accept=".wav" style="display:none" onchange="uploadFile(this)" />
        <div class="stats" id="statsBar">
            <span>Total: <strong id="statTotal">0</strong></span>
            <span>Done: <strong id="statDone" style="color:var(--success)">0</strong></span>
            <span>Pending: <strong id="statPending" style="color:var(--error)">0</strong></span>
        </div>
    </div>
</header>
<div class="container">
    <!-- Sidebar and Main Panel content remains ... -->
</div>
<div class="toast" id="toast"></div>
<script>
    let ws = null;
    function connectZoom() {
        const url = document.getElementById('zoomUrlInput').value.trim();
        if (!url) { alert('Please enter a Zoom Closed‑Caption token URL'); return; }
        localStorage.setItem('zoom_url', url);
        document.getElementById('zoomUrlInput').disabled = true;
        document.getElementById('connectBtn').disabled = true;
        document.getElementById('startBtn').disabled = false;
        ws = new WebSocket(`${location.protocol.replace('http', 'ws')}//${location.host}/ws`);
        ws.onopen = async () => { await ws.send(JSON.stringify({type: 'get_devices'})); };
        ws.onmessage = (e) => { console.log(e.data); };
        ws.onclose = () => { showToast('WebSocket disconnected'); };
    }
    async function startStreaming() {
        if (!ws || ws.readyState !== WebSocket.OPEN) { alert('WebSocket not connected'); return; }
        const zoomUrl = localStorage.getItem('zoom_url') || '';
        const payload = {type: 'start', zoom_url: zoomUrl};
        ws.send(JSON.stringify(payload));
        document.getElementById('startBtn').disabled = true;
        document.getElementById('stopBtn').disabled = false;
    }
    async function stopStreaming() {
        if (ws && ws.readyState === WebSocket.OPEN) { ws.send(JSON.stringify({type: 'stop'})); }
        document.getElementById('stopBtn').disabled = true;
        document.getElementById('startBtn').disabled = false;
    }
    window.addEventListener('load', () => {
        const saved = localStorage.getItem('zoom_url');
        if (saved) document.getElementById('zoomUrlInput').value = saved;
    });
</script>
</body>
</html>"""


# --- HTML Frontend Route ---
@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Zoom Live Captions Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-color: #0b0c10;
                --card-bg: rgba(22, 26, 35, 0.65);
                --primary-color: #4f46e5;
                --primary-glow: rgba(79, 70, 229, 0.4);
                --secondary-color: #00f2fe;
                --accent-color: #4facfe;
                --text-color: #f3f4f6;
                --text-muted: #9ca3af;
                --success-color: #10b981;
                --error-color: #ef4444;
                --border-color: rgba(255, 255, 255, 0.08);
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                font-family: 'Inter', sans-serif;
                background-color: var(--bg-color);
                color: var(--text-color);
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                overflow-x: hidden;
                background-image: 
                    radial-gradient(circle at 10% 20%, rgba(79, 70, 229, 0.15) 0%, transparent 40%),
                    radial-gradient(circle at 90% 80%, rgba(0, 242, 254, 0.1) 0%, transparent 40%);
            }

            header {
                padding: 2rem 2rem 1rem 2rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid var(--border-color);
                background: rgba(11, 12, 16, 0.5);
                backdrop-filter: blur(12px);
            }

            .logo {
                font-family: 'Outfit', sans-serif;
                font-size: 1.5rem;
                font-weight: 700;
                background: linear-gradient(135deg, var(--secondary-color), var(--primary-color));
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }

            .status-badge {
                padding: 0.5rem 1rem;
                border-radius: 9999px;
                font-size: 0.85rem;
                font-weight: 600;
                display: flex;
                align-items: center;
                gap: 0.5rem;
                border: 1px solid var(--border-color);
                background: rgba(255, 255, 255, 0.03);
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            .status-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background-color: var(--text-muted);
            }

            .status-dot.active {
                background-color: var(--success-color);
                box-shadow: 0 0 10px var(--success-color);
                animation: pulse 1.5s infinite;
            }

            .status-dot.error {
                background-color: var(--error-color);
                box-shadow: 0 0 10px var(--error-color);
            }

            @keyframes pulse {
                0% { transform: scale(0.95); opacity: 0.5; }
                50% { transform: scale(1.1); opacity: 1; }
                100% { transform: scale(0.95); opacity: 0.5; }
            }

            main {
                max-width: 1200px;
                width: 100%;
                margin: 0 auto;
                padding: 2rem;
                display: grid;
                grid-template-columns: 1fr 1.5fr;
                gap: 2rem;
                flex-grow: 1;
            }

            @media (max-width: 900px) {
                main {
                    grid-template-columns: 1fr;
                }
            }

            .panel {
                background: var(--card-bg);
                border: 1px solid var(--border-color);
                border-radius: 16px;
                padding: 2rem;
                backdrop-filter: blur(16px);
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            }

            h2 {
                font-family: 'Outfit', sans-serif;
                font-size: 1.25rem;
                font-weight: 600;
                border-bottom: 1px solid var(--border-color);
                padding-bottom: 0.75rem;
                color: #ffffff;
            }

            .form-group {
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
            }

            label {
                font-size: 0.85rem;
                font-weight: 500;
                color: var(--text-muted);
            }

            input, select {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid var(--border-color);
                border-radius: 8px;
                padding: 0.75rem 1rem;
                color: var(--text-color);
                font-family: inherit;
                font-size: 0.95rem;
                transition: all 0.3s ease;
                width: 100%;
            }

            input:focus, select:focus {
                outline: none;
                border-color: var(--primary-color);
                box-shadow: 0 0 0 3px var(--primary-glow);
                background: rgba(255, 255, 255, 0.08);
            }

            .btn {
                background: linear-gradient(135deg, var(--primary-color), var(--accent-color));
                color: #ffffff;
                border: none;
                border-radius: 8px;
                padding: 1rem;
                font-size: 1rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                justify-content: center;
                align-items: center;
                gap: 0.5rem;
                box-shadow: 0 4px 15px var(--primary-glow);
            }

            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px var(--primary-glow);
                filter: brightness(1.1);
            }

            .btn:active {
                transform: translateY(0);
            }

            .btn.stop {
                background: linear-gradient(135deg, var(--error-color), #f43f5e);
                box-shadow: 0 4px 15px rgba(239, 68, 68, 0.4);
            }

            .btn.stop:hover {
                box-shadow: 0 6px 20px rgba(239, 68, 68, 0.6);
            }

            .visualizer-container {
                height: 60px;
                background: rgba(0, 0, 0, 0.2);
                border-radius: 8px;
                border: 1px solid var(--border-color);
                display: flex;
                align-items: center;
                padding: 0 1rem;
                gap: 4px;
                justify-content: center;
            }

            .vis-bar {
                width: 6px;
                height: 5px;
                background-color: var(--secondary-color);
                border-radius: 3px;
                transition: height 0.05s ease, background-color 0.3s ease;
            }

            .right-panel {
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
                height: 100%;
            }

            .log-container {
                flex-grow: 1;
                background: rgba(0, 0, 0, 0.2);
                border-radius: 12px;
                border: 1px solid var(--border-color);
                padding: 1rem;
                font-family: monospace;
                font-size: 0.85rem;
                overflow-y: auto;
                max-height: 250px;
                color: #a78bfa;
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
            }

            .log-entry {
                border-left: 2px solid var(--primary-color);
                padding-left: 0.5rem;
                animation: fadeIn 0.3s ease;
            }

            .caption-display {
                flex-grow: 2;
                background: rgba(0, 0, 0, 0.3);
                border-radius: 12px;
                border: 1px solid var(--border-color);
                padding: 1.5rem;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                min-height: 300px;
            }

            .caption-text-area {
                font-family: 'Outfit', sans-serif;
                font-size: 1.5rem;
                font-weight: 500;
                line-height: 1.6;
                color: #ffffff;
                overflow-y: auto;
                flex-grow: 1;
                margin-bottom: 1rem;
                max-height: 280px;
            }

            .caption-placeholder {
                color: var(--text-muted);
                font-style: italic;
                font-size: 1.1rem;
            }

            .caption-meta {
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-top: 1px solid var(--border-color);
                padding-top: 0.75rem;
                font-size: 0.8rem;
                color: var(--text-muted);
            }

            .alert-box {
                background: rgba(79, 70, 229, 0.08);
                border: 1px solid rgba(79, 70, 229, 0.2);
                border-radius: 8px;
                padding: 0.75rem 1rem;
                font-size: 0.8rem;
                line-height: 1.4;
                color: #c7d2fe;
                display: flex;
                gap: 0.5rem;
                align-items: flex-start;
            }

            footer {
                padding: 1.5rem;
                text-align: center;
                font-size: 0.8rem;
                color: var(--text-muted);
                border-top: 1px solid var(--border-color);
                background: rgba(11, 12, 16, 0.5);
                backdrop-filter: blur(12px);
            }

            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(4px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .hidden {
                display: none !important;
            }
        </style>
    </head>
    <body>

        <header>
            <div class="logo">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"></path>
                    <path d="M19 10v1a7 7 0 0 1-14 0v-1"></path>
                    <line x1="12" x2="12" y1="19" y2="22"></line>
                </svg>
                Zoom Live Captions
            </div>
            <div class="status-badge">
                <div id="statusDot" class="status-dot"></div>
                <span id="statusText">Disconnected</span>
            </div>
        </header>

        <main>
            <div class="panel">
                <h2>Configuration</h2>
                
                <div class="form-group">
                    <label for="zoomUrl">Zoom Closed Caption API URL</label>
                    <input type="text" id="zoomUrl" placeholder="https://wmcc.zoom.us/closedcaption?id=..." />
                </div>

                <div class="form-group">
                    <label for="audioDevice">Microphone Input</label>
                    <select id="audioDevice">
                        <option value="default">Default System Microphone</option>
                    </select>
                </div>

                <div class="form-group">
                    <label for="sttEngine">Speech-to-Text Engine</label>
                    <select id="sttEngine">
                        <option value="google">Google Speech Web API (Free)</option>
                        <option value="openai_api">OpenAI Whisper API (Key required)</option>
                    </select>
                </div>

                <div class="form-group hidden" id="openaiKeyGroup">
                    <label for="openaiKey">OpenAI API Key</label>
                    <input type="password" id="openaiKey" placeholder="sk-..." />
                </div>

                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                    <div class="form-group">
                        <label for="silenceThreshold">VAD Threshold</label>
                        <input type="number" id="silenceThreshold" min="0.001" max="0.5" step="0.001" value="0.010" />
                    </div>
                    <div class="form-group">
                        <label for="silenceDuration">Silence Delay (s)</label>
                        <input type="number" id="silenceDuration" min="0.3" max="3" step="0.1" value="0.8" />
                    </div>
                </div>

                <div class="visualizer-container" id="visualizer"></div>

                <button class="btn" id="startBtn">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                        <polygon points="5 3 19 12 5 21 5 3"></polygon>
                    </svg>
                    Start Captions
                </button>

                <div class="alert-box">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="flex-shrink: 0;">
                        <circle cx="12" cy="12" r="10"></circle>
                        <line x1="12" x2="12" y1="8" y2="12"></line>
                        <line x1="12" x2="12.01" y1="16" y2="16"></line>
                    </svg>
                    <span>Remember to <strong>mute your microphone in Zoom</strong> so your voice isn't broadcast to clients while the captions stream.</span>
                </div>

                <div class="alert-box" style="background: rgba(16, 185, 129, 0.08); border-color: rgba(16, 185, 129, 0.2); color: #a7f3d0;">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="flex-shrink: 0;">
                        <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
                        <polyline points="22 4 12 14.01 9 11.01"></polyline>
                    </svg>
                    <span>To show captions to all participants: In Zoom meeting, click <strong>Live Transcript → Show Captions</strong> (host can set "Show for all participants").</span>
                </div>
            </div>

            <div class="right-panel">
                <div class="caption-display">
                    <h2>Live Zoom Captions</h2>
                    <div class="caption-text-area" id="captionArea">
                        <span class="caption-placeholder">Start the caption streamer and begin speaking. Your words will appear here and in Zoom...</span>
                    </div>
                    <div class="caption-meta">
                        <span id="charCount">0 characters sent</span>
                        <span id="lastSentTime">Not started</span>
                    </div>
                </div>

                <div class="panel" style="flex-grow: 1; padding: 1.5rem;">
                    <h2>System Event Logs</h2>
                    <div class="log-container" id="logContainer">
                        <div class="log-entry" style="border-color: var(--secondary-color);">System dashboard initialized. Connect WebSocket to interact.</div>
                    </div>
                </div>
            </div>
        </main>

        <footer>
            Designed for accessibility and clear communication. Localhost Server.
        </footer>

        <script>
            let ws;
            const startBtn = document.getElementById('startBtn');
            const zoomUrlInput = document.getElementById('zoomUrl');
            const audioDeviceSelect = document.getElementById('audioDevice');
            const sttEngineSelect = document.getElementById('sttEngine');
            const openaiKeyInput = document.getElementById('openaiKey');
            const openaiKeyGroup = document.getElementById('openaiKeyGroup');
            const silenceThresholdInput = document.getElementById('silenceThreshold');
            const silenceDurationInput = document.getElementById('silenceDuration');
            const captionArea = document.getElementById('captionArea');
            const charCount = document.getElementById('charCount');
            const lastSentTime = document.getElementById('lastSentTime');
            const logContainer = document.getElementById('logContainer');
            const statusDot = document.getElementById('statusDot');
            const statusText = document.getElementById('statusText');
            const visualizer = document.getElementById('visualizer');

            const numBars = 16;
            const bars = [];
            for (let i = 0; i < numBars; i++) {
                const bar = document.createElement('div');
                bar.className = 'vis-bar';
                visualizer.appendChild(bar);
                bars.push(bar);
            }

            sttEngineSelect.addEventListener('change', () => {
                if (sttEngineSelect.value === 'openai_api') {
                    openaiKeyGroup.classList.remove('hidden');
                } else {
                    openaiKeyGroup.classList.add('hidden');
                }
            });

            function addLog(message, isSystem = true) {
                const entry = document.createElement('div');
                entry.className = 'log-entry';
                if (!isSystem) {
                    entry.style.borderColor = 'var(--secondary-color)';
                    entry.style.color = '#e9d5ff';
                }
                const timeStr = new Date().toLocaleTimeString();
                entry.textContent = `[${timeStr}] ${message}`;
                logContainer.appendChild(entry);
                logContainer.scrollTop = logContainer.scrollHeight;
            }

            function connectWebSocket() {
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                const wsUrl = `${protocol}//${window.location.host}/ws`;
                
                ws = new WebSocket(wsUrl);

                ws.onopen = () => {
                    statusDot.className = 'status-dot active';
                    statusDot.style.backgroundColor = 'var(--success-color)';
                    statusText.textContent = 'Ready';
                    addLog('Connected to backend server.');
                    ws.send(JSON.stringify({ type: 'get_devices' }));
                };

                ws.onmessage = (event) => {
                    const data = JSON.parse(event.data);
                    
                    if (data.type === 'audio_level') {
                        const level = data.rms;
                        const maxRms = 0.05;
                        const heightFactor = Math.min(1, level / maxRms);
                        
                        bars.forEach((bar, index) => {
                            const distanceToCenter = Math.abs(index - numBars/2) / (numBars/2);
                            const multiplier = 1 - distanceToCenter;
                            const height = Math.max(5, heightFactor * 50 * multiplier);
                            bar.style.height = `${height}px`;
                            
                            if (level > parseFloat(silenceThresholdInput.value)) {
                                bar.style.backgroundColor = 'var(--secondary-color)';
                            } else {
                                bar.style.backgroundColor = 'rgba(79, 70, 229, 0.4)';
                            }
                        });
                    }
                    
                    else if (data.type === 'devices') {
                        audioDeviceSelect.innerHTML = '';
                        const defaultOpt = document.createElement('option');
                        defaultOpt.value = 'default';
                        defaultOpt.textContent = 'Default System Microphone';
                        audioDeviceSelect.appendChild(defaultOpt);

                        data.devices.forEach(device => {
                            const opt = document.createElement('option');
                            opt.value = device.id;
                            opt.textContent = device.name;
                            if (device.default) {
                                opt.selected = true;
                            }
                            audioDeviceSelect.appendChild(opt);
                        });
                        addLog(`Loaded ${data.devices.length} audio input devices.`);
                    }
                    
                    else if (data.type === 'transcription') {
                        if (captionArea.querySelector('.caption-placeholder')) {
                            captionArea.innerHTML = '';
                        }
                        const span = document.createElement('span');
                        span.textContent = data.text + ' ';
                        span.style.animation = 'fadeIn 0.4s ease';
                        captionArea.appendChild(span);
                        captionArea.scrollTop = captionArea.scrollHeight;
                        
                        const length = captionArea.innerText.length;
                        charCount.textContent = `${length} characters sent`;
                        lastSentTime.textContent = `Last spoken: ${new Date().toLocaleTimeString()}`;
                        addLog(`Transcribed: "${data.text}"`, false);
                    }
                    
                    else if (data.type === 'status_log') {
                        addLog(data.message);
                    }
                    
                    else if (data.type === 'status_change') {
                        addLog(`Status: ${data.message}`);
                        if (data.status === 'listening') {
                            statusDot.style.backgroundColor = 'var(--secondary-color)';
                            statusDot.style.boxShadow = '0 0 10px var(--secondary-color)';
                            statusText.textContent = 'Listening';
                            startBtn.innerHTML = `
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                                    <rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect>
                                </svg>
                                Stop Captions
                            `;
                            startBtn.className = 'btn stop';
                        } else {
                            statusDot.style.backgroundColor = 'var(--success-color)';
                            statusDot.style.boxShadow = 'none';
                            statusText.textContent = 'Ready';
                            startBtn.innerHTML = `
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                                    <polygon points="5 3 19 12 5 21 5 3"></polygon>
                                </svg>
                                Start Captions
                            `;
                            startBtn.className = 'btn';
                        }
                    }
                };

                ws.onclose = () => {
                    statusDot.className = 'status-dot error';
                    statusDot.style.backgroundColor = 'var(--error-color)';
                    statusText.textContent = 'Disconnected';
                    addLog('WebSocket disconnected. Attempting to reconnect in 3 seconds...');
                    setTimeout(connectWebSocket, 3000);
                };

                ws.onerror = (error) => {
                    console.error('WebSocket Error:', error);
                };
            }

            startBtn.addEventListener('click', () => {
                const isRunning = startBtn.classList.contains('stop');
                
                if (!isRunning) {
                    const zoomUrl = zoomUrlInput.value.trim();
                    if (!zoomUrl) {
                        alert('Please enter your Zoom Closed Caption API token URL first.');
                        zoomUrlInput.focus();
                        return;
                    }
                    
                    if (!zoomUrl.startsWith('http://') && !zoomUrl.startsWith('https://')) {
                        alert('Invalid Zoom Captioning URL. It should start with http:// or https://');
                        zoomUrlInput.focus();
                        return;
                    }

                    const configData = {
                        type: 'start',
                        zoom_url: zoomUrl,
                        mic_index: audioDeviceSelect.value === 'default' ? null : parseInt(audioDeviceSelect.value),
                        stt_engine: sttEngineSelect.value,
                        openai_key: openaiKeyInput.value.trim(),
                        silence_threshold: parseFloat(silenceThresholdInput.value),
                        silence_duration: parseFloat(silenceDurationInput.value)
                    };
                    
                    ws.send(JSON.stringify(configData));
                    captionArea.innerHTML = '';
                    charCount.textContent = '0 characters sent';
                } else {
                    ws.send(JSON.stringify({ type: 'stop' }));
                }
            });

            window.addEventListener('load', () => {
                connectWebSocket();
            });
        </script>
    </body>
    </html>
    """


async def _cancel_and_await(task):
    if task and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global active_stream_task
    await websocket.accept()
    logger.info("New UI client system attached to standard WebSocket stream handler interface.")
    
    try:
        while True:
            message_text = await websocket.receive_text()
            payload = json.loads(message_text)
            msg_type = payload.get("type")
            
            if msg_type == "get_devices":
                devices = get_input_devices()
                await websocket.send_json({"type": "devices", "devices": devices})
                
            elif msg_type == "start":
                # Use the stored runtime config if the payload does not provide a value
                for key in _runtime_config:
                    if key not in payload:
                        payload[key] = _runtime_config.get(key)
                global zoom_seq_counter
                zoom_seq_counter = 0
                await _cancel_and_await(active_stream_task)
                while not audio_queue.empty():
                    audio_queue.get_nowait()
                
                logger.info("Spinning up background recording thread looping tasks...")
                logger.info(f"Zoom URL configured: {payload.get('zoom_url', 'NONE')}")
                await websocket.send_json({"type": "status_log", "message": "Configuring underlying system audio processing frames handlers..."})
                active_stream_task = asyncio.create_task(audio_processing_loop(websocket, payload))
                
            elif msg_type == "stop":
                await _cancel_and_await(active_stream_task)
                while not audio_queue.empty():
                    audio_queue.get_nowait()
                    
                await websocket.send_json({"type": "status_change", "status": "ready", "message": "Audio capture thread successfully decommissioned safely."})
                await websocket.send_json({"type": "status_log", "message": "Streaming sequence halted."})

    except WebSocketDisconnect:
        logger.info("UI client connection closed context pipeline gracefully loop dropped.")
    finally:
        await _cancel_and_await(active_stream_task)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, log_level="info")