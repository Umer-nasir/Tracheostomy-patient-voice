import csv
import os
import time
from faster_whisper import WhisperModel

CSV_PATH = r"C:\Users\umern\Downloads\v2_transcripts_to_correct.csv"
AUDIO_DIR = r"C:\Users\umern\Downloads\Input_v2\input_v2"

MODEL_SIZE = "base.en"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

print(f"Loading faster-whisper {MODEL_SIZE} on {DEVICE} ({COMPUTE_TYPE})...")
model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

total = len(rows)
start_time = time.time()

for i, row in enumerate(rows):
    filepath = os.path.join(AUDIO_DIR, row["file"])
    if not os.path.exists(filepath):
        print(f"[{i+1}/{total}] SKIP  {row['file']} (not found)")
        continue

    segments, info = model.transcribe(filepath, beam_size=5, language="en")
    text = " ".join(seg.text for seg in segments).strip()

    row["corrected_transcript"] = text

    elapsed = time.time() - start_time
    avg = elapsed / (i + 1)
    remaining = avg * (total - i - 1)
    print(f"[{i+1}/{total}] {'OK' if text else '--'}  {row['file']}  |  {text or '(silent)'}  |  "
          f"Elapsed: {elapsed:.1f}s  Remaining: {remaining:.0f}s")

with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["file", "rough_transcript", "corrected_transcript"])
    writer.writeheader()
    writer.writerows(rows)

duration = time.time() - start_time
done = sum(1 for r in rows if r["corrected_transcript"].strip())
print(f"\nDone! {done}/{total} transcribed in {duration:.0f}s ({duration/total:.1f}s per file)")
