import os
import whisper
from openpyxl import Workbook

# ===== SETTINGS =====
AUDIO_FOLDER = r"C:\audio_folder"   # <-- apna folder path
OUTPUT_EXCEL = "language_results.xlsx"
MODEL_SIZE = "small"  # tiny / base / smal
# ====================

# Complete Whisper
LANGUAGE_MAP = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "bn": "Bengali",
    "bg": "Bulgarian",
    "ca": "Catalan",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "gu": "Gujarati",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kn": "Kannada",
    "ko": "Korean",
    "km": "Khmer",
    "lo": "Lao",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ms": "Malay",
    "ne": "Nepali",
    "nl": "Dutch",
    "no": "Norwegian",
    "pa": "Punjabi",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "si": "Sinhala",
    "sk": "Slovak",
    "sv": "Swedish",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese"
}

print("Loading Whisper model...")
model = whisper.load_model(MODEL_SIZE)

# Excel setup
wb = Workbook()
ws = wb.active
ws.title = "Language Detection"
ws.append(["File Name", "Language Code", "Detected Language", "Confidence (%)"])

for file in os.listdir(AUDIO_FOLDER):
    if file.lower().endswith((".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4")):
        audio_path = os.path.join(AUDIO_FOLDER, file)
        print(f"Processing: {file}")

        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)

        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        _, probs = model.detect_language(mel)

        lang_code = max(probs, key=probs.get)
        confidence = round(probs[lang_code] * 100, 2)

        lang_full = LANGUAGE_MAP.get(lang_code, f"Unknown ({lang_code})")

        ws.append([file, lang_code, lang_full, confidence])

# Save Excel
wb.save(OUTPUT_EXCEL)

print(f"\nDONE ✅ Excel saved as: {OUTPUT_EXCEL}")
