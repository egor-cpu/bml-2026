import argparse
import json
import time
from pathlib import Path
import whisper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", choices=("tiny", "base"), default="base")
    parser.add_argument("--output", type=Path, default=Path("transcription.json"))
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error("Аудиофайл не найден")
    started = time.perf_counter()
    model = whisper.load_model(args.model, device="cpu")
    load_seconds = time.perf_counter() - started
    audio = whisper.load_audio(str(args.audio))
    duration_seconds = len(audio) / whisper.audio.SAMPLE_RATE
    if duration_seconds == 0:
        parser.error("Аудиофайл пуст")
    started = time.perf_counter()
    result = model.transcribe(audio, language="ru", task="transcribe",
                              fp16=False, temperature=0)
    inference_seconds = time.perf_counter() - started
    report = {
        "audio": str(args.audio), "model": args.model, "device": "cpu",
        "language": "ru", "task": "transcribe", "temperature": 0,
        "fp16": False, "text": result["text"].strip(),
        "model_load_seconds": load_seconds,
        "audio_duration_seconds": duration_seconds,
        "inference_seconds": inference_seconds,
        "rtf": inference_seconds / duration_seconds,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["text"])
    print(f"RTF={report['rtf']:.3f}")
    print(f"Результат сохранён: {args.output}")


if __name__ == "__main__":
    main()
