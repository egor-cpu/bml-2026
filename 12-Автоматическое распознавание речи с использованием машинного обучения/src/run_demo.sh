#!/usr/bin/env bash
# Запуск демонстрации. Использование: ./run_demo.sh [аудиофайл]
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x ../.venv/bin/python ]]; then
    PYTHON=../.venv/bin/python
elif [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
else
    PYTHON=python3
fi

REFERENCE="сегодня мы изучаем машинное обучение"
AUDIO="${1:-speech.wav}"

if [[ ! -f "$AUDIO" ]]; then
    echo "Не найден аудиофайл: $AUDIO" >&2
    exit 1
fi

echo "=== 1. Ручной расчёт CTC ==="
"$PYTHON" ctc_example.py
echo
echo "=== 2. WER на учебном примере ==="
"$PYTHON" wer_example.py
echo

for model in tiny base; do
    echo "=== 3. Whisper: $model ==="
    "$PYTHON" transcribe.py "$AUDIO" --model "$model" --output "$model.json"
    echo
done

echo "=== 4. Фактический WER на записи ==="
"$PYTHON" - "$REFERENCE" <<'PY'
import json
import sys

from wer_example import word_error_rate

reference = sys.argv[1]
for model in ("tiny", "base"):
    with open(f"{model}.json", encoding="utf-8") as source:
        data = json.load(source)
    hypothesis = data["text"]
    print(f"{model}: {hypothesis}")
    print(
        f"  WER={word_error_rate(reference, hypothesis):.2%}; "
        f"RTF={data['rtf']:.3f}; "
        f"инференс={data['inference_seconds']:.3f} с"
    )
PY
