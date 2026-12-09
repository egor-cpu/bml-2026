import argparse
import re


def normalize(text):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def word_error_rate(reference, hypothesis):
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("Для этой учебной реализации нужен непустой эталон.")
    previous = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, start=1):
        current = [i]
        for j, candidate in enumerate(hyp, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (word != candidate)))
        previous = current
    return previous[-1] / len(ref)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="сегодня мы изучаем машинное обучение")
    parser.add_argument("--hypothesis", default="сегодня мы изучаем глубокое обучение")
    args = parser.parse_args()
    score = word_error_rate(args.reference, args.hypothesis)
    print(f"WER={score:.2%}")


if __name__ == "__main__":
    main()
