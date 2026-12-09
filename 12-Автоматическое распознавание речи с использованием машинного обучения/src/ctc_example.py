from collections import defaultdict
from itertools import groupby, product
from math import isclose, log, prod


def collapse(path):
    return "".join(c for c, _ in groupby(path) if c != "_")


def distribution(alphabet, probabilities):
    result = defaultdict(float)
    matching = []
    for ids in product(range(len(alphabet)), repeat=len(probabilities)):
        path = tuple(alphabet[i] for i in ids)
        probability = prod(probabilities[t][i] for t, i in enumerate(ids))
        text = collapse(path)
        result[text] += probability
        if text == "да":
            matching.append((path, probability))
    return result, matching


def main():
    alphabet = ("_", "д", "а")
    probabilities = [(0.1, 0.6, 0.3), (0.2, 0.5, 0.3), (0.1, 0.2, 0.7)]
    result, matching = distribution(alphabet, probabilities)
    for path, probability in matching:
        print(" ".join(path), f"{probability:.3f}")
    greedy = tuple(alphabet[max(range(3), key=row.__getitem__)] for row in probabilities)
    print("Greedy:", " ".join(greedy), "->", collapse(greedy))
    print(f"P(да)={result['да']:.3f}; loss={-log(result['да']):.4f}")
    print(f"All text probabilities sum to {sum(result.values()):.6f}")
    assert len(matching) == 5
    assert isclose(result["да"], 0.473)
    assert isclose(sum(result.values()), 1.0)
    assert collapse(("а", "_", "а")) == "аа"
    counterexample, _ = distribution(("_", "а"), [(0.6, 0.4)] * 2)
    assert isclose(counterexample["а"], 0.64)
    print("Counterexample: P(empty)=0.36, P(а)=0.64")
    frames = 1 + (16000 - 400) // 160
    assert frames == 98
    print("Frames:", frames)


if __name__ == "__main__":
    main()
