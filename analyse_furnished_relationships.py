"""Where the graph transcribers of the furnished floor plans go wrong, from their transcripts.

    python3 analyse_furnished_relationships.py [val|test]

Reads the last checkpoint's transcripts (`*-<split>-200000.jsonl`) of every run below and prints, at
4 px: plans exactly right, the same without furniture, the borders found by how many rooms of the
room's kind the plan holds, the relationships found by type, and the wall pairs joined that the plan
does not join. Plans exactly right reproduces `records_exact` of the run's CSV.
"""

import collections
import json
import sys
from pathlib import Path

RUNS_DIR = Path(__file__).parent / "results" / "runs"

# (model, relationship order, run folder, file prefix). The first d2g runs pointed at their nodes,
# and their files still carry the old name.
RUNS = [
    ("d2g-pointer", "by-kind", "furnished-d2g-walls-first-by-kind-scratch-f32-seed0", "d2g"),
    ("d2g-pointer", "by-room-kind", "furnished-d2g-pointer-walls-first-by-room-kind-f32-seed0", "d2g-pointer"),
    ("d2g", "by-kind", "furnished-d2g-walls-first-by-kind-f32-seed0", "d2g"),
    ("d2g", "by-room-kind", "furnished-d2g-walls-first-by-room-kind-f32-seed0", "d2g"),
    ("d2tok-graph", "by-kind", "furnished-d2tok-graph-walls-first-by-kind-f32-seed0", "d2tok-graph"),
    ("d2tok-graph", "by-room-kind", "furnished-d2tok-graph-walls-first-by-room-kind-f32-seed0", "d2tok-graph"),
    ("d2tok-twin", "by-kind", "furnished-d2tok-twin-walls-first-by-kind-f32-seed0", "d2tok-twin"),
    ("d2tok-twin", "by-room-kind", "furnished-d2tok-twin-walls-first-by-room-kind-f32-seed0", "d2tok-twin"),
]

ROOMS = {"living", "kitchen", "bedroom", "bathroom", "storage", "balcony"}
WITHOUT_FURNITURE = {"outside wall", "inside wall", "door", "outside door", "window"} | ROOMS


def relationship(kind, a, b):
    """A relationship as a comparable key; joined is held with its two walls in ascending order."""
    return (kind, min(a, b), max(a, b)) if kind == "joined" else (kind, a, b)


def analysed(transcripts):
    plans = exact = exactWithoutFurniture = wrongJoined = 0
    borders, bordersFound = collections.Counter(), collections.Counter()
    ofType, ofTypeFound = collections.Counter(), collections.Counter()
    for line in open(transcripts):
        plan = json.loads(line)
        target, written = plan["target"], plan["predicted"]
        # The target node each written node was matched to, at 4 px, or None.
        matchedTo = plan["matched"]["4"]
        plans += 1

        wanted = [relationship(r["type"], *r["nodes"]) for r in target["relationships"]]
        found = {
            relationship(r["type"], matchedTo[r["nodes"][0]], matchedTo[r["nodes"][1]])
            for r in written["relationships"]
            if None not in (matchedTo[r["nodes"][0]], matchedTo[r["nodes"][1]])
        }
        everyNodeRight = sum(m is not None for m in matchedTo) == len(target["nodes"]) == len(written["nodes"])
        exact += everyNodeRight and set(wanted) == found and len(wanted) == len(written["relationships"])

        keptTarget = {i for i, node in enumerate(target["nodes"]) if node["class"] in WITHOUT_FURNITURE}
        keptWritten = [i for i, node in enumerate(written["nodes"]) if node["class"] in WITHOUT_FURNITURE]
        keptNodesRight = len(keptWritten) == len(keptTarget) and all(matchedTo[i] in keptTarget for i in keptWritten)
        keptWanted = {k for r, k in zip(target["relationships"], wanted) if set(r["nodes"]) <= keptTarget}
        keptFound = {
            relationship(r["type"], matchedTo[r["nodes"][0]], matchedTo[r["nodes"][1]])
            for r in written["relationships"]
            if set(r["nodes"]) <= set(keptWritten) and None not in (matchedTo[r["nodes"][0]], matchedTo[r["nodes"][1]])
        }
        exactWithoutFurniture += keptNodesRight and keptWanted == keptFound

        roomsOfKind = collections.Counter(node["class"] for node in target["nodes"] if node["class"] in ROOMS)
        for r, key in zip(target["relationships"], wanted):
            if r["type"] == "borders":
                sameKind = min(roomsOfKind[target["nodes"][r["nodes"][1]]["class"]], 4)
                borders[sameKind] += 1
                bordersFound[sameKind] += key in found
            ofType[r["type"]] += 1
            ofTypeFound[r["type"]] += key in found
        wrongJoined += sum(1 for key in found if key[0] == "joined" and key not in set(wanted))

    percent = lambda part, whole: 100 * part / whole
    return (
        f"exactly right {percent(exact, plans):5.1f}   without furniture {percent(exactWithoutFurniture, plans):5.1f}   "
        + "borders, 1 / 2 / 3 / 4+ rooms of the kind "
        + " / ".join(f"{percent(bordersFound[n], borders[n]):5.1f}" for n in (1, 2, 3, 4))
        + "   found: "
        + "  ".join(f"{kind} {percent(ofTypeFound[kind], ofType[kind]):.1f}" for kind in sorted(ofType))
        + f"   wrong wall pairs {wrongJoined}"
    )


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    for model, order, folder, prefix in RUNS:
        transcripts = RUNS_DIR / folder / f"{prefix}-synthetic-floorplans-furnished-s-deep-{split}-200000.jsonl"
        if transcripts.exists():
            print(f"{model:12} {order:13} {analysed(transcripts)}")
        else:
            print(f"{model:12} {order:13} not scored yet")
