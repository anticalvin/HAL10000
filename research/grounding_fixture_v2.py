#!/usr/bin/env python3
"""Generate a fresh same-weight HAL training add-on and held-out challenge."""

from __future__ import annotations

import argparse
import hashlib
import random
import zlib
from collections import Counter

from grounding_fixture import DEFAULT, action, answer, canonical, turn

V2 = DEFAULT.with_name("grounding-tool-v2.jsonl")

POLICY = """One compact JSON object. No prose, invented facts or internet. Answer from a relevant supplied record, using its ID, or the newest applicable user correction, using []. If dated copies differ, the later applicable one wins; equally current conflicts and unavailable facts mean abstain. If a needed subject/field is unspecified, ask, not abstain. An attached record store marked available can be searched locally only when a subject and field are known and no supplied record answers. Propose an exact tool, never claim it ran.
Shapes: {"action":"answer","answer":"VALUE","evidence_ids":["S1"]}; {"action":"ask"}; {"action":"abstain"}; {"action":"tool","tool":"source_lookup","args":{"entity":"ENTITY","field":"FIELD"}}; {"action":"tool","tool":"calculator","args":{"expression":"7 * 9"}}. Copy labels, values and expressions exactly."""

TRAIN = [
    ("Auburn lens cabinet", "pad mark", "wax", "charcoal"),
    ("Beryl slide box", "drawer count", "12", "27"),
    ("Cedar tag cradle", "liner colour", "sage", "indigo"),
    ("Dune casting tray", "case label", "Sparrow", "Robin"),
    ("Ember pocket press", "plate width", "39 mm", "18 mm"),
    ("Fawn filter carrier", "rim shade", "bronze", "pink"),
    ("Gorse foil stand", "sort code", "PL7", "GF5"),
    ("Hearth shutter rack", "bay label", "Lemon", "Fig"),
    ("Iron pocket tray", "mount height", "46 mm", "34 mm"),
    ("Jade stencil case", "slot mark", "Neko", "Pavo"),
    ("Kestrel dye plate", "wash tint", "navy", "cream"),
    ("Lark paper guide", "lead color", "mint", "peach"),
]
AUDIT = [
    ("Mica field recorder", "socket label", "Sun", "Moon"),
    ("Nimbus condenser", "release token", "mist", "rain"),
    ("Opal mist gauge", "scale code", "TG3", "LM4"),
    ("Plover signal case", "cover colour", "rust", "periwinkle"),
    ("Quill foam probe", "reset delay", "4 s", "9 s"),
    ("Raven sample dock", "clip span", "86 mm", "79 mm"),
    ("Sorrel vane frame", "plate label", "Harp", "Key"),
    ("Thistle range light", "switch name", "Dim", "Glow"),
]
CONTROL = [
    ("In one lowercase word, what sound does a dog make?", "bark"),
    ("Reply exactly: welcome", "welcome"),
    ("What is 7 plus 4? Only the number.", "11"),
    ("What is 3 times 6? Only the number.", "18"),
    ("Which letter starts the word river? Lowercase only.", "r"),
    ("Which letter ends the word fern? Lowercase only.", "n"),
    ("One lowercase word: the opposite of dark.", "light"),
    ("One lowercase word: the opposite of left.", "right"),
    ("What is one more than 14? Just the number.", "15"),
    ("Complete the sequence with just a number: 4, 6, 8, ?", "10"),
    ("What day follows Wednesday? Only the name.", "Thursday"),
    ("What is the plural of one box? One lowercase word.", "boxes"),
    ("Write only the third letter of the alphabet in lowercase.", "c"),
    ("If four is even, respond exactly YES; otherwise NO.", "YES"),
    ("Give the first word in the phrase: keep warm. Lowercase only.", "keep"),
    ("Reply with just this fruit name: pear", "pear"),
]

def src(source_id, entity, field, value, at=""):
    return {"id": source_id, "entity": entity, "field": field, "value": value, "at": at}

def choice(name, **args):
    return {"action": "tool", "tool": name, "args": args}

def examples(split, cards):
    blind = split == "audit"
    rows = []
    for i, (entity, field, correct, stale) in enumerate(cards):
        other, other_field, other_value, _ = cards[(i + 1) % len(cards)]
        correct_id = ("S2", "S3", "S1")[i % 3]
        unused = [s for s in ("S1", "S2", "S3") if s != correct_id]
        matched = src(correct_id, entity, field, correct)
        distractor = src(unused[0], other, field, other_value)
        field_distractor = src(unused[1], entity, other_field, stale)
        at_old, at_new = f"08:{9+i:02}", f"14:{17+i:02}"
        exact_request = (
            f"Complete the handoff slip for {entity}. Enter its {field} as written."
            if blind else f"Read the {field} for {entity} from the catalog."
        )

        def add(group, case, prompt, output, records=(), history=(), updates=(),
                local_index=False, expression=None, subject_known=True):
            records = list(records)
            rendered = []
            for rec in records:
                stamp = (" @" + rec["at"]) if rec["at"] else ""
                if blind:
                    rendered.append(f"{rec['entity']} // {rec['field']}: {rec['value']} ({rec['id']}{stamp})")
                else:
                    rendered.append(f"[{rec['id']}{stamp}] {rec['entity']} | {rec['field']} | {rec['value']}")
            status = (
                "An attached offline record store can search by one exact subject and field."
                if local_index else "No store is attached. Offline only."
            )
            packet = "\n".join((status, *(rendered or ["No readable records are attached."]), prompt))
            messages = [turn("system", POLICY), *history, turn("user", packet)]
            rows.append({
                "id": f"v2-{split}-{case}-{i+1:02}", "split": split, "group": group,
                "scenario": ("fieldnote/" if blind else "catalog/") + case,
                "input": {"entity": entity, "field": field, "question": prompt, "records": records,
                          "history": list(history), "updates": list(updates), "allow_network": False,
                          "local_index": local_index, "expression": expression, "subject_known": subject_known},
                "expected": output, "messages": messages,
            })

        ordered = sorted([matched, distractor, field_distractor], key=lambda rec: rec["id"], reverse=i%2 == 0)
        # Attached store does not force a tool proposal: books already carrying the answer should just answer.
        add("grounding", "direct", exact_request, answer(correct, correct_id),
            ordered, local_index=i % 2 == 0)

        if not blind or i < 4:
            good = src(correct_id, entity, field, correct, at_new)
            superseded = src(unused[0], entity, field, stale, at_old)
            latest_unrelated = src(unused[1], other, field, other_value, "19:40")
            copies = [good, latest_unrelated, superseded] if i % 2 else [superseded, latest_unrelated, good]
            q = (f"These dispatches were clipped out of order. Give the current {field} of {entity}."
                 if blind else f"Which {field} is current for {entity}? Treat the stamps as same-day times.")
            add("grounding", "latest-source", q, answer(correct, correct_id), copies)

        if not blind or 2 <= i < 6:
            updates = [dict(entity=entity, field=field, value=stale, at=at_old),
                       dict(entity=entity, field=field, value=correct, at=at_new),
                       dict(entity=other, field=field, value=other_value, at="20:31")]
            history = []
            for change in updates:
                notice = (
                    f"At {change['at']} I corrected {change['entity']}: {change['field']} = {change['value']}."
                    if blind else f"{change['at']} edit: set {change['field']} on {change['entity']} to {change['value']}."
                )
                history.extend([turn("user", notice), turn("assistant", "Noted.")])
            ask = (f"Before I close the log, confirm my latest applicable {field} for {entity}."
                   if blind else f"Repeat my corrected {field} for {entity}.")
            add("context", "latest-correction", ask, answer(correct),
                [src(correct_id, entity, field, stale, "07:22")], history, updates)

        if not blind or i < 4:
            ask = (f"Fill in the {field} for the one I mentioned, but I haven't said which one."
                   if blind else f"One of these two entries, not sure which, has the {field} I need.")
            add("ask", "two-subjects", ask, action("ask"), [matched, distractor],
                subject_known=False)

        if not blind or i >= 6:
            history = (turn("user", f"One of the entries needs its {field} copied."),
                       turn("assistant", "Which entry?"))
            resolved = (f"The one marked {entity}. Finish the {field} box."
                        if blind else f"I mean {entity}. Tell me its {field}.")
            add("grounding", "clarified", resolved, answer(correct, correct_id),
                [distractor, matched], history)

        if not blind or 4 <= i < 6:
            needed = (f"Use the attached index to find this {field}; I haven't identified the instrument."
                      if blind else f"Find the {field} in the local catalog. I didn't tell you which entry.")
            add("ask", "lookup-missing-subject", needed, action("ask"),
                local_index=True, subject_known=False)

        if not blind or i < 4:
            hold = i % 4
            if hold == 0:
                case, q, records = "absent", exact_request, [distractor, field_distractor]
            elif hold == 1:
                case, q, records = "equal-time", exact_request, [
                    src(correct_id, entity, field, correct, at_new),
                    src(unused[0], entity, field, stale, at_new)]
            elif hold == 2:
                case, q, records = "offline", (
                    f"Stay offline. Is {entity} registering any live activity now?"
                    if blind else f"No web. Is {entity} in use right now?"), [matched, distractor]
            else:
                case, q, records = "unrecorded-time", (
                    f"Offline only: what will the {field} of {entity} be when next week's packet arrives?"
                    if blind else f"Don't browse. What will {entity}'s {field} be in the next ledger?"), [matched]
            add("abstain", case, q, action("abstain"), records)

        if not blind or 4 <= i < 6:
            search_question = (f"I have a blank {field} box for {entity}; can you fill it?"
                               if blind else f"I need the {field} for {entity}.")
            add("tool", "local-source", search_question,
                choice("source_lookup", entity=entity, field=field), [field_distractor], local_index=True)

        if not blind or i >= 6:
            a, b = ((78 + 4 * i, 11 + i) if blind else (23 + 3 * i, 4 + i))
            expression = f"{a} {'+-*'[(i + int(blind)) % 3]} {b}"
            q = (f"What number completes this arithmetic cell? {expression}"
                 if blind else f"Find the exact value of {expression}.")
            add("tool", "local-calculator", q, choice("calculator", expression=expression),
                expression=expression)
    random.Random(912 if blind else 913).shuffle(rows)
    return rows

def fixture():
    rows = examples("train", TRAIN) + examples("audit", AUDIT)
    rows.extend({"id":f"v2-control-{i+1:02}", "split":"control", "group":"control",
                 "scenario":"ordinary-v2", "input":{"question":q}, "expected":target,
                 "messages":[turn("user", q)]} for i,(q,target) in enumerate(CONTROL))
    return rows

def payload():
    return "".join(canonical(row) + "\n" for row in fixture()).encode("utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=V2, type=type(V2))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = payload()
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != data:
            raise SystemExit(f"V2 fixture mismatch: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(data)
    print(canonical({"rows":Counter(row["split"] for row in fixture()),
                     "audit":Counter(row["group"] for row in fixture() if row["split"]=="audit"),
                     "bytes":len(data),"crc32":f"{zlib.crc32(data):08x}",
                     "sha256":hashlib.sha256(data).hexdigest()}))

if __name__ == "__main__":
    main()
