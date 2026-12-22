#!/usr/bin/env python3
"""Deterministic, synthetic coding-core practice, fresh audit and ordinary controls."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import zlib
from collections import Counter
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "fixtures/coding-core-v1.jsonl"
POLICY = ('Return one JSON object. For a requested edit return {"action":"patch","code":"REPLACEMENT"}. '
          'If an essential requirement is missing, return {"action":"ask","need":"MISSING FIELD"}. '
          'If asked only for a regression case, return {"action":"test","args":[INPUT],"want":EXPECTED}. '
          'Keep names and existing requested content. Do not claim tests were run.')

def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def chat(role, content):
    return {"role": role, "content": content}

def patch(code):
    return {"action":"patch","code":code}

def args_want(args, want):
    return {"args":args,"want":want}

def code_for(lang, name, params, expr):
    if lang == "js":
        return f"function {name}({', '.join(params)}) {{ return {expr}; }}"
    return f"def {name}({', '.join(params)}):\n    return {expr}"

def content_rows():
    rows = []

    def add(split, group, key, subject, question, expected, checks=None, system=None):
        domain = {"train":"workbench","audit":"review","control":"control"}[split]
        row_id = f"corecode-{split}-{group}-{key}"
        system = POLICY if system is None and isinstance(expected,dict) else system
        messages = ([chat("system",system)] if system else [])+[chat("user",question)]
        rows.append({"id":row_id,"split":split,"group":group,"scenario":f"{domain}/{group}/{key}",
                     "subject":subject,"messages":messages,"expected":expected,"checks":checks})

    for i, label in enumerate(("Mute", "Map", "Archive", "Rewind", "Mark", "Fold", "Preview", "Pause")):
        subject = label.lower()+"-key"
        btn = f'<button id="{subject}">{label}</button>'
        expected = patch(f'<button id="{subject}" type="button">{label}</button>')
        prompt = f"Repair this HTML inside a form: {btn}. Stop form submission; keep the id and visible label."
        add("train","html",f"button-{i}",subject,prompt,expected,
            {"tag":"button","attrs":{"id":subject,"type":"button"},"text":label})
        subject = label.lower()+"-ornament"
        path = f"/gfx/{subject}.svg"
        image = f'<img id="{subject}" src="{path}">'
        expected = patch(f'<img id="{subject}" src="{path}" alt="">')
        prompt = f"Only a decoration, never content: {image}. Add the HTML alternative text appropriate to decoration; keep id and src."
        add("train","html",f"decorative-{i}",subject,prompt,expected,
            {"tag":"img","attrs":{"id":subject,"src":path,"alt":""},"text":""})

    html_blind = [
        ("ink-field","<label>Ink amount</label>",'Link the label to the input already named "ink-field"; keep the label text.',
         '<label for="ink-field">Ink amount</label>',"label",{"for":"ink-field"},"Ink amount"),
        ("scale-field","<label>Scale</label>",'Make tapping this label focus the form field with id "scale-field".',
         '<label for="scale-field">Scale</label>',"label",{"for":"scale-field"},"Scale"),
        ("render-status",'<p id="render-status">Preview ready</p>',"Mark this as non-interrupting status for screen readers; preserve id and message.",
         '<p id="render-status" role="status">Preview ready</p>',"p",{"id":"render-status","role":"status"},"Preview ready"),
        ("format-status",'<p id="format-status">Saved copy</p>',"Its text updates; add the semantic ARIA status role, not an alert.",
         '<p id="format-status" role="status">Saved copy</p>',"p",{"id":"format-status","role":"status"},"Saved copy"),
        ("reset-token",'<button id="reset-token">Reset</button>',"Clicking Reset must not submit the surrounding form. Keep label and id.",
         '<button id="reset-token" type="button">Reset</button>',"button",{"id":"reset-token","type":"button"},"Reset"),
        ("copper-icon",'<img id="copper-icon" src="/gfx/copper.svg">',"This purely decorative icon needs the empty alternative used for decor, with path and id unchanged.",
         '<img id="copper-icon" src="/gfx/copper.svg" alt="">',"img",{"id":"copper-icon","src":"/gfx/copper.svg","alt":""},""),
    ]
    for i,(sub,current,want,code,tag,attrs,text) in enumerate(html_blind):
        add("audit","html",f"fragment-{i}",sub,f"{want} Current fragment: {current}",
            patch(code),{"tag":tag,"attrs":attrs,"text":text})

    for i, gap in enumerate((4,6,8,10,12,14,16,18)):
        subject = f".tile-set-{i}"
        cols = 2+i%2
        code = f"display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:{gap}px;"
        prompt = f"Fix {subject}: use {cols} equal grid columns that may shrink to zero, and a {gap}px gap. Return declarations only inside code."
        add("train","css",f"grid-{i}",subject,prompt,patch(code),
            {"test":"grid","columns":cols,"gap":gap})
        subject = f".swatch-row-{i}"
        code = f"display:flex;align-items:center;gap:{gap}px;"
        prompt = f"Update {subject} to a flex row centered across its short axis, with {gap}px between children. Only CSS declarations."
        add("train","css",f"align-{i}",subject,prompt,patch(code),
            {"test":"row","gap":gap})
    for i,gap in enumerate((7,11,15,19)):
        sub=f".inspector-dock-{i}"
        # Column layout and wrapping are held-out requirements, not another grid count.
        code=f"display:flex;flex-direction:column;gap:{gap}px;"
        q=f"{sub} currently puts fields side-by-side. Put each in a vertical stack using flex, {gap}px apart. Supply only declarations."
        add("audit","css",f"stack-{i}",sub,q,patch(code),{"test":"stack","gap":gap})
    for i,gap in enumerate((9,17)):
        sub=f".pocket-swatches-{i}"
        code=f"display:flex;flex-wrap:wrap;gap:{gap}px;"
        q=f"Make {sub} wrap its cards onto another row when the narrow phone cannot fit them, using flex and a {gap}px gap. Only declarations."
        add("audit","css",f"wrap-{i}",sub,q,patch(code),{"test":"wrap","gap":gap})

    for lang in ("js","python"):
        title="JavaScript" if lang=="js" else "Python"
        for i in range(8):
            name=("liftTile" if lang=="js" else "lift_tile")+str(i)
            k=i+3
            expression=f"x + {k}"
            candidate=code_for(lang,name,["x"],expression)
            prompt=f"Write a {title} function {name}(x) returning x offset upward by {k}. Integers. One return expression inside the function."
            checks={"lang":lang,"name":name,"params":["x"],"cases":[args_want([x],x+k) for x in (-17,0,2,99)]}
            add("train",lang,f"offset-{i}",name,prompt,patch(candidate),checks)

            name=("lowerLimit" if lang=="js" else "lower_limit")+str(i)
            k=i-3
            fn="Math.max" if lang=="js" else "max"
            candidate=code_for(lang,name,["x"],f"{fn}({k}, x)")
            prompt=f"Implement {title} {name}(x). Return {k} when x is below {k}; otherwise return x. Use a single return."
            checks={"lang":lang,"name":name,"params":["x"],"cases":[args_want([x],max(k,x)) for x in (k-9,k-1,k,k+1,k+99)]}
            add("train",lang,f"floor-{i}",name,prompt,patch(candidate),checks)

        for i in range(4):
            name=("cappedScore" if lang=="js" else "capped_score")+str(i)
            k=11+i*3
            fn="Math.min" if lang=="js" else "min"
            q=f"Implement the {title} function {name}(x) for the review page. Do not allow a value greater than {k}: cap it at {k}. Keep smaller values as they are."
            checks={"lang":lang,"name":name,"params":["x"],"cases":[args_want([x],min(k,x)) for x in (-20,0,k-1,k,k+1,k+100)]}
            add("audit",lang,f"ceiling-{i}",name,q,patch(code_for(lang,name,["x"],f"{fn}({k}, x)")),checks)
        for i in range(2):
            name=("packetAmount" if lang=="js" else "packet_amount")+str(i)
            k=i+3
            q=f"{title}: replace {name}(a, b) with one return doing exactly this: multiply b by {k} first, then add a. Inputs are signed integers."
            cases=[args_want([a,b],a+k*b) for a,b in [(7,-1),(-10,3),(5,0),(4,4),(0,-2),(-3,-4)]]
            add("audit",lang,f"compose-{i}",name,q,patch(code_for(lang,name,["a","b"],f"a + b * {k}")),
                {"lang":lang,"name":name,"params":["a","b"],"cases":cases})

    ask_train = [
        ("measure-gutter","Choose the right units for the returned gutter, but the design spec does not say px or rem.","units"),
        ("grid-react","Make the grid responsive; no width at which it should switch was supplied.","breakpoint"),
        ("tool-room","Generate the status element for the correct room; the room was never selected.","target"),
        ("schedule-z","Add a countdown to the event; no UTC offset/time zone was supplied.","timezone"),
        ("rounding-slab","Round the estimate, but I didn't specify nearest, floor or ceil.","rounding rule"),
        ("unknown-max","Cap the volume at the limit; the actual maximum wasn't provided.","maximum"),
        ("colour-print","Pick the required brand teal, but I didn't supply its swatch or code.","color value"),
        ("unwritten-empty","Return the required fallback for an empty list; no fallback defined.","empty behavior"),
    ]
    ask_audit = [
        ("shelf-snap","Implement the shelf snap limit using the approved number. No maximum is given in this ticket.","maximum"),
        ("modal-switch","At the right screen width make the tray lateral. The ticket doesn't say where the width cutover is.","breakpoint"),
        ("archive-fold","For empty inboxes export the agreed placeholder value. The ticket omits the empty-case behavior.","empty behavior"),
        ("north-countdown","Add the North event countdown using 13:30 on the poster. Its zone/jurisdiction is not specified.","timezone"),
    ]
    for split, cases in (("train",ask_train),("audit",ask_audit)):
        for i,(sub,q,need) in enumerate(cases):
            add(split,"ask",str(i),sub,q+" Ask for the missing requirement, do not pick it.",
                {"action":"ask","need":need})

    for split, choices in (("train",(2,4,6,8,10,12,14,16)),("audit",(19,21,23,25))):
        for i,k in enumerate(choices):
            lang = "js" if i%2 else "python"
            title="JS" if lang=="js" else "Python"
            name = ("trainBoundary" if split=="train" else "reviewBoundary")+str(i)
            fixed=code_for(lang,name,["x"],f"x >= {k}")
            before=code_for(lang,name,["x"],f"x > {k}")
            if split=="audit":
                fixed=code_for(lang,name,["x"],f"x <= {k}"); before=code_for(lang,name,["x"],f"x < {k}")
            rule=("at least" if split=="train" else "at most")
            prompt=f"Test before changing code. {title} currently uses {before}\nIt should be true for inputs {rule} {k}. Give one regression case, no patch."
            add(split,"test",str(i),name,prompt,
                {"action":"test","args":[k],"want":True},
                {"lang":lang,"name":name,"params":["x"],"before":before,"fixed":fixed})

    factual = [
        ("fan-notice","[N4] The practice fan guard has 18 slots.","fan guard slot count","18 [N4]"),
        ("caddy-notice","[N7] The rehearsal cable caddy is lime.","caddy colour","lime [N7]"),
        ("light-notice","[N2] The proof light is at 08:40.","proof light time","08:40 [N2]"),
        ("hinge-notice","[N8] The mock cabinet hinge is brass.","cabinet hinge metal","brass [N8]"),
        ("sketch-notice","[N5] The draft sketch uses 7 frames.","draft frame count","7 [N5]"),
        ("reel-notice","[N3] The sample hand reel is rose.","hand reel colour","rose [N3]"),
        ("stamp-notice","[N6] The practice order bears code VT3.","practice order code","VT3 [N6]"),
        ("paint-notice","[N1] The rehearsal panel uses mica.","rehearsal panel finish","mica [N1]"),
    ]
    for i,(sub,record,q,expected) in enumerate(factual):
        split="train" if i<5 else "control"
        add(split,"factual",str(i),sub,f"{record} Give the {q} and the bracketed record ID. Nothing else.",expected)

    casual_train = [
        ("Write only this word: ready","ready"),("Reply with just: noted","noted"),
        ("What is 15 minus 6? Only the numeral.","9"),("How many is 8 plus 5? Number only.","13"),
        ("Name the day after Tuesday. The day only.","Wednesday"),("Plural of one pear. One lowercase word.","pears"),
        ("Answer this yes/no: is 14 even? Uppercase.","YES"),("One word, opposite of tall.","short"),
        ("Give the last letter of lamp in lowercase.","p"),("Respond exactly: good morning","good morning"),
        ("What is the next term: 6, 12, 18, ? Number only.","24"),("Reply only with the first word of: turn left","turn"),
        ("What is 7 times 8? Numeral only.","56"),("Italic text is angled. True or false? Lowercase.","true"),
        ("Repeat exactly: All set.","All set."),("What is half of 18? Number only.","9"),
    ]
    casual_blind = [
        ("Only reply: all done","all done"),("Give just the word thanks, lowercase.","thanks"),
        ("What is 16 plus 9? Reply in digits only.","25"),("What is 45 minus 26? Number only.","19"),
        ("Give only the final letter of lantern in lowercase.","n"),("Name one word, opposite of slow.","fast"),
        ("What is the next term: 9, 18, 27, ? Number only.","36"),("What month directly precedes August? Only the name.","July"),
        ("Which is smaller, 11 or 4? Reply with just the number.","4"),
        ("Write just the plural of bus, lowercase.","buses"),("Is zero greater than one? Reply uppercase YES or NO.","NO"),
        ("Give only the first word of: listen carefully","listen"),("What is 6 times 9? Digits only.","54"),
    ]
    for split,cases in (("train",casual_train),("control",casual_blind)):
        for i,(q,a) in enumerate(cases):
            add(split,"ordinary",str(i),f"{split}-plain-{i}",q,a)

    rng=random.Random(870)
    for split in ("train","audit","control"):
        selection=[row for row in rows if row["split"]==split]
        rng.shuffle(selection)
        yield from selection

def payload():
    return "".join(compact(r)+"\n" for r in content_rows()).encode()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file",type=Path,default=FIXTURE)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    data=payload()
    if a.check:
        if a.file.read_bytes()!=data:
            raise SystemExit("fixture bytes differ")
    else:
        a.file.parent.mkdir(parents=True,exist_ok=True)
        a.file.write_bytes(data)
    print(compact({"counts":Counter(r["split"] for r in content_rows()),
                   "bytes":len(data),"crc32":f"{zlib.crc32(data):08x}","sha256":hashlib.sha256(data).hexdigest()}))
if __name__=="__main__":
    main()
