#!/usr/bin/env python3
"""Offline blinded, paired holdout for a single HAL 512px training-weight change."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import re
import secrets

from nanodiffuser_evidence import NATIVE, png_record

SUITE = Path(__file__).resolve().parent / "fixtures/hal-image-holdout-v1.json"
CAPTURE_SCHEMA = "hal-image-weight-captures/1"
REVIEW_SCHEMA = "hal-image-blind-review/1"
KEY_SCHEMA = "hal-image-blind-key/1"
ARMS = ("baseline", "candidate")
SIDES = ("left", "right")
RATINGS = {"pass", "fail", "unclear"}
REQUIRED_SETTINGS = {"family","parent_revision","runtime","device","backend","precision",
                     "tokenizer_sha256","decoder_sha256","scheduler","steps","cfg",
                     "stage","postprocess","cache_state"}
DIGEST = re.compile(r"[a-f0-9]{64}\Z")

def require(test, why):
    if not test:
        raise ValueError(why)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def object_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":")).encode("utf-8")

def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def valid_hash(value):
    return isinstance(value,str) and DIGEST.fullmatch(value) is not None

def read(path):
    def pairs(items):
        d={}
        for key,val in items:
            require(key not in d,f"Duplicate JSON field: {key}")
            d[key]=val
        return d
    return json.loads(path.read_bytes(),object_pairs_hook=pairs)

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")

def suite_rows():
    suite=read(SUITE)
    require(tuple(suite["resolution"])==NATIVE, "Blind suite changed native resolution")
    cases={row["id"]:row for row in suite["cases"]}
    require(len(cases)==len(suite["cases"]) and len(set(suite["seeds"]))==len(suite["seeds"]),
            "Repeated suite case or seed")
    rows={(ident,seed):case for ident,case in cases.items() for seed in suite["seeds"]}
    return suite, rows

def plan():
    suite, rows=suite_rows()
    settings={k:"" for k in sorted(REQUIRED_SETTINGS)}
    settings.update(steps=1,cfg=0,stage="native_512",postprocess="none",cache_state="warm")
    arms={arm:{"weights_sha256":"","settings":dict(settings)} for arm in ARMS}
    arms["candidate"].update(parent_weights_sha256="",training_receipt="",training_receipt_sha256="")
    return {"schema":CAPTURE_SCHEMA,"suite_sha256":file_hash(SUITE),"condition":"native_diffusion",
            "arms":arms,
            "captures":[{"case":case,"seed":seed,"arm":arm,"png":"","png_sha256":"",
                         "input_text":row["prompt"],"initial_latent_sha256":""}
                        for (case,seed),row in rows.items() for arm in ARMS]}

def local_file(parent, value, suffix, max_size):
    require(isinstance(value,str) and bool(value), f"A relative {suffix} path is required")
    relative=Path(value)
    path=(parent/relative).resolve(strict=True)
    require(not relative.is_absolute() and path.is_relative_to(parent) and path.is_file()
            and path.suffix.lower()==suffix, "Evidence paths must stay inside the manifest directory")
    require(path.stat().st_size<=max_size, "File exceeds local evidence size bound")
    return path

def validate(manifest, parent, fixture=False):
    suite, rows=suite_rows()
    need_kind="offline_fixture" if fixture else "native_diffusion"
    require(manifest.get("schema")==CAPTURE_SCHEMA and manifest.get("suite_sha256")==file_hash(SUITE)
            and manifest.get("condition")==need_kind,
            "Wrong holdout identity or capture kind. Fixtures require --fixture; use native raw PNGs.")
    arms=manifest["arms"]
    require(set(arms)==set(ARMS), "Provide exactly two named arms")
    base,new=(arms[arm] for arm in ARMS)
    settings=base["settings"]
    require(set(settings)==REQUIRED_SETTINGS and settings==new["settings"],
            "All runtime/decoder/precision/scheduler/device settings must match")
    require(type(settings["steps"]) is int and settings["steps"]==1
            and type(settings["cfg"]) in {int,float} and settings["cfg"]==0
            and settings["stage"]=="native_512" and settings["postprocess"]=="none",
            "Only raw, single-step, CFG-off 512px outputs fit this panel")
    basic=REQUIRED_SETTINGS-{"steps","cfg"}
    require(all(isinstance(settings[key],str) and settings[key].strip() for key in basic)
            and all(valid_hash(settings[key]) for key in ("decoder_sha256","tokenizer_sha256")),
            "Settings must name actual runtime and identities")
    require(valid_hash(base["weights_sha256"]) and valid_hash(new["weights_sha256"])
            and base["weights_sha256"]!=new["weights_sha256"]
            and new["parent_weights_sha256"]==base["weights_sha256"]
            and valid_hash(new["training_receipt_sha256"]),
            "Candidate must name a distinct weight fingerprint, matching parent and an actual training receipt fingerprint")
    receipt=local_file(parent,new["training_receipt"],".json",1024*1024)
    require(file_hash(receipt)==new["training_receipt_sha256"] and isinstance(read(receipt),dict),
            "The supplied training receipt does not match its fingerprint")
    indexed={}
    for entry in manifest["captures"]:
        key=(entry["case"],entry["seed"],entry["arm"])
        pair=key[:2]
        require(pair in rows and type(entry["seed"]) is int and key[2] in ARMS and key not in indexed,
                f"Unexpected or duplicate capture: {key}")
        require(entry["input_text"]==rows[pair]["prompt"] and valid_hash(entry["initial_latent_sha256"]),
                f"Effective prompt or initial latent not verifiable for {key}")
        if "latency_ms" in entry:
            value=entry["latency_ms"]
            require(type(value) in {int,float} and math.isfinite(value) and value>=0,
                    "Latency must be a nonnegative measured number")
        f=local_file(parent,entry["png"],".png",10*1024*1024)
        require(valid_hash(entry["png_sha256"]) and file_hash(f)==entry["png_sha256"],f"PNG hash changed: {key}")
        indexed[key]=(f,entry)
    require(set(indexed)=={(case,seed,arm) for case,seed in rows for arm in ARMS},
            "Supply every frozen pair; do not omit weak or failed cases.")
    for case,seed in rows:
        b,c=(indexed[(case,seed,arm)][1] for arm in ARMS)
        require(b["initial_latent_sha256"]==c["initial_latent_sha256"],
                f"Initial latent changed inside the pair: {case}/{seed}")
    return suite, rows, indexed

def board_markup(panel):
    esc=html.escape
    parts=[]
    for row in panel["pairs"]:
        tiles="".join(f'<figure><img alt="{side.title()} output" src="images/{row["images"][side]}">'
                      f'<figcaption>{side.title()}</figcaption></figure>' for side in SIDES)
        checks="".join(f'<li><b>{esc(label)}</b> {esc(text)}</li>' for label,text in row["checks"].items())
        parts.append(f'<section><h2>{esc(row["id"])}</h2><p>{esc(row["prompt"])}</p>'
                     f'<div class="pair">{tiles}</div><ul>{checks}</ul></section>')
    subtitle="SYNTHETIC FIXTURE: NOT MODEL INFERENCE" if panel["fixture"] else "Arms hidden until scores are recorded"
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>HAL image holdout</title><style>
body{background:#11141b;color:#edf1f7;font:16px/1.55 system-ui;margin:0 auto;max-width:970px;padding:20px}
section{margin:28px 0;padding:18px;border:1px solid #444d5e;border-radius:10px;background:#1b2029}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
figure{margin:0;text-align:center}img{width:100%;height:auto;display:block}h1,h2{line-height:1.2}
</style><h1>HAL · Blind native image panel</h1><p>''' + subtitle + '''</p>
<p>Open ratings-template.json. Mark every check pass, fail, or unclear. Optional visual preference:
left, right, or tie. Do not use image sharpness as a substitute for count, identity or exact text.</p>''' + "".join(parts)+"</html>"

def prepare(src, output, key, fixture=False, blind_key=None):
    from PIL import Image
    src=src.resolve(strict=True)
    output,key=output.resolve(),key.resolve()
    require(not key.is_relative_to(output) and not key.exists() and not output.exists(),
            "Use new output paths; keep the reveal key outside the shareable directory")
    manifest=read(src)
    suite, rows, indexed=validate(manifest,src.parent,fixture)
    # The nonce is private. A fixed value is only useful for deterministic fixture testing.
    nonce=blind_key if blind_key is not None else secrets.token_hex(16)
    panel_id=digest(object_json([suite["id"],file_hash(src),nonce]))[:18]
    ordered=sorted(rows,key=lambda pair:digest(object_json([nonce,"order",*pair])))
    output.mkdir(parents=True)
    (output/"images").mkdir()
    public={"panel_id":panel_id,"fixture":fixture,"pairs":[]}
    private={"schema":KEY_SCHEMA,"panel_id":panel_id,"fixture":fixture,"suite_sha256":file_hash(SUITE),
             "captures_sha256":file_hash(src),"arms":manifest["arms"],"pairs":{}}
    template={"schema":REVIEW_SCHEMA,"panel_id":panel_id,"reviewer":"","pairs":{}}
    for number,(case,seed) in enumerate(ordered,1):
        ident=f"P{number:02}"
        row=rows[(case,seed)]
        bit=int(digest(object_json([nonce,"side",case,seed]))[-1],16)&1
        arm_by_side=dict(zip(SIDES,tuple(reversed(ARMS)) if bit else ARMS))
        view={"id":ident,"prompt":row["prompt"],"checks":row["checks"],"images":{}}
        mapping={"case":case,"seed":seed,"arm_by_side":arm_by_side,"pixel_sha256":{},"checks":list(row["checks"])}
        grade={"left":dict.fromkeys(row["checks"]),"right":dict.fromkeys(row["checks"]),"preference":None}
        for side,arm in arm_by_side.items():
            path,capture=indexed[(case,seed,arm)]
            info,pixels=png_record(path)
            name=f"{ident}-{side}.png"
            # Preserve every RGB pixel and remove names/embedded generation metadata from reviewer copies.
            Image.frombytes("RGB",NATIVE,pixels).save(output/"images"/name,format="PNG")
            view["images"][side]=name
            mapping["pixel_sha256"][side]=info["pixel_sha256"]
            if "latency_ms" in capture:
                mapping.setdefault("latency_ms",{})[side]=capture["latency_ms"]
        public["pairs"].append(view)
        private["pairs"][ident]=mapping
        template["pairs"][ident]=grade
    write(output/"panel.json",public)
    (output/"board.html").write_text(board_markup(public),encoding="utf-8")
    write(output/"ratings-template.json",template)
    write(key,private)
    return {"panel_id":panel_id,"pairs":len(ordered),"fixture":fixture,"human_review":"not yet supplied",
            "metadata":"Seed, settings, weights and lineage are operator-recorded; PNG pixels and hashes are verified."}

def score(review_path,key_path):
    review,key=read(review_path),read(key_path)
    require(review["schema"]==REVIEW_SCHEMA and key["schema"]==KEY_SCHEMA
            and review["panel_id"]==key["panel_id"] and key["suite_sha256"]==file_hash(SUITE),
            "Wrong panel or holdout version")
    require(isinstance(review["reviewer"],str) and bool(review["reviewer"].strip()),
            "Record an independent reviewer code")
    require(set(review["pairs"])==set(key["pairs"]),"Complete all blind pairs before reveal")
    stats=defaultdict(lambda:{a:Counter({k:0 for k in sorted(RATINGS)}) for a in ARMS})
    prefs=Counter({"baseline":0,"candidate":0,"tie":0,"unrated":0})
    details={}
    identical_conflicts=[]
    for ident,mapping in key["pairs"].items():
        rating=review["pairs"][ident]
        require(set(rating)=={"left","right","preference"} and rating["preference"] in {"left","right","tie",None},
                f"{ident}: preference, if supplied, must be left, right, or tie")
        arm=mapping["arm_by_side"]
        preference=rating["preference"]
        prefs["unrated" if preference is None else "tie" if preference=="tie" else arm[preference]]+=1
        ratings={}
        for side in SIDES:
            checks=rating[side]
            require(isinstance(checks,dict) and set(checks)==set(mapping["checks"])
                    and all(isinstance(x,str) and x in RATINGS for x in checks.values()),
                    f"{ident}: score each listed check as pass, fail, or unclear")
            ratings[arm[side]]=checks
            for label,value in checks.items():
                stats[label][arm[side]][value]+=1
                stats["all"][arm[side]][value]+=1
        identical=mapping["pixel_sha256"]["left"]==mapping["pixel_sha256"]["right"]
        if identical and (rating["left"]!=rating["right"] or preference not in {"tie",None}):
            identical_conflicts.append(ident)
        details[ident]={"case":mapping["case"],"seed":mapping["seed"],"ratings":ratings,
                        "same_rgb":identical}
    deltas={label:pair["candidate"]["pass"]-pair["baseline"]["pass"] for label,pair in stats.items()}
    condition=not key["fixture"] and not identical_conflicts and deltas["all"]>0 and min(deltas.values())>=0
    return {"panel_id":key["panel_id"],"fixture":key["fixture"],"paired_cases":len(details),
            "review_sha256":file_hash(review_path),"human_ratings":stats,"pass_delta_by_check":deltas,
            "visual_preference":prefs,"identical_pixel_review_conflicts":identical_conflicts,"details":details,
            "worth_independent_followup":condition,
            "promotion_approved":False,
            "limitation":"One small human-reviewed paired suite. Verify a new blind set before any adoption; fixture results never measure a model."}

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="cmd",required=True)
    sub.add_parser("plan",help="Emit a frozen fill-in capture manifest; does not run a model")
    render=sub.add_parser("prepare",help="Validate captures and make a metadata-free blind panel")
    render.add_argument("captures",type=Path)
    render.add_argument("panel",type=Path)
    render.add_argument("key",type=Path)
    render.add_argument("--fixture",action="store_true")
    reveal=sub.add_parser("score",help="Match a complete human review with the separate reveal key")
    reveal.add_argument("ratings",type=Path)
    reveal.add_argument("key",type=Path)
    args=cli.parse_args()
    try:
        if args.cmd=="plan":
            report=plan()
        elif args.cmd=="prepare":
            report=prepare(args.captures,args.panel,args.key,fixture=args.fixture)
        else:
            report=score(args.ratings,args.key)
    except (TypeError,ValueError,KeyError,OSError) as error:
        cli.error(str(error))
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
