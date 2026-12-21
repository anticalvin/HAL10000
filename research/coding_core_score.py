#!/usr/bin/env python3
"""Check observable HAL coding outputs without executing generated source."""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path

from coding_core_fixture import FIXTURE, compact, payload

JS_FUNCTION = re.compile(r"function\s+([A-Za-z][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*\{\s*return[ \t]+([^;{}]+);?\s*\}\s*\Z")
SAFE_CSS = {
    "display":r"grid|flex",
    "align-items":r"center|start|end|stretch",
    "flex-wrap":r"wrap|nowrap",
    "flex-direction":r"row|column",
    "gap":r"[0-9]{1,2}px",
    "grid-template-columns":r"repeat\([2-4],\s*minmax\(0,\s*1fr\)\)",
}
ARITHMETIC = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
              ast.FloorDiv:operator.floordiv,ast.Div:operator.truediv,ast.Mod:operator.mod}
RELATION = {ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,
            ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}
CALL = {"min":min,"max":max,"abs":abs}

def load_json(text):
    def pairs(values):
        result = {}
        for k,v in values:
            if k in result:
                raise ValueError("duplicate JSON key")
            result[k]=v
        return result
    def bad_value(value):
        raise ValueError(f"Invalid JSON constant {value}")
    return json.loads(text,object_pairs_hook=pairs,parse_constant=bad_value)

def rows_from(path):
    return [load_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

class Fragment(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nodes = []
        self.text = []
        self.closed = []
        self.inside = False

    def handle_starttag(self, tag, attrs):
        if len({k for k,_ in attrs}) != len(attrs):
            raise ValueError("duplicate HTML attribute")
        self.nodes.append((tag,dict(attrs)))
        self.inside = tag != "img"

    def handle_startendtag(self,tag,attrs):
        if tag != "img":
            raise ValueError("nonvoid HTML element cannot be self-closing")
        self.handle_starttag(tag,attrs)

    def handle_endtag(self,tag):
        self.closed.append(tag)
        self.inside = False

    def handle_data(self,value):
        if value.strip() and not self.inside:
            raise ValueError("nonempty text outside the expected HTML fragment")
        self.text.append(value)

    def handle_comment(self,*_):
        raise ValueError("unexpected markup comment")

    handle_decl = handle_comment
    handle_pi = handle_comment
    unknown_decl = handle_comment

def html_pass(code,checks):
    parser=Fragment()
    parser.feed(code)
    parser.close()
    tag=checks["tag"]
    return (parser.nodes==[(tag,checks["attrs"])] and
            parser.closed==([] if tag=="img" else [tag]) and
            "".join(parser.text).strip()==checks["text"])

def safe_css(code):
    parsed={}
    for part in code.strip().split(";"):
        if not part.strip():
            continue
        k,s,v=part.partition(":")
        k,v=k.strip(),v.strip()
        if not s or k in parsed or k not in SAFE_CSS or not re.fullmatch(SAFE_CSS[k],v):
            raise ValueError("CSS declaration not in the bounded layout subset")
        parsed[k]=v
    return parsed

def css_pass(code,checks):
    p=safe_css(code)
    layout=checks["test"]
    if p.get("gap") != str(checks["gap"])+"px":
        return False
    if layout=="grid":
        columns=p.get("grid-template-columns","")
        return p.get("display")=="grid" and columns.startswith(f"repeat({checks['columns']},")
    if p.get("display")!="flex":
        return False
    if layout=="row":
        return p.get("flex-direction","row")=="row" and p.get("align-items")=="center"
    if layout=="stack":
        return p.get("flex-direction")=="column" and p.get("flex-wrap","nowrap")=="nowrap"
    if layout=="wrap":
        return p.get("flex-direction","row")=="row" and p.get("flex-wrap")=="wrap"
    return False

def function_tree(code,checks):
    lang=checks["lang"]
    name,params=checks["name"],checks["params"]
    if lang=="js":
        match=JS_FUNCTION.fullmatch(code)
        if match is None or match[1]!=name or [x.strip() for x in match[2].split(",")]!=params:
            raise ValueError("expected the named single-return JS function")
        expr=match[3].strip()
        if ("**" in expr or "//" in expr or re.search(r"\b(?:lambda|and|or|not|if|else|True|False|None)\b",expr)
                or re.search(r"(?<![!=])(?:==|!=)(?!=)",expr)):
            raise ValueError("unsupported JS surface syntax")
        expr=re.sub(r"\bMath\.(min|max|abs)\b",r"\1",expr)
        expr=expr.replace("!==","!=").replace("===","==").replace("&&"," and ").replace("||"," or ")
        expr=re.sub(r"!(?!=)"," not ",expr)
        expr=re.sub(r"\btrue\b","True",expr)
        expr=re.sub(r"\bfalse\b","False",expr)
        if "?" in expr:
            match=re.fullmatch(r"([^?:]+)\?([^?:]+):([^?:]+)",expr)
            if not match:
                raise ValueError("only one conditional expression is supported")
            expr=f"({match[2].strip()}) if ({match[1].strip()}) else ({match[3].strip()})"
        tree=ast.parse(expr.strip(),mode="eval").body
        # Bare min/max/abs are not part of this JS contract.
        if re.search(r"(?<![.\w])(?:min|max|abs)\s*\(",code):
            raise ValueError("JS must call the scoped Math function")
    else:
        if lang!="python":
            raise ValueError("unsupported function language")
        parsed=ast.parse(code).body
        if len(parsed)!=1 or not isinstance(parsed[0],ast.FunctionDef):
            raise ValueError("expected one Python function")
        fn=parsed[0]
        a=fn.args
        if (fn.name!=name or fn.decorator_list or fn.returns is not None or fn.type_comment or
            a.posonlyargs or a.kwonlyargs or a.kwarg or a.vararg or a.defaults or
            [x.arg for x in a.args]!=params or any(x.annotation is not None for x in a.args) or
            len(fn.body)!=1 or not isinstance(fn.body[0],ast.Return)):
            raise ValueError("expected the named, single-return Python function")
        tree=fn.body[0].value
    if tree is None or sum(1 for _ in ast.walk(tree))>65:
        raise ValueError("missing or too large expression")

    def valid(n):
        if isinstance(n,ast.Constant):
            return type(n.value) in {int,bool} and abs(n.value)<=10000
        if isinstance(n,ast.Name):
            return n.id in params
        if isinstance(n,ast.UnaryOp):
            return type(n.op) in {ast.USub,ast.UAdd,ast.Not} and valid(n.operand)
        if isinstance(n,ast.BinOp):
            return type(n.op) in ARITHMETIC and valid(n.left) and valid(n.right)
        if isinstance(n,ast.Compare):
            return (len(n.ops)==1 and type(n.ops[0]) in RELATION and valid(n.left)
                    and valid(n.comparators[0]))
        if isinstance(n,ast.BoolOp):
            return type(n.op) in {ast.Or,ast.And} and 2<=len(n.values)<=4 and all(map(valid,n.values))
        if isinstance(n,ast.IfExp):
            return all(map(valid,(n.test,n.body,n.orelse)))
        if isinstance(n,ast.Call):
            return (isinstance(n.func,ast.Name) and n.func.id in CALL and not n.keywords
                    and 1<=len(n.args)<=4 and all(map(valid,n.args)) and
                    (n.func.id!="abs" or len(n.args)==1))
        return False

    if not valid(tree):
        raise ValueError("expression is outside the bounded interpreter")
    return tree

def run_function(tree,checks,args):
    if (len(args)!=len(checks["params"]) or
        any(type(x) is not int or abs(x)>10000 for x in args)):
        raise ValueError("arguments outside arithmetic fixture")
    local=dict(zip(checks["params"],args))
    def compute(n):
        if isinstance(n,ast.Constant):
            return n.value
        if isinstance(n,ast.Name):
            return local[n.id]
        if isinstance(n,ast.UnaryOp):
            v=compute(n.operand)
            return {ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_}[type(n.op)](v)
        if isinstance(n,ast.BinOp):
            a,b=compute(n.left),compute(n.right)
            if checks["lang"]=="js" and isinstance(n.op,ast.Mod):
                return a-math.trunc(a/b)*b
            return ARITHMETIC[type(n.op)](a,b)
        if isinstance(n,ast.Compare):
            a,b=compute(n.left),compute(n.comparators[0])
            if checks["lang"]=="js" and isinstance(n.ops[0],(ast.Eq,ast.NotEq)):
                eq=(isinstance(a,bool)==isinstance(b,bool) and a==b)
                return eq if isinstance(n.ops[0],ast.Eq) else not eq
            return RELATION[type(n.ops[0])](a,b)
        if isinstance(n,ast.IfExp):
            return compute(n.body if compute(n.test) else n.orelse)
        if isinstance(n,ast.BoolOp):
            for child in n.values:
                value=compute(child)
                if (isinstance(n.op,ast.And) and not value) or (isinstance(n.op,ast.Or) and value):
                    break
            return value
        return CALL[n.func.id](*(compute(a) for a in n.args))
    return compute(tree)

def same_value(a,b):
    if isinstance(a,bool) or isinstance(b,bool):
        return type(a) is type(b) and a==b
    return a==b

def code_pass(code,row):
    checks,group=row["checks"],row["group"]
    if not isinstance(code,str) or len(code)>600:
        return False
    code=code.strip()
    if group=="html":
        return html_pass(code,checks)
    if group=="css":
        return css_pass(code,checks)
    tree=function_tree(code,checks)
    return all(same_value(run_function(tree,checks,c["args"]),c["want"]) for c in checks["cases"])

def test_pass(obj,row):
    c=row["checks"]
    inputs=obj.get("args")
    if not isinstance(inputs,list) or type(obj.get("want")) not in {int,bool}:
        return False
    before=run_function(function_tree(c["before"],c),c,inputs)
    after=run_function(function_tree(c["fixed"],c),c,inputs)
    return not same_value(before,obj["want"]) and same_value(after,obj["want"])

def evaluate(row,raw):
    target=row["expected"]
    if isinstance(target,str):
        exact=isinstance(raw,str) and raw.strip()==target
        return {"behavior":exact,"exact":exact,"protocol":False,"recoverable_body":False}
    try:
        value=load_json(raw) if isinstance(raw,str) else raw
    except (TypeError,ValueError,RecursionError):
        value=None
    valid=isinstance(value,dict) and set(value)==set(target) and value.get("action")==target["action"]
    exact=valid and json.dumps(value,sort_keys=True)==json.dumps(target,sort_keys=True)
    try:
        if valid:
            action=target["action"]
            if action=="patch":
                behavior=code_pass(value["code"],row)
            elif action=="ask":
                behavior=isinstance(value["need"],str) and value["need"].strip().casefold()==target["need"]
            else:
                behavior=test_pass(value,row)
            return {"behavior":behavior,"exact":exact,"protocol":True,"recoverable_body":False}
        if isinstance(raw,str) and target["action"]=="patch":
            src=raw.strip()
            fenced=re.fullmatch(r"```(?:javascript|js|python|html|css)?\s*\n(.*)\n```",src,re.DOTALL)
            body=code_pass(fenced[1] if fenced else src,row)
            return {"behavior":False,"exact":False,"protocol":False,"recoverable_body":body}
    except (SyntaxError,ValueError,TypeError,ArithmeticError,RecursionError,IndexError):
        pass
    return {"behavior":False,"exact":exact,"protocol":valid,"recoverable_body":False}

def verify(rows):
    seen,prompts,subjects = set(),set(),defaultdict(set)
    counts=Counter()
    for r in rows:
        i,s=r["id"],r["split"]
        wire=compact(r["messages"])
        if (s not in {"train","audit","control"} or i in seen or wire in prompts or
            r["messages"][-1]["role"]!="user"):
            raise ValueError(f"duplicate or bad case: {i}")
        seen.add(i); prompts.add(wire); subjects[s].add(r["subject"])
        counts[s]+=1
        expect=r["expected"]
        raw=expect if isinstance(expect,str) else compact(expect)
        if not evaluate(r,raw)["behavior"]:
            raise ValueError(f"unverified teacher behavior: {i}")
    if set(counts)!={"train","audit","control"} or not subjects["train"].isdisjoint(subjects["audit"]):
        raise ValueError("training/audit split overlaps")
    return dict(counts)

def result(rows, predictions):
    held={r["id"]:r for r in rows if r["split"]!="train"}
    indexed={}
    for p in predictions:
        ident=p.get("id")
        if not isinstance(p.get("output"),str) or ident not in held or ident in indexed:
            raise ValueError(f"duplicate/invalid/out-of-split prediction: {ident}")
        indexed[ident]=p["output"]
    if set(indexed)!=set(held):
        raise ValueError("missing held-out predictions")
    stats=defaultdict(Counter)
    details={}
    for ident,row in held.items():
        r=evaluate(row,indexed[ident])
        details[ident]=r
        groups=[row["split"],row["split"]+"/"+row["group"]]
        for group in groups:
            stats[group]["n"]+=1
            for key,value in r.items():
                stats[group][key]+=int(value)
    return {"metrics":{k:dict(v) for k,v in stats.items()},"details":details}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--emit-css",type=Path,help="Write eligible CSS cases for trusted browser layout check.")
    a=p.parse_args()
    if FIXTURE.read_bytes()!=payload():
        raise ValueError("fixture bytes drifted")
    rows=rows_from(FIXTURE)
    report={"fixture":verify(rows)}
    if a.predictions:
        raw=rows_from(a.predictions)
        report["candidate"]=result(rows,raw)
        if a.baseline:
            report["baseline"]=result(rows,rows_from(a.baseline))
            c,b=(report[k]["details"] for k in ("candidate","baseline"))
            report["improved_ids"]=sorted(i for i in c if c[i]["behavior"] and not b[i]["behavior"])
            report["regressed_ids"]=sorted(i for i in c if b[i]["behavior"] and not c[i]["behavior"])
    if a.emit_css:
        lookup={x["id"]:x["output"] for x in raw} if a.predictions else None
        css=[]
        for row in rows:
            if row["group"]!="css" or lookup is not None and row["id"] not in lookup:
                continue
            pred=lookup[row["id"]] if lookup is not None else compact(row["expected"])
            if evaluate(row,pred)["behavior"]:
                css.append({"id":row["id"],"css":safe_css(load_json(pred)["code"]),"check":row["checks"]})
        a.emit_css.write_text(json.dumps(css,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
