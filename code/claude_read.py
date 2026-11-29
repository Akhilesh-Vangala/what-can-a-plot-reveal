"""Frontier reader (Claude, Anthropic Message Batches API) on the same items and prompts as the open readers.

  python claude_read.py prepare <run_dir> <dataset.zip>          extract the item plots from the dataset release and
                                                                  rebuild the 2AFC pair images (img/, img_2afc/)
  python claude_read.py test    <run_dir> <items.json> [tag] [--n=20]   synchronous calls on a few items: parsing + cost
  python claude_read.py submit  <run_dir> <items.json> [tag]     one batch per items file -> <run_dir>/frontier/claude_batches.json
  python claude_read.py collect <run_dir>                        waits for the batches, writes
                                                                  <run_dir>/frontier/responses_<model>[_<tag>].jsonl
Answers sit in frontier/ so the confirmatory scorers (fixed before this reader was added) do not pick them up;
score_frontier.py scores them.

Prompts, answer format and parsing are taken verbatim from hpc/vlm_read.py (image first, then the text), so answers
are scored by the same code. Differences from the open readers, by necessity: Claude Opus 5.5 always reasons before
answering (effort "low", the smallest setting) and takes no temperature setting. The API key is read from the macOS
Keychain (service "visml-anthropic-key") or from ANTHROPIC_API_KEY; it is never printed or written to disk.
"""
import base64
import json
import os
import pathlib
import subprocess
import sys
import time
import zipfile

import anthropic
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).parent
SRC = (HERE.parent / "hpc" / "vlm_read.py").read_text()
NS = {"__name__": "prompts"}
exec("CAUSES = " + SRC.split("\nCAUSES = ")[1].split("MODEL_KW = ")[0], NS)  # prompt constants only
exec("import json, re\n" + "def parse" + SRC.split("def parse")[1].split("def items_from_file")[0], NS)
FIELDS = ", ".join(f'"{c}": <p>' for c in NS["CAUSES"])

MODEL = "claude-opus-5-5"
EFFORT = "low"
MAX_TOKENS = 4000  # reasoning counts toward max_tokens; answers are one short JSON object
PRICE = (4.00, 20.00)  # $ per million input / output tokens (batch: half)


def client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        key = subprocess.run(["security", "find-generic-password", "-a", "visml", "-s", "visml-anthropic-key", "-w"],
                             capture_output=True, text=True, check=True).stdout.strip()
    return anthropic.Anthropic(api_key=key)


def text_for(it):
    sp, W, D = it["spec"], NS["WHAT"], NS["DEFINITIONS"]
    return {"diagnosis": lambda: NS["DIAGNOSIS"].format(what=W[sp], definitions=D, fields=FIELDS),
            "binary": lambda: NS["BINARY"].format(what=W[sp], definitions=D),
            "2afc": lambda: NS["TWO_AFC"].format(what=W[sp], definitions=D)}[it["task"]]()


def params(run, it):
    data = base64.standard_b64encode((run / it["image"]).read_bytes()).decode()
    return dict(model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
                    {"type": "text", "text": text_for(it)}]}])


def record(it, msg, batch):
    text = "".join(b.text for b in msg.content if b.type == "text")
    rec = {k: v for k, v in it.items() if k not in ("image", "examples", "marks_text")}
    rec.update(model=MODEL, raw=text, parsed=NS["parse"](text) if text else None, stop_reason=msg.stop_reason,
               input_tokens=msg.usage.input_tokens, output_tokens=msg.usage.output_tokens,
               cost_usd=(msg.usage.input_tokens * PRICE[0] + msg.usage.output_tokens * PRICE[1]) / 1e6
               * (0.5 if batch else 1.0), date=time.strftime("%Y-%m-%d"))
    return rec


def out_path(run, tag):
    (run / "frontier").mkdir(exist_ok=True)
    return run / "frontier" / f"responses_{MODEL}{'_' + tag if tag else ''}.jsonl"


def prepare(run, zpath):
    """Item plots from the dataset release; 2AFC pairs drawn exactly as in review_prepare.items()."""
    need = set()
    for f in ("reader_items_core.json", "reader_items_binary.json"):
        if (run / f).exists():
            need |= {pathlib.Path(it["image"]).name for it in json.load(open(run / f))}
    pairs = json.load(open(run / "reader_items_2afc.json")) if (run / "reader_items_2afc.json").exists() else []
    for p in pairs:
        need |= {f"{p['failing_run']}_{p['spec']}.png", f"{p['healthy_run']}_{p['spec']}.png"}
    (run / "img").mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if pathlib.Path(n).name in need and not (run / "img" / pathlib.Path(n).name).exists():
                (run / "img" / pathlib.Path(n).name).write_bytes(z.read(n))
    missing = [n for n in need if not (run / "img" / n).exists()]
    print(f"{len(need) - len(missing)} of {len(need)} plots in img/" + (f"; missing e.g. {missing[:3]}" if missing else ""))
    (run / "img_2afc").mkdir(exist_ok=True)
    font = ImageFont.load_default(size=22)
    for p in pairs:
        left, right = (p["failing_run"], p["healthy_run"]) if p["failing_side"] == "A" else (p["healthy_run"], p["failing_run"])
        a, b = (Image.open(run / "img" / f"{r}_{p['spec']}.png").convert("RGB") for r in (left, right))
        W, H = a.width + b.width + 30, max(a.height, b.height) + 34
        c = Image.new("RGB", (W, H), "white")
        c.paste(a, (0, 34))
        c.paste(b, (a.width + 30, 34))
        d = ImageDraw.Draw(c)
        d.line([(a.width + 15, 34), (a.width + 15, H)], fill=(180, 180, 180), width=2)
        for x0, w, lab in ((0, a.width, "A"), (a.width + 30, b.width, "B")):
            d.text((x0 + w // 2, 17), lab, fill="black", font=font, anchor="mm", stroke_width=1, stroke_fill="black")
        c.save(run / p["image"])
    print(f"{len(pairs)} 2AFC pair images in img_2afc/")


def test(run, items_file, tag, n):
    items = json.load(open(run / items_file))
    step = max(1, len(items) // n)
    sample = items[::step][:n]
    cl, recs = client(), []
    for it in sample:
        recs.append(record(it, cl.messages.create(**params(run, it)), batch=False))
    with open(run / f"claude_test{'_' + tag if tag else ''}.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in recs)
    ok = sum(r["parsed"] is not None for r in recs)
    cost = sum(r["cost_usd"] for r in recs) / len(recs)
    print(f"{ok}/{len(recs)} parsed; mean in {sum(r['input_tokens'] for r in recs) / len(recs):.0f} / out "
          f"{sum(r['output_tokens'] for r in recs) / len(recs):.0f} tokens; ${cost:.4f} per item at full price, "
          f"${cost / 2 * len(items):.2f} for all {len(items)} items as a batch")
    for r in recs[:3]:
        print(" ", r["item_id"], "|", r["raw"][:160].replace("\n", " "))


def submit(run, items_file, tag):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    items = json.load(open(run / items_file))
    done = {json.loads(x)["item_id"] for x in open(out_path(run, tag))} if out_path(run, tag).exists() else set()
    todo = [it for it in items if it["item_id"] not in done]
    reqs = [Request(custom_id=it["item_id"], params=MessageCreateParamsNonStreaming(**params(run, it))) for it in todo]
    b = client().messages.batches.create(requests=reqs)
    log = run / "frontier" / "claude_batches.json"
    batches = json.load(open(log)) if log.exists() else []
    batches.append(dict(id=b.id, items=items_file, tag=tag, n=len(reqs), submitted=time.strftime("%Y-%m-%d %H:%M"),
                        collected=False))
    json.dump(batches, open(log, "w"), indent=1)
    print(f"submitted {b.id}: {len(reqs)} requests ({items_file})")


def collect(run):
    log = run / "frontier" / "claude_batches.json"
    batches, cl = json.load(open(log)), client()
    for bt in batches:
        if bt["collected"]:
            continue
        while (s := cl.messages.batches.retrieve(bt["id"])).processing_status != "ended":
            print(f"{bt['id']} ({bt['items']}): {s.request_counts.succeeded} done, {s.request_counts.processing} "
                  "processing", flush=True)
            time.sleep(60)
        items = {it["item_id"]: it for it in json.load(open(run / bt["items"]))}
        n_ok, errors, cost = 0, {}, 0.0
        with open(out_path(run, bt["tag"]), "a") as fh:
            for r in cl.messages.batches.results(bt["id"]):
                if r.result.type == "succeeded":
                    rec = record(items[r.custom_id], r.result.message, batch=True)
                    fh.write(json.dumps(rec) + "\n")
                    n_ok, cost = n_ok + 1, cost + rec["cost_usd"]
                else:
                    errors[r.result.type] = errors.get(r.result.type, 0) + 1
        bt.update(collected=True, succeeded=n_ok, errors=errors, cost_usd=round(cost, 2))
        json.dump(batches, open(log, "w"), indent=1)
        print(f"{bt['id']}: {n_ok} answers -> {out_path(run, bt['tag']).name}; errors {errors or 'none'}; ${cost:.2f}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a.lstrip("-").split("=") for a in sys.argv[1:] if a.startswith("--"))
    cmd, run = args[0], pathlib.Path(args[1])
    if cmd == "prepare":
        prepare(run, pathlib.Path(args[2]).expanduser())
    elif cmd == "test":
        test(run, args[2], args[3] if len(args) > 3 else "", int(opt.get("n", 20)))
    elif cmd == "submit":
        submit(run, args[2], args[3] if len(args) > 3 else "")
    elif cmd == "collect":
        collect(run)


if __name__ == "__main__":
    main()
