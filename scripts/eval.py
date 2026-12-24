"""Run golden-set evaluation: python -m scripts.eval path/to/Sound.pdf"""
import json
import sys
import numpy as np
from app import chunker, extract, images, llm, rag

if len(sys.argv) < 2:
    print("Usage: python -m scripts.eval path/to/Sound.pdf")
    sys.exit(1)

pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)
vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)

items = images.load_images()
iv = images.build_image_index(items)

ok_ans = ok_img = 0
with open("tests/golden.json", encoding="utf-8") as f:
    gold = json.load(f)

print(f"{'question':55} top  grounded image   status")
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
    iid = img["id"] if img else None
    a_ok = (not r["grounded"]) if g.get("expect_refusal") else r["grounded"]
    i_ok = iid == g["expect_image"]
    ok_ans += a_ok
    ok_img += i_ok
    print(
        f"{g['q'][:54]:55} {r['top_score']:.2f} {str(r['grounded']):8} {str(iid):7} "
        f"{'OK' if a_ok and i_ok else 'CHECK'}"
    )
print(f"answer-gating {ok_ans}/{len(gold)} | image {ok_img}/{len(gold)}")
