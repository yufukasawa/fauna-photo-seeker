"""FaunaPhotoSeeker PoC: テキスト -> 写真 のzero-shot検索 (BioCLIP 2)

使い方:
    python search.py "トビムシ" "D:\\Photos\\Test"
    python search.py "Womersleymeria" "D:\\Photos\\Test" --also springtail --also Collembola --also arthropod
    python search.py "sunset" "D:\\Photos\\Test" --model clip
"""
import argparse
import hashlib
import html
import sys
import time
import webbrowser
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

# --model で切り替え。比較用に通常のCLIP(BioCLIP 2の元になったLAION-2B版)も用意
MODELS = {
    "bioclip2": ("hf-hub:imageomics/bioclip-2", None),
    "bioclip": ("hf-hub:imageomics/bioclip", None),
    "clip": ("ViT-L-14", "laion2b_s32b_b82k"),
}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

# BioCLIPのテキスト側は英語/学名中心。日本語はそのままでは通じない可能性が高いので、
# 簡易的な日本語->英語の辞書を置く。足りない語はここに追加してください。
JA_ALIASES = {
    "トビムシ": "springtail",
    "イボトビムシ": "Neanuridae",
    "コムカデ": "Symphyla",
    "昆虫": "insect",
    "鳥": "bird",
    "キノコ": "mushroom",
    "夕焼け": "sunset",
    "森": "forest",
    "川": "river",
    "滝": "waterfall",
}

TEMPLATES = ["a photo of {}.", "{}"]  # 複数の言い回しの平均を検索側ベクトルにする


# ---------- モデル ----------
def load_model(key, device):
    import open_clip

    name, pretrained = MODELS[key]
    if pretrained:
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(name)
    tokenizer = open_clip.get_tokenizer(name)
    return model.to(device).eval(), preprocess, tokenizer


def encode_text(query, model, tokenizer, device):
    tok = tokenizer([t.format(query) for t in TEMPLATES]).to(device)
    with torch.no_grad():
        f = model.encode_text(tok)
    f = F.normalize(f.float(), dim=-1).mean(0)
    return F.normalize(f, dim=0).cpu().numpy()


# ---------- 画像の埋め込み(embedding) ----------
class ImgDS(torch.utils.data.Dataset):
    def __init__(self, paths, preprocess):
        self.paths, self.preprocess = paths, preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            with Image.open(self.paths[i]) as im:
                if im.format == "JPEG":
                    im.draft("RGB", (512, 512))  # 大きなJPEGを高速に縮小読み込み
                im = ImageOps.exif_transpose(im).convert("RGB")
                return self.preprocess(im), i
        except Exception as e:
            print(f"  [skip] {self.paths[i]}: {e}", file=sys.stderr)
            return None


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def load_cache(file):
    if not file.exists():
        return {}
    d = np.load(file)
    return {str(p): (int(s[0]), int(s[1]), e) for p, s, e in zip(d["paths"], d["stamps"], d["embs"])}


def save_cache(file, cache):
    if not cache:
        return
    paths = list(cache)
    np.savez(
        file,
        paths=np.array(paths),
        stamps=np.array([[cache[p][0], cache[p][1]] for p in paths], dtype=np.int64),
        embs=np.stack([cache[p][2] for p in paths]).astype(np.float32),
    )


def embed_folder(folder, key, model, preprocess, device, batch_size, workers, cache_dir):
    cache_file = cache_dir / f"embeddings_{key}.npz"
    cache = load_cache(cache_file)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    print(f"画像 {len(files)} 枚を検出 (キャッシュ済み {sum(str(p) in cache for p in files)} 枚)")

    todo, stamps = [], []
    for p in files:
        st = p.stat()
        stamp = (st.st_mtime_ns, st.st_size)
        c = cache.get(str(p))
        if c is None or (c[0], c[1]) != stamp:
            todo.append(str(p))
            stamps.append(stamp)

    if todo:
        print(f"{len(todo)} 枚をembedding中...(初回のみ。2回目以降はキャッシュを使用)")
        dl = torch.utils.data.DataLoader(
            ImgDS(todo, preprocess), batch_size=batch_size, num_workers=workers, collate_fn=collate
        )
        t0, done = time.time(), 0
        try:
            for batch in dl:
                done += batch_size
                if batch is None:
                    continue
                xs, idx = batch
                with torch.no_grad(), torch.autocast(device_type=device, enabled=(device == "cuda")):
                    f = model.encode_image(xs.to(device))
                f = F.normalize(f.float(), dim=-1).cpu().numpy()
                for i, e in zip(idx, f):
                    cache[todo[i]] = (stamps[i][0], stamps[i][1], e)
                n = min(done, len(todo))
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(todo)}  ({rate:.1f} 枚/秒)", end="\r")
        finally:  # Ctrl+Cで止めても、ここまでの分は保存
            save_cache(cache_file, cache)
        print()

    paths = [str(p) for p in files if str(p) in cache]
    embs = np.stack([cache[p][2] for p in paths])
    return paths, embs


# ---------- 結果表示 ----------
def make_thumb(src, thumbs_dir):
    name = hashlib.md5(src.encode("utf-8")).hexdigest() + ".jpg"
    dst = thumbs_dir / name
    if not dst.exists():
        try:
            with Image.open(src) as im:
                if im.format == "JPEG":
                    im.draft("RGB", (512, 512))
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((320, 320))
                im.save(dst, "JPEG", quality=80)
        except Exception:
            return None
    return f"thumbs/{name}"


def write_html(out_file, thumbs_dir, sections, key):
    css = (
        "body{font-family:sans-serif;margin:16px}h2{margin-top:32px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px}"
        ".div{grid-column:1/-1;background:#345;color:#fff;padding:4px 8px;font-size:13px}"
        ".c{font-size:11px;word-break:break-all}.c img{width:100%;aspect-ratio:1;object-fit:cover}"
    )
    parts = [f"<html><head><meta charset='utf-8'><title>FaunaPhotoSeeker</title><style>{css}</style></head><body>"]
    parts.append(f"<h1>Model: {html.escape(key)}</h1>")
    for label, ranked in sections:
        parts.append(f"<h2>{html.escape(label)}</h2><div class='grid'>")
        marks = {0: "Top 1-10", 10: "Top 11-20", 20: "Top 21-50", 50: "Top 51-100"}
        for r, (path, score) in enumerate(ranked):
            if r in marks:
                parts.append(f"<div class='div'>{marks[r]}</div>")
            th = make_thumb(path, thumbs_dir)
            img = f"<img src='{th}' loading='lazy'>" if th else "(no thumb)"
            uri = Path(path).as_uri()
            parts.append(
                f"<div class='c'><a href='{uri}' target='_blank'>{img}</a>"
                f"#{r + 1} sim={score:.3f}</div>"
                # 以下パスをHTML上に出力するもの
                #f"#{r + 1} sim={score:.3f}<br>{html.escape(path)}</div>"
            )
        parts.append("</div>")
    parts.append("</body></html>")
    out_file.write_text("\n".join(parts), encoding="utf-8")


# ---------- メイン ----------
def main():
    sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="BioCLIP 2 zero-shot photo search PoC")
    ap.add_argument("query", help="Search term (例: トビムシ / Collembola)")
    ap.add_argument("folder", help="写真フォルダ (再帰的に検索)")
    ap.add_argument("--also", action="append", default=[], help="比較したい別のSearch term (複数指定可)")
    ap.add_argument("--top", type=int, default=100, help="HTMLに載せる上位件数")
    ap.add_argument("--print", dest="n_print", type=int, default=20, help="コンソールに出す上位件数")
    ap.add_argument("--model", choices=list(MODELS), default="bioclip2")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-open", action="store_true", help="HTMLをブラウザで自動で開かない")
    args = ap.parse_args()

    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        sys.exit(f"フォルダが見つかりません: {folder}")
    out_dir = Path(args.out)
    thumbs_dir = out_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("cache")
    cache_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  model={args.model}")
    model, preprocess, tokenizer = load_model(args.model, device)

    paths, embs = embed_folder(
        folder, args.model, model, preprocess, device, args.batch_size, args.workers, cache_dir
    )
    if not paths:
        sys.exit("対象画像がありません")

    sections = []
    for q in [args.query] + args.also:
        en = JA_ALIASES.get(q, q)
        if en.isascii():
            label = q if en == q else f"{q}  ->  {en}"
        else:
            label = q
            print(f"[注意] '{q}' は辞書にない日本語です。BioCLIPのテキスト側は英語中心なので精度が出ない可能性があります。")
        sims = embs @ encode_text(en, model, tokenizer, device)
        order = np.argsort(-sims)[: args.top]
        ranked = [(paths[i], float(sims[i])) for i in order]
        sections.append((f"Search term: {label}", ranked))

        print(f"\n=== Search term: {label} ===")
        for r, (p, s) in enumerate(ranked[: args.n_print], 1):
            print(f"{r:3d}. {p}   similarity={s:.3f}")

    out_file = out_dir / f"search_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}.html"
    write_html(out_file, thumbs_dir, sections, args.model)
    print(f"\nHTML: {out_file.resolve()}")
    if not args.no_open:
        webbrowser.open(out_file.resolve().as_uri())


if __name__ == "__main__":
    main()
