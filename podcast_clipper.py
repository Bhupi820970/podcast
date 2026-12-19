#!/usr/bin/env python3
"""podcast_clipper.py — long podcast video -> best vertical clips (1080x1920).

Flow: fetch (direct link / RSS mp3 / yt-dlp) -> faster-whisper transcription
(word timings) -> segment pick (Gemini if GEMINI_API_KEY is set, else heuristic)
-> ffmpeg render: blur-fit background (never crops the picture), karaoke
word-by-word captions, hook title on top.

Usage:
  python3 podcast_clipper.py episode.mp4 --top 3
  python3 podcast_clipper.py https://feed.example.com/ep42.mp3 --top 3
  python3 podcast_clipper.py "https://youtube.com/watch?v=..." --top 3

Env:
  GEMINI_API_KEY  optional — enables LLM segment picking
  GEMINI_MODEL    optional — default gemini-2.5-flash
  COOKIES_TXT     optional — path to cookies.txt for yt-dlp on hosted runners
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

HOOK_WORDS = {
    "secret", "secrets", "never", "always", "biggest", "mistake", "mistakes",
    "crazy", "insane", "actually", "truth", "nobody", "everyone", "first",
    "best", "worst", "love", "hate", "fear", "money", "million", "billion",
    "free", "why", "how", "what", "amazing", "shocking", "stop", "warning",
    "learn", "story", "happened", "realize", "realized", "change", "changed",
}
NUMBER_RE = re.compile(r"\b\d[\d,.]*\b|\b(one|two|three|five|ten|hundred|thousand)\b", re.I)
MEDIA_EXT = (".mp3", ".m4a", ".mp4", ".mkv", ".webm", ".mov", ".wav", ".aac", ".opus")


# ---------------------------------------------------------------- fetch

def _is_media_url(url):
    """Sniff the Content-Type header: RSS enclosures often hide behind
    extension-less URLs like '.../ccdn.php?filename=...mp3'."""
    try:
        r = subprocess.run(["curl", "-sIL", "--max-time", "20", "-A",
                            "podcast-clipper/1.0", url],
                           capture_output=True, text=True, timeout=25)
        headers = r.stdout.lower()
        return re.search(r"content-type:\s*(audio|video)/", headers) is not None
    except Exception:
        return False


def fetch_source(url_or_path, workdir="downloads"):
    """Return a local file path, downloading if the input is a URL."""
    p = Path(url_or_path)
    if not url_or_path.startswith("http"):
        if not p.exists():
            sys.exit(f"F:input missing")
        return str(p)
    outdir = Path(workdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = urlsplit(url_or_path).path.rstrip("/").split("/")[-1]
    # direct media link (podcast RSS episodes usually are these)
    if name.lower().endswith(MEDIA_EXT) or _is_media_url(url_or_path):
        if not name.lower().endswith(MEDIA_EXT):
            name = re.sub(r"[^A-Za-z0-9._-]", "_",
                          (urlsplit(url_or_path).query or "episode")[-40:]) + ".media"
        dest = outdir / re.sub(r"[^A-Za-z0-9._-]", "_", name)
        print(f"D:direct -> {dest.name}", file=sys.stderr)
        subprocess.run(["curl", "-fSL", "--retry", "3", "-A",
                        "podcast-clipper/1.0", "-o", str(dest), url_or_path],
                       check=True)
        if not dest.exists() or dest.stat().st_size < 10240:
            sys.exit("F:download empty")
        # validate: the server must have sent real media, not an html error page
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "format=duration", "-of", "csv=p=0", str(dest)],
                           capture_output=True, text=True)
        if not r.stdout.strip():
            sys.exit("F:downloaded file is not valid media")
        return str(dest)
    # anything else goes through yt-dlp (YT etc.); cookies may be required on
    # hosted runners where the platform blocks datacenter IPs
    print("D:ytdlp", file=sys.stderr)
    cmd = [sys.executable, "-m", "yt_dlp", "-f",
           "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
           "-o", str(outdir / "src.%(ext)s")]
    if os.environ.get("COOKIES_TXT"):
        cmd += ["--cookies", os.environ["COOKIES_TXT"]]
    cmd.append(url_or_path)
    r = subprocess.run(cmd)
    if r.returncode != 0 or not list(outdir.glob("src.*")):
        sys.exit("F:fetch blocked (platform bot-wall). Use an RSS/direct media link, or COOKIES_TXT.")
    return str(sorted(outdir.glob("src.*"))[0])


def has_video(src):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v",
                        "-show_entries", "stream=codec_type", "-of", "csv=p=0", src],
                       capture_output=True, text=True)
    return "video" in (r.stdout or "")


# ---------------------------------------------------------------- transcribe

def transcribe(audio_path, model_size="base"):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, info = model.transcribe(audio_path, word_timestamps=True, vad_filter=True)
    words = []
    for seg in segs:
        for w in seg.words or []:
            words.append({"t0": w.start, "t1": w.end, "w": w.word.strip()})
    return words, info.language


# ---------------------------------------------------------------- segment picking

def build_candidates(words, min_len=18.0, max_len=42.0):
    """Windows that start and end at sentence-ish boundaries."""
    cands = []
    starts = [i for i, w in enumerate(words)
              if i == 0 or words[i - 1]["w"].endswith((".", "!", "?"))]
    for si in starts:
        w0 = words[si]
        best_end = None
        for j in range(si + 1, len(words)):
            wj = words[j]
            dur = wj["t1"] - w0["t0"]
            if dur > max_len:
                break
            if dur >= min_len and wj["w"].endswith((".", "!", "?")):
                best_end = j  # keep last sentence boundary within window
        if best_end is not None:
            cands.append((si, best_end))
    return cands


def heuristic_score(words, lo, hi):
    ws = words[lo:hi + 1]
    text = " ".join(w["w"] for w in ws)
    s = 0.0
    s += sum(2.0 for w in ws if w["w"].strip(".,!?\"'").lower() in HOOK_WORDS)
    s += 2.0 * text.count("?")
    s += 1.0 * len(NUMBER_RE.findall(text))
    if text and text[0].isupper():
        s += 0.5
    s -= abs(len(ws) / (words[hi]["t1"] - words[lo]["t0"]) - 2.6)  # prefer ~2.6 wps
    return s


def to_clip(words, lo, hi, title=None, score=0.0):
    txt = " ".join(w["w"] for w in words[lo:hi + 1])
    hook = title
    if not hook:
        hook, hook_kw = "", -1
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            kw = sum(1 for k in HOOK_WORDS if k in sent.lower()) + 2 * ("?" in sent)
            if 8 <= len(sent) <= 60 and kw > hook_kw:
                hook, hook_kw = sent, kw
    if not hook:
        hook = txt[:57] + "…"
    return {"t0": words[lo]["t0"], "t1": words[hi]["t1"], "hook": hook,
            "score": round(float(score), 2), "text": txt}


def heuristic_pick(words, top=2, min_gap=5.0):
    cands = build_candidates(words)
    if not cands:
        return []
    scored = sorted(((heuristic_score(words, lo, hi), lo, hi) for lo, hi in cands),
                    reverse=True)
    picked = []
    for s, lo, hi in scored:
        t0, t1 = words[lo]["t0"], words[hi]["t1"]
        if any(t0 - c["t1"] < min_gap and c["t0"] - t1 < min_gap for c in picked):
            continue
        picked.append(to_clip(words, lo, hi, score=s))
        if len(picked) >= top:
            break
    return picked


def gemini_pick(words, top=2, min_gap=5.0):
    """LLM picking: candidates -> Gemini REST call -> clip dicts.

    Falls back to heuristics (and keeps its scores) on any error, so the
    pipeline never dies on the LLM leg.
    """
    api_key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    cands = build_candidates(words)
    if not cands:
        return []
    cand = []
    for i, (lo, hi) in enumerate(cands):
        cand.append({
            "i": i,
            "s": round(words[lo]["t0"], 1),
            "e": round(words[hi]["t1"], 1),
            "score": round(heuristic_score(words, lo, hi), 2),
            "text": " ".join(w["w"] for w in words[lo:hi + 1])[:700],
        })
    prompt = (
        "You pick viral short-form moments from a podcast transcript. "
        "Below is a JSON list of candidate segments with start/end seconds. "
        f"Pick the {top} BEST candidates for YouTube Shorts: self-contained, "
        "hooky, emotionally strong, clear without context. "
        'Reply with ONLY JSON: {"picks":[{"i":<index>,"title":"<max 8 word hook title>"}]} '
        "sorted best first. Use the given indexes.\n\n" + json.dumps(cand)
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1024},
    }).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    m = re.search(r"\{.*\}", text, re.S)
    picks = json.loads(m.group(0))["picks"]
    picked = []
    for p in picks:
        i = int(p["i"])
        if not (0 <= i < len(cands)):
            continue
        lo, hi = cands[i]
        t0, t1 = words[lo]["t0"], words[hi]["t1"]
        if any(t0 - c["t1"] < min_gap and c["t0"] - t1 < min_gap for c in picked):
            continue
        picked.append(to_clip(words, lo, hi, title=p.get("title"),
                              score=cand[i]["score"]))
        if len(picked) >= top:
            break
    return picked


def pick_clips(words, top=2, min_gap=5.0):
    if os.environ.get("GEMINI_API_KEY"):
        try:
            clips = gemini_pick(words, top=top, min_gap=min_gap)
            if clips:
                print("P:gemini", file=sys.stderr)
                return clips
            print("P:gemini empty -> heuristic", file=sys.stderr)
        except Exception as e:
            print(f"P:gemini fail ({type(e).__name__}) -> heuristic", file=sys.stderr)
    return heuristic_pick(words, top=top, min_gap=min_gap)


# ---------------------------------------------------------------- render helpers

def wrap_hook(text, width=30):
    """Balance text into <=2 lines at a word boundary for the top hook."""
    words = text.split()
    if len(text) <= width:
        return text
    best, diff = None, 1e9
    for i in range(1, len(words)):
        a, b = len(" ".join(words[:i])), len(" ".join(words[i:]))
        if abs(a - b) < diff:
            best, diff = i, abs(a - b)
    return " ".join(words[:best]) + r"\N" + " ".join(words[best:])


def detect_crop(src, at=2.0):
    """Return (w,h,x,y) cropping pure-black baked-in bars, or None."""
    import tempfile
    from PIL import Image
    fd, png = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(src),
                    "-frames:v", "1", png], check=True)
    im = Image.open(png).convert("L")
    os.unlink(png)
    w, h = im.size
    px = im.load()

    def row_avg(y): return sum(px[x, y] for x in range(0, w, 8)) / len(range(0, w, 8))
    def col_avg(x): return sum(px[x, y] for y in range(0, h, 8)) / len(range(0, h, 8))
    thr = 16
    top = next((y for y in range(h) if row_avg(y) > thr), 0)
    bot = next((y for y in range(h - 1, -1, -1) if row_avg(y) > thr), h - 1)
    left = next((x for x in range(w) if col_avg(x) > thr), 0)
    right = next((x for x in range(w - 1, -1, -1) if col_avg(x) > thr), w - 1)
    cw, ch = right - left + 1, bot - top + 1
    if ch < h * 0.3 or cw < w * 0.3:  # sanity: content must be substantial
        return None
    if top == 0 and bot == h - 1 and left == 0 and right == w - 1:
        return None
    return (cw, ch, left, top)


def ts(sec):
    h = int(sec // 3600)
    m = int(sec % 3600 // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def make_ass(clip, words, ass_path, W=1080, H=1920):
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,8,60,60,120,1
Style: Cap,DejaVu Sans,96,&H00FFFFFF,&H0000C8FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,5,2,2,70,70,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    # the cut clip starts at t=0, so all ASS times are clip-relative
    t0 = clip["t0"]
    hook_txt = wrap_hook(clip["hook"].upper().replace("\n", " "))
    events = [f"Dialogue: 0,{ts(0)},{ts(min(4.5, clip['t1']-t0))},Hook,,0,0,0,," + hook_txt]
    # word groups of <=4 words, karaoke highlight via per-word recolor
    ws = [w for w in words if w["t1"] > clip["t0"] - 0.05 and w["t0"] < clip["t1"] + 0.05]
    GROUP = 4
    n = len(ws)
    for gstart in range(0, n, GROUP):
        chunk = ws[gstart:gstart + GROUP]
        g1 = min(chunk[-1]["t1"] + 0.35 - t0, clip["t1"] - t0)
        if g1 <= 0:
            continue
        # one event per word: only the currently-spoken word is yellow+bold;
        # each event ends when the NEXT word (globally) starts -> no overlaps
        for j, w in enumerate(chunk):
            gi = gstart + j
            s0 = max(0.0, w["t0"] - t0)
            s1 = ws[gi + 1]["t0"] - t0 if gi + 1 < n else g1
            s1 = min(s1, g1)
            if s1 <= s0:
                continue
            parts = []
            for k, x in enumerate(chunk):
                if k == j:
                    parts.append(f"{{\\c&H00C8FF&\\b1}}" + x["w"] + f"{{\\c&HFFFFFF&\\b0}}")
                else:
                    parts.append(x["w"])
            text = " ".join(parts).replace("\n", " ")
            events.append(f"Dialogue: 0,{ts(s0)},{ts(s1)},Cap,,0,0,0,," + text)
    Path(ass_path).write_text(head + "\n".join(events) + "\n", encoding="utf-8")
    return ass_path


def render(src, clip, ass_path, out_path, W=1080, H=1920, crop=None, video=True):
    if not video:  # audio-only source: solid dark canvas under the captions
        pre = ""
        vf = (f"color=c=0x14141E:s={W}x{H}:r=30[base];"
              f"[base]subtitles={ass_path},format=yuv420p[v]")
    else:
        if crop:
            cw, ch, cx, cy = crop
            pre = f"[0:v]crop={cw}:{ch}:{cx}:{cy},split[c0][c1];"
            bgsrc, fgsrc = "[c0]", "[c1]"
        else:
            pre, bgsrc, fgsrc = "", "[0:v]", "[0:v]"
        vf = (
            pre +
            f"{bgsrc}scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"gblur=sigma=28,eq=brightness=-0.15[bg];"
            f"{fgsrc}scale={W}:-2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base];"
            f"[base]subtitles={ass_path}"
            f",format=yuv420p[v]"
        )
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-ss", f"{clip['t0']:.2f}", "-to", f"{clip['t1']:.2f}",
           "-i", str(src), "-filter_complex", vf,
           "-map", "[v]", "-map", "0:a?",
           "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
           "-c:a", "aac", "-b:a", "160k", "-shortest", str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="local file or URL (direct media / RSS / YT)")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--outdir", default="clips")
    ap.add_argument("--model", default="base")
    ap.add_argument("--min-len", type=float, default=18.0)
    ap.add_argument("--max-len", type=float, default=42.0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    src = fetch_source(args.input)
    video = has_video(src)
    print(f"src ready (video={video})", file=sys.stderr)

    print("transcribing...", file=sys.stderr)
    words, lang = transcribe(src, args.model)
    print(f"T:lang={lang} words={len(words)}", file=sys.stderr)
    if not words:
        sys.exit("F:no speech found")

    clips = pick_clips(words, top=args.top)
    print(json.dumps([{k: c[k] for k in ("t0", "t1", "score", "hook")} for c in clips],
                     indent=1, ensure_ascii=False))
    if not clips:
        sys.exit("F:no segments")

    crop = None
    if video:
        try:
            crop = detect_crop(src, at=min(30.0, clips[0]["t0"] + 2))
            if crop:
                print(f"C:letterbox {crop}", file=sys.stderr)
        except Exception as e:
            print(f"C:skip ({type(e).__name__})", file=sys.stderr)

    for i, c in enumerate(clips, 1):
        ass = make_ass(c, words, outdir / f"clip{i}.ass")
        out = render(src, c, str(ass), outdir / f"clip{i}.mp4",
                     crop=crop, video=video)
        print(f"R:clip{i} {c['t1']-c['t0']:.1f}s score={c['score']}", file=sys.stderr)


if __name__ == "__main__":
    main()
