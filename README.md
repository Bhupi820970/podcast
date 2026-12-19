# podcast

Lambi podcast video/audio -> top viral vertical clips (1080x1920), fully automatic.

**Flow:** fetch (direct link / RSS episode / yt-dlp) → whisper transcription (word
timings) → best-moment pick (**Gemini** agar `GEMINI_API_KEY` set hai, warna heuristic
fallback) → render: blurred bg (picture kabhi crop nahi), top hook title, word-by-word
karaoke captions (bola hua word yellow).

## Chalane ke 2 tareeke

### 1. GitHub Actions se (manual)
Repo → Actions → **clip** → Run workflow → `url` input mein episode daalo → clips
artifact mein milenge (7 din valid).

Input kya chalega:
- **Direct media link / RSS mp3** (`...ep42.mp3`) → sabse best, GitHub pe bina kisi jhanjhat ke chalta hai. Zyadatar podcasts apne RSS feed mein direct mp3 link dete hain.
- **YouTube link** → GitHub runner pe YouTube datacenter IPs ko block karta hai ("confirm you're not a bot"). `COOKIES_TXT` secret (apne browser ka cookies.txt) daalne se chal sakta hai, lekin guaranteed nahi — account flag ho sakta hai, isliye prefer karke direct media link use karo.

### 2. Local (apne PC pe, koi block nahi)
```bash
pip install -r requirements.txt   # ffmpeg + fonts-dejavu bhi chahiye
python podcast_clipper.py episode.mp4 --top 3
```
Output: `clips/clip1.mp4 ...`

## Secrets
| Secret | Zaroori? | Kya hai |
|---|---|---|
| `GEMINI_API_KEY` | optional | LLM se best-moment pick. Na ho to heuristic chalega. [aistudio.google.com](https://aistudio.google.com/apikey) se free key |
| `COOKIES_TXT` | optional | YT links ke liye cookies.txt ka content |

## inbox/ route
Episode file ko `inbox/` folder mein daal ke commit kar do, workflow `url` khaali
chalaao — jo file sabse pehle hai wahi kategi.

## Conventions
- Public repo: logs sirf coded one-liners (`T:lang=en words=512`, `R:clip1 32.1s`).
  Episode/channel/creator names kabhi logs, commit messages ya code comments mein nahi.
- Plan/data JSON hai, kabhi execute nahi hota.
- Picture kabhi crop nahi — sirf blurred fit; baked-in black bars auto-detect hokar hatate hain.

## Roadmap
- [x] whisper + heuristic pick + karaoke render (verified demo)
- [x] Gemini LLM picking + URL/RSS fetch + audio-only fallback
- [ ] Telegram fetch: episode file TG channel se (YT download apne device pe, wahan se TG, GitHub wahan se le — sabse solid route, yt-dlp block issue khatam)
- [ ] auto-schedule: roz inbox/TG check → naya episode → clips → upload
- [ ] music bed + b-roll + emoji stickers (Opus-style)
- [ ] auto-upload YouTube Shorts / TG channel
