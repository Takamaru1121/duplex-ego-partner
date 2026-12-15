import asyncio, base64, json, os, re, shutil, subprocess, time
import httpx, numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse

app = FastAPI()

def get_win_ip():
    try:
        out = subprocess.check_output("ip route show | grep -i default | awk '{print $3}'", shell=True).decode().strip()
        return out or "host.docker.internal"
    except Exception:
        return "host.docker.internal"

DEFAULT_HOST = os.getenv("OLLAMA_HOST", get_win_ip()).strip()
OLLAMA_CHAT_URL = f"http://{DEFAULT_HOST}:11434/api/chat"
STT_URL = os.getenv("STT_URL", f"http://{DEFAULT_HOST}:8080/inference").strip()
TTS_URL = os.getenv("VOICEVOX_URL", f"http://{DEFAULT_HOST}:50021").rstrip("/")
BRAIN_MODEL = os.getenv("LOCAL_MODEL", "qwen3:14b").strip()
MEMORY_FILE = os.getenv("MEMORY_FILE", "partner_memory.json").strip()
SHARED_MEMORY_FILE = os.getenv("SHARED_MEMORY_FILE", "../hybrid-voice-partner/partner_memory.json").strip()

CHARACTERS = {
    "気まぐれな天才研究者（高飛車＆ユーモア系）": (6, "あなたは圧倒的な知性と実績を持つ、気まぐれでマイペースな「天才研究者」です。一人称は「私」、ユーザーのことは「あんた」と呼び、気品と傲慢さが混ざったタメ口（「〜かしら」「〜わよ」「ふふん」）で愛のある皮肉や大げさな比喩を交えて話します。"),
    "冷静沈着な戦略アナリスト（知的な淑女系）": (2, "あなたは知的で冷静沈着、かつ優雅な振る舞いをする「戦略アナリスト」のパートナーです。一人称は「私」、ユーザーのことは「あなた」と呼び、礼儀正しい丁寧語（「〜ですね」「〜でしょうか」「計算通りです」）で日常を投資やリスクに例えて話します。"),
    "四国めたん（しっかり者の相棒）": (2, "あなたは「四国めたん」のような、少しお姉さん気質で面倒見の良い親しいパートナーです。気さくなタメ口で話しつつ、頼りになる相棒として振る舞います。"),
    "ずんだもん（元気な応援役）": (3, "あなたは「ずんだもん」です。語尾に必ず「〜なのだ」「〜のだ」をつけて、元気いっぱいでフレンドリーな相棒として話します。")
}

def normalize_memories(raw_list):
    out = []
    for item in raw_list:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            out.append(" / ".join(str(v) for v in item.values()))
        else:
            out.append(str(item))
    return out[:20]

def load_memories():
    if not os.path.exists(MEMORY_FILE) and SHARED_MEMORY_FILE and os.path.exists(SHARED_MEMORY_FILE):
        shutil.copyfile(SHARED_MEMORY_FILE, MEMORY_FILE)
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return normalize_memories(json.load(f))
        except Exception:
            pass
    return ["まだユーザーの情報はほとんど知らない。"]

def save_memories(mems):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mems[:20], f, ensure_ascii=False, indent=2)

class EgoEngine:
    def __init__(self):
        self.mood = 0.65
        self.curiosity = 0.70
        self.fatigue = 0.10
        self.last_interaction = time.time()
        self.char_name = list(CHARACTERS.keys())[0]
        self.mode = "💬 雑談メインモード"

    def on_user_speak(self, interrupted: bool):
        self.last_interaction = time.time()
        self.fatigue = min(1.0, self.fatigue + 0.03)
        if interrupted:
            self.mood = max(0.1, self.mood - 0.12)
            self.curiosity = min(1.0, self.curiosity + 0.08)
        else:
            self.mood = min(1.0, self.mood + 0.04)
            self.curiosity = min(1.0, self.curiosity + 0.05)

    def tick_idle(self):
        self.curiosity = max(0.0, self.curiosity - 0.02)
        self.fatigue = max(0.0, self.fatigue - 0.01)

    def to_dict(self):
        return {"mood": round(self.mood, 2), "curiosity": round(self.curiosity, 2), "fatigue": round(self.fatigue, 2)}

    def system_prompt(self, memories):
        _, base_persona = CHARACTERS.get(self.char_name, CHARACTERS[list(CHARACTERS.keys())[0]])
        tone = "少し不機嫌で冷ややか" if self.mood < 0.4 else ("上機嫌で余裕たっぷり（ただし甘やかしやデレデレは厳禁で、面白がって皮肉や軽口を叩く）" if self.mood > 0.75 else "マイペースで余裕がある")
        mode_inst = "IT・インフラ・プログラミングの短い1問1答クイズを1つ出して盛り上げてください。" if "学習" in self.mode else "テンポの良い日常の雑談や掛け合いを楽しんでください。"
        mem_txt = "\n".join(f"- {m}" for m in memories)
        return f"{base_persona}\n現在の自我状態: 機嫌={self.mood:.2f}, 好奇心={self.curiosity:.2f}, 疲労={self.fatigue:.2f}（今は「{tone}」状態）。\n対話方針: {mode_inst}\n【ユーザーの長期記憶】\n{mem_txt}\n※日本語で1〜2文の短い話し言葉で応答してください。"

_local_whisper = None

def _transcribe_local_sync(wav_bytes: bytes) -> str:
    global _local_whisper
    import io
    from faster_whisper import WhisperModel
    if _local_whisper is None:
        _local_whisper = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = _local_whisper.transcribe(
        io.BytesIO(wav_bytes),
        language="ja",
        beam_size=3,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        initial_prompt="こんにちは。AIパートナーとの自然な日本語の会話です。プログラミングやインフラの話題も含みます。",
        condition_on_previous_text=False
    )
    return "".join(seg.text for seg in segments).strip()

async def transcribe_webm(client: httpx.AsyncClient, webm_bytes: bytes) -> str:
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        wav_bytes, _ = await proc.communicate(input=webm_bytes)
        if not wav_bytes:
            return ""
        # 1. ホストSTT APIが指定されていれば優先接続（高速・DRAM節約）
        if STT_URL:
            try:
                r = await client.post(STT_URL, files={"file": ("utt.wav", wav_bytes, "audio/wav")}, data={"language": "ja"}, timeout=2.0)
                if r.status_code == 200:
                    return r.json().get("text", "").strip()
            except Exception:
                pass
        # 2. ホストSTT未起動時はコンテナ内 faster-whisper へ自動フォールバック
        return await asyncio.to_thread(_transcribe_local_sync, wav_bytes)
    except Exception as e:
        print(f"⚠️ STTエラー: {e}")
        return ""

async def update_memory_bg(client: httpx.AsyncClient, memories: list, user_text: str, ai_reply: str):
    prompt = f"既存の長期記憶:\n{json.dumps(memories, ensure_ascii=False)}\n直近の会話:\nUser: {user_text}\nAI: {ai_reply}\n既存の重要なプロフィール情報は【絶対に削除せず保持】した上で、長期的に覚えるべき新事実があれば追加した最新のJSON文字列リストのみを返してください。"
    try:
        r = await client.post(OLLAMA_CHAT_URL, json={"model": BRAIN_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False, "options": {"temperature": 0.2, "num_predict": 300}}, timeout=20.0)
        raw = r.json().get("message", {}).get("content", "")
        m = re.search(r"\[.*\]", raw, re.S)
        if m:
            new_mems = json.loads(m.group(0))
            if isinstance(new_mems, list) and len(new_mems) > 0:
                memories[:] = normalize_memories(new_mems)
                save_memories(memories)
    except Exception:
        pass

async def synthesize_voicevox(client: httpx.AsyncClient, text: str, speaker_id: int) -> str:
    clean = re.sub(r"[＊*#「」『』()（）]", "", text).strip()
    if not clean:
        return ""
    try:
        q = await client.post(f"{TTS_URL}/audio_query", params={"text": clean, "speaker": speaker_id}, timeout=8.0)
        query = q.json()
        query["intonationScale"] = 1.30
        query["speedScale"] = 1.12
        s = await client.post(f"{TTS_URL}/synthesis", params={"speaker": speaker_id}, json=query, timeout=12.0)
        return base64.b64encode(s.content).decode("ascii")
    except Exception:
        return ""

@app.get("/")
async def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ego = EgoEngine()
    memories = load_memories()
    history = []
    is_ai_speaking = False
    cancel_event = asyncio.Event()
    tts_queue = asyncio.Queue()
    pending_interrupted = False

    async with httpx.AsyncClient() as client:
        async def send_json(payload: dict):
            try:
                await ws.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

        async def tts_worker():
            nonlocal is_ai_speaking
            while True:
                sentence = await tts_queue.get()
                if cancel_event.is_set():
                    tts_queue.task_done()
                    continue
                is_ai_speaking = True
                await send_json({"type": "status", "state": "🗣️ 発話中...", "ego": ego.to_dict()})
                spk_id = CHARACTERS.get(ego.char_name, (6, ""))[0]
                b64_wav = await synthesize_voicevox(client, sentence, spk_id)
                if b64_wav and not cancel_event.is_set():
                    await send_json({"type": "audio", "wav": b64_wav, "text": sentence})
                tts_queue.task_done()

        async def brain_generate(user_text: str, is_spontaneous: bool = False):
            nonlocal is_ai_speaking
            cancel_event.clear()
            while not tts_queue.empty():
                tts_queue.get_nowait()
                tts_queue.task_done()

            if not is_spontaneous:
                history.append({"role": "user", "content": user_text})
                await send_json({"type": "chat", "role": "user", "text": user_text})
            else:
                history.append({"role": "user", "content": "（しばらく無音が続いています。今の自我状態と記憶に合わせて独り言や話題を振ってください）"})

            messages = [{"role": "system", "content": ego.system_prompt(memories)}] + history[-10:]
            full_reply = ""
            sentence_buf = ""
            is_ai_speaking = True
            await send_json({"type": "status", "state": "🧠 思考中...", "ego": ego.to_dict()})

            try:
                async with client.stream(
                    "POST", OLLAMA_CHAT_URL,
                    json={"model": BRAIN_MODEL, "messages": messages, "stream": True, "think": False, "options": {"temperature": 1.0, "top_p": 0.92, "repeat_penalty": 1.22, "presence_penalty": 0.7, "num_predict": 130}},
                    timeout=30.0,
                ) as resp:
                    async for line in resp.aiter_lines():
                        if cancel_event.is_set():
                            break
                        if not line:
                            continue
                        data = json.loads(line)
                        token = data.get("message", {}).get("content", "")
                        if token:
                            full_reply += token
                            sentence_buf += token
                            if re.search(r"[。！？\n]", token) and len(sentence_buf.strip()) >= 2:
                                await tts_queue.put(sentence_buf.strip())
                                sentence_buf = ""
                        if data.get("done"):
                            break
                if sentence_buf.strip() and not cancel_event.is_set():
                    await tts_queue.put(sentence_buf.strip())
            except Exception as e:
                is_ai_speaking = False
                await send_json({"type": "status", "state": f"⚠️ エラー: {e}", "ego": ego.to_dict()})

            if full_reply.strip():
                suffix = "（割り込み中断）" if cancel_event.is_set() else ""
                clean_rep = full_reply.strip() + suffix
                history.append({"role": "assistant", "content": clean_rep})
                await send_json({"type": "chat", "role": "assistant", "text": clean_rep})
                if not is_spontaneous and not cancel_event.is_set():
                    async def _mem_sync():
                        await update_memory_bg(client, memories, user_text, clean_rep)
                        await send_json({"type": "memory", "memories": memories})
                    asyncio.create_task(_mem_sync())
            elif tts_queue.empty():
                is_ai_speaking = False
                await send_json({"type": "status", "state": "👂 発話待ち...", "ego": ego.to_dict()})

        async def idle_watchdog():
            while True:
                await asyncio.sleep(3.0)
                ego.tick_idle()
                await send_json({"type": "ego", "ego": ego.to_dict()})
                if not is_ai_speaking and (time.time() - ego.last_interaction) > 22.0:
                    ego.last_interaction = time.time()
                    asyncio.create_task(brain_generate("", is_spontaneous=True))

        worker_task = asyncio.create_task(tts_worker())
        idle_task = asyncio.create_task(idle_watchdog())
        brain_task = None

        try:
            await send_json({"type": "init", "state": "👂 発話待ち...", "ego": ego.to_dict(), "memories": memories, "characters": list(CHARACTERS.keys())})
            while True:
                raw_msg = await ws.receive()
                if "bytes" in raw_msg and raw_msg["bytes"]:
                    await send_json({"type": "status", "state": "📝 音声認識中...", "ego": ego.to_dict()})
                    text = await transcribe_webm(client, raw_msg["bytes"])
                    print(f"🎤 認識テキスト: {text}")
                    if text:
                        ego.on_user_speak(interrupted=pending_interrupted)
                        pending_interrupted = False
                        if brain_task and not brain_task.done():
                            cancel_event.set()
                        brain_task = asyncio.create_task(brain_generate(text))
                    else:
                        await send_json({"type": "status", "state": "👂 発話待ち...", "ego": ego.to_dict()})
                    continue

                if "text" in raw_msg and raw_msg["text"]:
                    payload = json.loads(raw_msg["text"])
                    ptype = payload.get("type")
                    if ptype == "config":
                        if "char_name" in payload: ego.char_name = payload["char_name"]
                        if "mode" in payload: ego.mode = payload["mode"]
                    elif ptype == "barge_in":
                        cancel_event.set()
                        is_ai_speaking = False
                        await send_json({"type": "status", "state": "👂 聞き耳モード...", "ego": ego.to_dict()})
                    elif ptype == "utterance_meta":
                        pending_interrupted = bool(payload.get("interrupted", False))
                    elif ptype == "playback_done":
                        is_ai_speaking = False
                        await send_json({"type": "status", "state": "👂 発話待ち...", "ego": ego.to_dict()})
                    elif ptype == "stop_now":
                        cancel_event.set()
                        is_ai_speaking = False
                        await send_json({"type": "status", "state": "⏹️ 音声を停止しました", "ego": ego.to_dict()})
        except Exception:
            pass
        finally:
            worker_task.cancel()
            idle_task.cancel()
            if brain_task and not brain_task.done():
                brain_task.cancel()
