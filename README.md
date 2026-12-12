# ⚡ Duplex Ego Partner AI（完全ローカル全二重・自我自律型対話基盤）

WebSocket 双方向ストリーミングと並列非同期パイプラインにより、人間同士の掛け合いのようなリアルタイム割り込み（バージイン）と自律的な内部状態（自我パラメータ）を実現した完全ローカル音声対話AIシステムです。

## 🏗 システムアーキテクチャ

```mermaid
flowchart LR
    User(["ユーザー音声"]) --> Mic["AMD Noise Suppression (GPU AIノイキャン)"]
    Mic --> UI["Browser (MediaRecorder / WebSocket)"]
    subgraph Docker ["Docker コンテナ (FastAPI / Python 3.11)"]
        UI <--> WS["WebSocket 全二重ハンドラ"]
        WS --> FF["ffmpeg (WebM -> 16kHz WAV)"]
        WS --> Ego["自我エンジン (Mood / Curiosity / Fatigue)"]
        WS --> Mem[("共有記憶 JSON (v1/v2共通)")]
    end
    FF --> STT["Faster-Whisper medium (Windowsホスト API)"]
    WS --> Brain["Ollama Qwen3-8B (文単位ストリーミング)"]
    Brain --> TTS["VOICEVOX Engine (Windowsホスト API)"]
    TTS --> UI
```

## 💻 検証環境・技術スタック
* **CPU / GPU**: AMD Ryzen 7 9800X3D / AMD Radeon RX 9070 XT（VRAM 16GB）
* **音声前処理**: AMD Noise Suppression（ハードウェアAIノイキャン）＋ Browser `MediaRecorder`
* **バックエンド**: Python 3.11 / FastAPI / WebSocket / `httpx`（非同期並列処理） / `ffmpeg`
* **AIエンジン**: Ollama（`qwen3:8b`） / Faster-Whisper（`medium`） / VOICEVOX Engine

## 🛠 実装における技術的工夫
1. **WebSocket 全二重ストリーミングと即応バージイン（割り込み制御）**: 音声再生とマイク監視を非同期で並列稼働させ、AI発話中にユーザーの発話を検知すると即座に `Cancel Token` を発火して再生キューを破棄し「聞き耳モード」へ移行します。
2. **文単位ストリーミング生成とTTSパイプライン並列化**: LLMのストリーミング出力から句読点を検出した瞬間に1文ずつ音声合成キューへ投入し、初回発話までの遅延（TTFT）を最小化しました。
3. **自律的な自我パラメータとアイドル監視（自発発話）**: `Mood`（機嫌）・`Curiosity`（好奇心）・`Fatigue`（疲労）の内部状態をリアルタイムに更新し、一定時間の無音継続時にはAI側から自発的に話題を振る自律性を実装しました。
4. **マイクロサービス分離と共通メモリマウント**: 重量級の音声認識・音声合成はWindowsホスト側APIへ分離してコンテナのDRAM消費を抑え、長期記憶JSONはボリュームマウントにより `hybrid-voice-partner`（v1）とリアルタイム共有します。

## 🐳 起動方法
```bash
docker compose up -d --build
```
起動後、ブラウザで `http://localhost:8000` にアクセスしてください。
