import os
import time
import base64
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
app = FastAPI(title="AI Video Generator with Audio Sync")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def analyze_audio_with_gemini(audio_bytes: bytes, mime_type: str) -> dict:
    """
    Send the raw audio to Gemini and get back:
      - transcript: verbatim words spoken
      - mood: emotional tone (e.g. calm, energetic, dramatic)
      - pacing: slow / medium / fast
      - key_moments: list of {second, description} for notable beats
      - visual_cues: suggested on-screen actions mapped to the audio timeline
    """
    audio_b64 = base64.b64encode(audio_bytes).decode()

    prompt = """
You are an expert audio analyst and video director.
Analyze the uploaded audio clip and return a JSON object with these exact keys:

{
  "transcript": "<full verbatim transcript>",
  "mood": "<one of: calm | energetic | dramatic | luxurious | playful | tense | inspirational>",
  "pacing": "<one of: slow | medium | fast>",
  "duration_seconds": <integer>,
  "key_moments": [
    {"second": <int>, "description": "<what happens in the audio at this moment>"}
  ],
  "visual_cues": [
    {"time_range": "<e.g. 0-3s>", "suggested_visual": "<detailed visual action description>"}
  ],
  "overall_video_direction": "<one paragraph directing a cinematographer on how the visuals should feel and move to match this audio>"
}

Return ONLY the raw JSON — no markdown fences, no explanation.
""".strip()

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": audio_b64,
                        }
                    },
                    {"text": prompt},
                ]
            }
        ],
    )

    import json, re
    raw = response.text.strip()
    # Strip accidental markdown fences if any
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)


def build_enriched_prompt(user_prompt: str, audio_analysis: dict) -> str:
    """
    Ask Gemini to fuse the user's visual prompt with the audio analysis
    into a single, highly detailed video generation prompt.
    """
    system = """
You are a world-class creative director writing prompts for an AI video generation model (Veo).
Given a base visual concept and a structured audio analysis, produce ONE richly detailed video prompt
that will make the generated footage feel like it was crafted specifically for that audio.

Rules:
- Describe cinematography, lighting, colour grading, camera movement, and subject actions explicitly.
- Mention how the pacing/mood of the audio should be reflected visually (e.g. slow dissolves for calm audio).
- Reference specific time windows (e.g. "at 3 seconds…") if key moments exist.
- Keep it under 300 words.
- Do NOT mention audio, music, or sound — the model only generates video.
- Return ONLY the prompt text.
""".strip()

    user_message = f"""
Base visual concept:
\"\"\"{user_prompt}\"\"\"

Audio analysis:
- Mood: {audio_analysis.get('mood')}
- Pacing: {audio_analysis.get('pacing')}
- Duration: {audio_analysis.get('duration_seconds')} seconds
- Key moments: {audio_analysis.get('key_moments')}
- Visual cues: {audio_analysis.get('visual_cues')}
- Overall direction: {audio_analysis.get('overall_video_direction')}

Write the enriched video generation prompt now.
""".strip()

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            {"role": "user", "parts": [{"text": system + "\n\n" + user_message}]}
        ],
    )
    return response.text.strip()


def generate_video(enriched_prompt: str, aspect_ratio: str = "9:16") -> str:
    """Generate video with Veo and download to a temp file. Returns file path."""
    import httpx

    final_prompt = f"{enriched_prompt}. No audio, no music, silent video."

    operation = client.models.generate_videos(
        model="veo-3.1-generate-preview",
        prompt=final_prompt,
        config=types.GenerateVideosConfig(aspect_ratio=aspect_ratio),
    )

    while not operation.done:
        time.sleep(5)
        operation = client.operations.get(operation)

    # ── Inspect raw response for debugging ──────────────────────────────────
    response = operation.response
    if response is None:
        raise RuntimeError(f"Operation completed but response is None. Full operation: {operation}")

    videos = getattr(response, "generated_videos", None)
    if not videos:
        # Dump everything we can see for diagnosis
        raise RuntimeError(
            f"No generated_videos in response. "
            f"response={response!r} | "
            f"operation_name={getattr(operation, 'name', 'N/A')} | "
            f"error={getattr(operation, 'error', 'N/A')}"
        )

    generated_video = videos[0]
    video = getattr(generated_video, "video", None)
    if video is None:
        raise RuntimeError(f"generated_videos[0].video is None. generated_video={generated_video!r}")

    video_uri = getattr(video, "uri", None)
    if not video_uri:
        raise RuntimeError(f"video.uri is empty. video={video!r}")

    # Download the video bytes manually (SDK .save() doesn't support remote URIs)
    headers = {"X-Goog-Api-Key": os.getenv("GEMINI_API_KEY")}
    with httpx.Client(timeout=120) as http:
        dl = http.get(video_uri, headers=headers, follow_redirects=True)
        dl.raise_for_status()

    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_video.write(dl.content)
    tmp_video.flush()
    tmp_video.close()
    return tmp_video.name


def merge_audio_video(video_path: str, audio_path: str, output_path: str) -> None:
    """
    Merge audio onto video using moviepy — no FFmpeg install needed.
    Trims audio to video duration if audio is longer.
    """
    from moviepy import VideoFileClip, AudioFileClip

    video_clip = VideoFileClip(video_path)
    audio_clip = AudioFileClip(audio_path)

    # Trim audio to match video length if needed
    if audio_clip.duration > video_clip.duration:
        audio_clip = audio_clip.subclipped(0, video_clip.duration)

    final = video_clip.with_audio(audio_clip)
    final.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile="temp_audio.m4a",
        remove_temp=True,
        logger=None,   # suppress verbose moviepy logs
    )
    video_clip.close()
    audio_clip.close()


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/generate-video-with-audio")
async def generate_video_with_audio(
    prompt: str = Form(..., description="Visual concept, e.g. 'Luxury skincare cream being applied...'"),
    audio_file: UploadFile = File(..., description="8-second audio clip (.mp3, .wav, .m4a, .ogg)"),
    aspect_ratio: str = Form("9:16", description="9:16 for portrait, 16:9 for landscape"),
):
    """
    Full pipeline:
      1. Analyze uploaded audio with Gemini (transcript + mood + visual cues)
      2. Build an enriched video prompt combining visual concept + audio insights
      3. Generate video with Veo
      4. Merge original audio onto generated video with FFmpeg
      5. Return final .mp4
    """
    # ── Validate audio MIME ──────────────────────────────────────────────────
    supported_mime = {
        "audio/mpeg": "audio/mpeg",
        "audio/mp3": "audio/mpeg",
        "audio/wav": "audio/wav",
        "audio/x-wav": "audio/wav",
        "audio/ogg": "audio/ogg",
        "audio/mp4": "audio/mp4",
        "audio/m4a": "audio/mp4",
        "audio/x-m4a": "audio/mp4",
    }
    content_type = audio_file.content_type or ""
    mime_type = supported_mime.get(content_type)
    if not mime_type:
        # Fallback: guess from extension
        ext = Path(audio_file.filename or "").suffix.lower()
        ext_map = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg", ".m4a": "audio/mp4"}
        mime_type = ext_map.get(ext)
    if not mime_type:
        raise HTTPException(status_code=400, detail=f"Unsupported audio type: {content_type}")

    audio_bytes = await audio_file.read()

    # ── Step 1: Analyze audio ─────────────────────────────────────────────────
    try:
        audio_analysis = analyze_audio_with_gemini(audio_bytes, mime_type)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {e}")

    # ── Step 2: Build enriched prompt ────────────────────────────────────────
    try:
        enriched_prompt = build_enriched_prompt(prompt, audio_analysis)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prompt enrichment failed: {e}")

    # ── Step 3: Generate video ───────────────────────────────────────────────
    try:
        video_path = generate_video(enriched_prompt, aspect_ratio)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video generation failed: {e}")

    # ── Step 4: Save audio to temp file & merge ──────────────────────────────
    try:
        audio_ext = Path(audio_file.filename or "audio.mp3").suffix or ".mp3"
        tmp_audio = tempfile.NamedTemporaryFile(suffix=audio_ext, delete=False)
        tmp_audio.write(audio_bytes)
        tmp_audio.flush()

        output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        merge_audio_video(video_path, tmp_audio.name, output_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audio-video merge failed: {e}")
    finally:
        # Clean up intermediate video (not the output)
        Path(video_path).unlink(missing_ok=True)

    # ── Step 5: Return final file ─────────────────────────────────────────────
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename="final_video_with_audio.mp4",
        headers={
            # Include audio analysis summary as a response header for debugging
            "X-Audio-Mood": audio_analysis.get("mood", ""),
            "X-Audio-Pacing": audio_analysis.get("pacing", ""),
            "X-Audio-Transcript": (audio_analysis.get("transcript", "")[:200]),
        },
    )


# ---------------------------------------------------------------------------
# Optional: inspect-only endpoint to see what Gemini extracted from audio
# ---------------------------------------------------------------------------

@app.post("/analyze-audio")
async def analyze_audio_only(
    audio_file: UploadFile = File(...),
):
    """Debug endpoint — returns just the Gemini audio analysis JSON."""
    content_type = audio_file.content_type or "audio/mpeg"
    audio_bytes = await audio_file.read()
    try:
        result = analyze_audio_with_gemini(audio_bytes, content_type)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))