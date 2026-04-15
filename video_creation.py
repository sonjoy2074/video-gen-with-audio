import os
import time
import subprocess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load env
load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI()


@app.get("/generate-video")
def generate_video(prompt: str):
    try:
        final_prompt = f"{prompt}. No audio, no music, silent video."

        # 🎬 Generate video 
        operation = client.models.generate_videos(
            model="veo-3.1-generate-preview",
            prompt=final_prompt,
            config=types.GenerateVideosConfig(
                aspect_ratio="9:16", 
            ),
        )

        # Wait for completion
        while not operation.done:
            time.sleep(5)
            operation = client.operations.get(operation)

        # Get video object
        generated_video = operation.response.generated_videos[0]

        # Save the file locally
        video_filename = "generated_video.mp4"
        generated_video.video.save(video_filename)

        # Return the file directly without FFmpeg processing
        return FileResponse(
            video_filename, 
            media_type="video/mp4", 
            filename="video.mp4"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))