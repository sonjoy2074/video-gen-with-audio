from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

# Load env
load_dotenv()

app = FastAPI()

# Request schema
class VideoRequest(BaseModel):
    prompt: str

# Initialize client
client = InferenceClient(
    provider="fal-ai",
    api_key=os.getenv("HF_TOKEN"),
)

@app.get("/")
def home():
    return {"message": "Text-to-Video API is running"}

@app.post("/generate-video")
def generate_video(request: VideoRequest):
    try:
        video = client.text_to_video(
            request.prompt,
            model="Wan-AI/Wan2.1-T2V-14B",
        )

        return {
            "status": "success",
            "data": str(video)  # returns a URL
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))