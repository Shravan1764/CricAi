"""
Core Cricket Analyzer - Video processing + AI analysis
"""

import cv2
import numpy as np
import base64
import json
import os
from typing import List, Dict
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class CricketAnalyzer:
    def __init__(self):
        # Read from Streamlit secrets first, then env
        try:
            import streamlit as st
            self.api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))
        except Exception:
            self.api_key = os.getenv("OPENAI_API_KEY")
        
        self.client = None
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)

    def analyze(self, video_path: str, analysis_type: str = "batting") -> Dict:
        """Main analysis entry point"""
        # Extract key frames from video
        frames = self._extract_key_frames(video_path, max_frames=8)

        if not frames:
            return {"error": "Could not extract frames from video"}

        if self.client:
            return self._ai_analyze(frames, analysis_type)
        else:
            return self._basic_analyze(frames, analysis_type)

    def _extract_key_frames(self, video_path: str, max_frames: int = 8) -> List[str]:
        """Extract evenly spaced key frames as base64 images"""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            cap.release()
            return []

        # Pick evenly spaced frames
        interval = max(1, total_frames // max_frames)
        frame_indices = [i * interval for i in range(max_frames)]

        base64_frames = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()

            if not ret:
                continue

            # Resize for API efficiency
            frame = cv2.resize(frame, (480, 360))

            # Encode to base64
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64 = base64.b64encode(buffer).decode("utf-8")
            base64_frames.append(b64)

        cap.release()
        return base64_frames

    def _ai_analyze(self, frames: List[str], analysis_type: str) -> Dict:
        """Use GPT-4o vision to analyze cricket frames"""
        prompt = self._build_prompt(analysis_type)

        # Build message with images
        content = [{"type": "text", "text": prompt}]

        for i, frame_b64 in enumerate(frames):
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{frame_b64}",
                    "detail": "low"
                }
            })

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert cricket coach with 20+ years of experience analyzing player techniques."
                    },
                    {"role": "user", "content": content}
                ],
                max_tokens=2000,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            result["frames_analyzed"] = len(frames)
            return result

        except Exception as e:
            return {"error": f"AI analysis failed: {str(e)}", "frames_analyzed": len(frames)}

    def _build_prompt(self, analysis_type: str) -> str:
        """Build analysis prompt"""
        if analysis_type == "batting":
            return """Analyze these cricket batting video frames. These are sequential frames from a batting practice/match video.

For each distinct shot played, identify:
- Shot type (cover drive, pull shot, cut shot, straight drive, defensive, flick, sweep, lofted shot, etc.)
- Quality of execution (good/average/poor)
- Brief details about the technique

Also provide:
- Overall batting technique assessment
- Specific strengths observed
- Areas for improvement with actionable coaching advice
- Overall score out of 100

Respond in JSON:
{
    "shots": [
        {"shot_type": "cover drive", "quality": "good", "details": "Good head position and follow through"}
    ],
    "overall_assessment": "Detailed assessment of the batting session",
    "strengths": ["strength 1", "strength 2"],
    "improvements": ["improvement 1", "improvement 2"],
    "score": 75
}"""
        else:
            return """Analyze these cricket bowling video frames. These are sequential frames from a bowling practice/match video.

Analyze the bowling action for:
- Type of delivery (fast, medium, spin, etc.)
- Action quality
- Arm position and alignment
- Run-up and delivery stride
- Follow through

Provide:
- Overall bowling technique assessment
- Specific strengths observed
- Areas for improvement with actionable coaching advice
- Overall score out of 100

Respond in JSON:
{
    "shots": [
        {"shot_type": "fast bowling delivery", "quality": "good", "details": "Good arm position"}
    ],
    "overall_assessment": "Detailed assessment",
    "strengths": ["strength 1", "strength 2"],
    "improvements": ["improvement 1", "improvement 2"],
    "score": 75
}"""

    def _basic_analyze(self, frames: List[str], analysis_type: str) -> Dict:
        """Basic analysis without AI - fallback"""
        return {
            "shots": [],
            "overall_assessment": "Add your OpenAI API key in the sidebar for detailed AI-powered analysis with shot detection, technique feedback, and coaching advice.",
            "strengths": ["Video uploaded successfully", "Frames extracted for analysis"],
            "improvements": ["Add OpenAI API key for full analysis"],
            "score": 0,
            "frames_analyzed": len(frames)
        }
