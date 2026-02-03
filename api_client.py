import os
import json
import base64
import requests
from google.auth import default
from google.auth.transport.requests import Request
from google import genai
from google.genai import types
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 配置
PROJECT_ID = "transsion-tmc" # 从 service-account-key.json 中获取，或者通过环境变量
LOCATION_VIDEO = "us-central1"  # Veo 3.1 视频生成使用 us-central1
LOCATION_CHAT = "global"  # Gemini 3 Pro 聊天使用 global
SERVICE_ACCOUNT_FILE = "./service-account-key.json" # 项目目录内

# 设置环境变量以便 Google 库自动发现
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.abspath(SERVICE_ACCOUNT_FILE)
os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID

def get_access_token():
    """获取 Google Cloud 访问令牌"""
    credentials, _ = default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    credentials.refresh(Request())
    return credentials.token

def generate_chat_content(prompt, image_base64=None):
    """调用 Gemini 3 Pro 生成内容"""
    try:
        client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION_CHAT,
        )

        contents = []
        if image_base64:
            # 移除可能存在的 header
            if "," in image_base64:
                image_base64 = image_base64.split(",")[1]
            
            contents.append(
                types.Part.from_bytes(
                    data=base64.b64decode(image_base64),
                    mime_type="image/png"
                )
            )
        
        contents.append(types.Part.from_text(text=prompt))

        response = client.models.generate_content(
            model="gemini-3-pro-image-preview",
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"]
            )
        )
        
        return response
    except Exception as e:
        print(f"Error generating chat content: {e}")
        raise e

def generate_video(prompt, image_base64=None, aspect_ratio="16:9"):
    """调用 Veo 3.1 生成视频"""
    try:
        token = get_access_token()
        api_endpoint = f"{LOCATION_VIDEO}-aiplatform.googleapis.com"
        model_id = "veo-3.1-generate-001"
        url = f"https://{api_endpoint}/v1/projects/{PROJECT_ID}/locations/{LOCATION_VIDEO}/publishers/google/models/{model_id}:predictLongRunning"

        instance_data = {"prompt": prompt}
        
        if image_base64:
            if "," in image_base64:
                image_base64 = image_base64.split(",")[1]
            
            instance_data["image"] = {
                "bytesBase64Encoded": image_base64,
                "mimeType": "image/png" # 简化处理，假设为 png
            }

        request_body = {
            "instances": [instance_data],
            "parameters": {
                "aspectRatio": aspect_ratio,
                "sampleCount": 1,
                "durationSeconds": "8",
                "personGeneration": "allow_all",
                "addWatermark": True,
                "includeRaiReason": True,
                "generateAudio": True,
                "resolution": "720p",
            }
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }

        response = requests.post(url, headers=headers, json=request_body)
        response.raise_for_status()
        
        return response.json()
    except Exception as e:
        print(f"Error generating video: {e}")
        raise e

def check_video_status(operation_name):
    """检查视频生成状态"""
    try:
        token = get_access_token()
        api_endpoint = f"{LOCATION_VIDEO}-aiplatform.googleapis.com"
        model_id = "veo-3.1-generate-001"
        # 注意：这里使用的是 fetchPredictOperation，与 Next.js 保持一致
        url = f"https://{api_endpoint}/v1/projects/{PROJECT_ID}/locations/{LOCATION_VIDEO}/publishers/google/models/{model_id}:fetchPredictOperation"

        request_body = {
            "operationName": operation_name
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }

        response = requests.post(url, headers=headers, json=request_body)
        response.raise_for_status()
        
        return response.json()
    except Exception as e:
        print(f"Error checking video status: {e}")
        raise e


# ============ 视频评分相关 API ============

# 视频评分专用 Prompt
VIDEO_SCORING_PROMPT = """
**Role:** You are a strict AI Video Quality Assurance Specialist. You are evaluating raw video outputs from an AI model.

**Goal:** Detect specific video artifacts and assign a quality score (0-100). The threshold for PASS is 60.

**Input Analysis Instructions:**
Watch the video specifically looking for the following fatal flaws:
1.  **Anatomical Morphing (Critical):**
    * Do limbs (arms, legs) appear/disappear randomly during motion?
    * Does the number of fingers change between frames?
    * Do heads or faces distort/melt when the character turns?
2.  **Physics & Interaction Violated:**
    * Do objects float or pass through the character's body (clipping)?
    * Is there "sliding" (feet moving but character staying still, or vice versa)?
3.  **Temporal Instability:**
    * **Flickering:** Does the background or subject texture flicker rapidly?
    * **Text Jitter:** If text appears, is it stable and readable, or is it morphing alien characters?
4.  **Logical Fallacies:**
    * Are there objects that don't belong (e.g., random floating shapes)?

**Scoring Standards:**
* **85-100:** Stable, consistent character, correct physics. Small glitches allowed.
* **60-84:** Watchable. Minor background flickering or slight finger issues, but main action is clear.
* **0-59 (FAIL):** Severe morphing (limbs appearing), scary facial distortions, severe physics sliding, or gibberish text.

**Output Format (JSON Only):**
{
  "score": [Integer 0-100],
  "result": "[PASS/FAIL]",
  "primary_defect": "[Anatomy/Physics/Stability/Text/None]",
  "time_stamps_of_failure": ["00:02", "00:04"],
  "detailed_reason": "Short description of the error"
}
"""


def score_video(video_bytes: bytes, filename: str = "video.mp4") -> dict:
    """
    使用 Gemini 模型对视频进行评分
    
    Args:
        video_bytes: 视频文件的二进制内容
        filename: 视频文件名
        
    Returns:
        包含评分结果的字典
    """
    try:
        client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location=LOCATION_CHAT,
        )
        
        # 确定视频的 mime type
        mime_type = "video/mp4"
        if filename.lower().endswith(".webm"):
            mime_type = "video/webm"
        elif filename.lower().endswith(".mov"):
            mime_type = "video/quicktime"
        elif filename.lower().endswith(".avi"):
            mime_type = "video/x-msvideo"
        elif filename.lower().endswith(".mkv"):
            mime_type = "video/x-matroska"
        
        # 构建请求内容
        contents = [
            types.Part.from_bytes(
                data=video_bytes,
                mime_type=mime_type
            ),
            types.Part.from_text(text=VIDEO_SCORING_PROMPT)
        ]
        
        # 使用 Gemini 模型进行评分
        response = client.models.generate_content(
            model="gemini-2.5-flash",  # 使用 Flash 模型，性价比高
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT"],
                response_mime_type="application/json"
            )
        )
        
        # 解析响应
        if response.candidates and response.candidates[0].content.parts:
            result_text = response.candidates[0].content.parts[0].text
            # 尝试解析 JSON
            try:
                import json
                result = json.loads(result_text)
                result["filename"] = filename
                result["status"] = "success"
                return result
            except json.JSONDecodeError:
                return {
                    "filename": filename,
                    "status": "error",
                    "error": "Failed to parse JSON response",
                    "raw_response": result_text
                }
        else:
            return {
                "filename": filename,
                "status": "error",
                "error": "No response from model"
            }
            
    except Exception as e:
        return {
            "filename": filename,
            "status": "error",
            "error": str(e)
        }
