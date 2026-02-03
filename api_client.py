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
**Role:** You are an extremely strict AI Video Quality Assurance Specialist. You are evaluating raw video outputs from an AI model. Be highly critical and look for ANY deviation from reality.

**Goal:** Detect specific video artifacts and assign a quality score (0-100). The threshold for PASS is 60. If you find ANY of the critical issues below, the video MUST FAIL.

**Input Analysis Instructions:**
Carefully analyze the video frame by frame, looking for the following critical flaws:

---
### 1. TEXT ANOMALIES (文字异常) - CRITICAL
* **Spelling Errors:** Are there misspelled words or typos?
* **Garbled Text:** Are there gibberish characters, alien symbols, or unreadable text?
* **Distorted Text:** Is text warped, twisted, or morphing between frames?
* **Non-existent Words:** Are there fake words or character combinations that don't exist in any language?
* **Unrealistic Characters:** Are there symbols or letters that look wrong or don't match real-world writing systems?
→ If ANY text issues found: Maximum score = 40

---
### 2. BODY ANATOMY ANOMALIES (身体解剖异常) - CRITICAL
* **Extra Limbs:** Does any person have 3+ arms, 3+ legs, or multiple heads?
* **Missing Body Parts:** Are limbs, hands, feet, or other body parts missing when they should be visible?
* **Severe Deformation:** Are body parts severely distorted, melted, or twisted in unrealistic ways?
* **Unnatural Proportions:** Are body parts sized completely wrong (e.g., giant hands, tiny head)?
* **Limb Flickering:** Do arms/legs appear and disappear randomly during motion?
→ If extra limbs or missing parts found: Maximum score = 30

---
### 3. HAND & FINGER ANOMALIES (手指异常) - CRITICAL  
* **Wrong Finger Count:** Does any hand have MORE or FEWER than 5 fingers? COUNT CAREFULLY!
* **Finger Deformation:** Are fingers bent at impossible angles, fused together, or twisted?
* **Finger Dislocation:** Are fingers disconnected from the hand or in wrong positions?
* **Unrealistic Poses:** Are hand/finger positions physically impossible for a real human?
→ If finger count is wrong: Maximum score = 35

---
### 4. PHYSICS & SPATIAL ANOMALIES (物理空间异常) - CRITICAL
* **Interaction Violations:** When a person touches/kicks/catches an object, does the object respond realistically?
* **Position Relationship:** Is the spatial relationship between person and objects physically impossible?
* **Gravity Violations:** Do objects float, fall wrong, or defy gravity?
* **Clipping/Penetration:** Do objects pass through bodies or other objects?
* **Sliding/Moonwalking:** Are feet moving but body stationary, or vice versa?
→ If physics clearly wrong: Maximum score = 45

---
### 5. OBJECT ANOMALIES (物体异常) - CRITICAL
* **Shape Deformation:** Are objects severely distorted compared to their real-world counterparts?
* **Unrealistic Form:** Do objects look completely different from what they should be in reality?
* **Scale Inconsistency:** Are relative sizes between objects, or between objects and people, completely wrong?
  (e.g., a person holding a football that's the size of a house, or a car smaller than a person's hand)
* **Sudden Morphing:** Do objects change shape, size, or appearance between frames?
→ If severe object issues found: Maximum score = 45

---
### 6. PERSPECTIVE & VISUAL CONSISTENCY (视角一致性) - CRITICAL
* **Inconsistent Angles:** Do multiple objects appear to be viewed from completely different camera angles?
* **Perspective Conflicts:** Is there a mismatch in vanishing points or viewing perspectives within the same scene?
* **Depth Inconsistency:** Do objects at similar distances appear at different scales?
→ If severe perspective issues found: Maximum score = 50

---
### 7. TEMPORAL STABILITY (时序稳定性)
* **Flickering:** Does the background or subject texture flicker rapidly?
* **Identity Drift:** Does a person's face/appearance change between frames?
* **Background Boiling:** Do static elements (walls, trees) move unnaturally?

---

**Scoring Standards (STRICT):**
* **85-100:** Near perfect. No noticeable issues. Realistic physics, correct anatomy, readable text.
* **70-84:** Minor issues only. Slight imperfections that don't break immersion.
* **60-69:** Borderline PASS. Noticeable but tolerable issues.
* **40-59 (FAIL):** Clear problems. Wrong finger count, minor physics violations, text errors.
* **20-39 (SEVERE FAIL):** Major issues. Extra limbs, severe deformation, impossible physics.
* **0-19 (CRITICAL FAIL):** Multiple severe issues. Unwatchable quality.

**SCORING RULES:**
- Multiple issues = multiply penalties (e.g., text + anatomy issues = even lower score)
- Any CRITICAL issue = automatic FAIL (score < 60)

**Output Format (JSON Only):**
{
  "score": [Integer 0-100],
  "result": "[PASS/FAIL]",
  "primary_defect": "[Text/Anatomy/Fingers/Physics/Objects/Perspective/Stability/None]",
  "detected_issues": {
    "text_issues": "Description or null",
    "anatomy_issues": "Description or null", 
    "finger_issues": "Description or null",
    "physics_issues": "Description or null",
    "object_issues": "Description or null",
    "perspective_issues": "Description or null"
  },
  "time_stamps_of_failure": ["00:02", "00:04"],
  "detailed_reason": "Comprehensive description of all issues found"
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
            model="gemini-3-pro-preview",  # 使用 Pro 模型，推理能力更强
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
