import os
import json
import base64
import requests
from google.auth import default
from google.auth.transport.requests import Request
from google import genai
from google.genai import types
from dotenv import load_dotenv
from openai import OpenAI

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

# Gemini 3 Pro 视频评分专用 Prompt
GEMINI_VIDEO_SCORING_PROMPT = """
**Role:** You are an AI Video Quality Assurance Specialist evaluating video outputs from AI generation models.

**Important Context:** These videos are **advertising creative assets** intended for digital ad campaigns and social media marketing. The primary goal is visual impact and engagement — as long as the overall effect looks good and grabs attention, that's what matters most. 

**Evaluation Philosophy:**
- Be **pragmatic, not perfectionist**. Minor imperfections are completely acceptable if they don't distract the average viewer.
- Focus on the **overall impression**. If the video looks professional and appealing at first glance, it's likely good enough.
- Only flag issues that are **obviously noticeable** to a casual viewer. Subtle artifacts that require frame-by-frame analysis should be ignored.
- Remember: viewers scroll fast. If an issue wouldn't make someone stop and think "something's wrong", it's not worth penalizing.
- When in doubt, lean toward PASS. A slightly imperfect but visually engaging ad is better than no ad at all.

**Goal:** Detect specific video artifacts and assign a quality score (0-100). The threshold for PASS is 60. Only fail videos with clearly visible, distracting issues that would hurt ad performance.

**Input Analysis Instructions:**
Watch the ENTIRE video from start to finish and analyze it holistically, looking for the following critical flaws:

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
→ If extra limbs or missing parts found: Maximum score = 60

---
### 3. HAND & FINGER ANOMALIES (手指异常) - CRITICAL  
* **Wrong Finger Count:** Does any hand have MORE or FEWER than 5 fingers? COUNT CAREFULLY!
* **Finger Deformation:** Are fingers bent at impossible angles, fused together, or twisted?
* **Finger Dislocation:** Are fingers disconnected from the hand or in wrong positions?
* **Unrealistic Poses:** Are hand/finger positions physically impossible for a real human?
→ If finger count is wrong: Maximum score = 60

---
### 4. PHYSICS & SPATIAL ANOMALIES (物理空间异常) - CRITICAL
* **Interaction Violations:** When a person touches/kicks/catches an object, does the object respond realistically?
* **Position Relationship:** Is the spatial relationship between person and objects physically impossible?
* **Gravity Violations:** Do objects defy gravity?
* **Clipping/Penetration:** Do objects pass through bodies or other objects?
* **Sliding/Moonwalking:** Are feet moving but body stationary, or vice versa?
→ If physics clearly wrong: Maximum score = 60

---
### 5. OBJECT ANOMALIES (物体异常) - CRITICAL
* **Shape Deformation:** Are objects severely distorted compared to their real-world counterparts?
* **Unrealistic Form:** Do objects look completely different from what they should be in reality?
* **Scale Inconsistency:** Are relative sizes between objects, or between objects and people, completely wrong?
  (e.g., a person holding a football that's the size of a house, or a car smaller than a person's hand)
* **Sudden Morphing:** Do objects change shape, size, or appearance between frames?
→ If severe object issues found: Maximum score = 60

---
### 6. PERSPECTIVE & VISUAL CONSISTENCY (视角一致性) - CRITICAL
* **Inconsistent Angles:** Do multiple objects appear to be viewed from completely different camera angles?
* **Perspective Conflicts:** Is there a mismatch in vanishing points or viewing perspectives within the same scene?
* **Depth Inconsistency:** Do objects at similar distances appear at different scales?
→ If severe perspective issues found: Maximum score = 60

---
### 7. TEMPORAL STABILITY (时序稳定性)
* **Flickering:** Does the background or subject texture flicker rapidly?
* **Identity Drift:** Does a person's face/appearance change between frames?
* **Background Boiling:** Do static elements (walls, trees) move unnaturally?

---

**Scoring Standards (For Advertising Creatives):**
* **85-100:** Excellent quality. No noticeable issues. Ready for premium ad placements.
* **70-84:** Good quality. Very minor imperfections that won't affect ad performance.
* **65-69:** Acceptable quality. Minor issues present but overall effect is solid. Safe to use.
* **60-64 (BORDERLINE PASS - FLAG FOR REVIEW):** Has minor issues that are not immediately obvious, but the overall visual effect is still good. These videos PASS but should be flagged for human reviewer attention as they may need a second look.
* **55-59 (BORDERLINE FAIL - CONSIDER MANUAL REVIEW):** Has somewhat noticeable issues, BUT the overall advertising appeal and visual impact remain decent. These videos technically FAIL but are close to the threshold — human reviewers may choose to approve them if the creative concept is strong.
* **40-54 (FAIL):** Clear, distracting problems that would hurt ad performance. Viewers would likely notice something is wrong.
* **20-39 (SEVERE FAIL):** Major issues. Extra limbs, severe deformation, impossible physics. Unusable.
* **0-19 (CRITICAL FAIL):** Multiple severe issues. Completely unwatchable.

**SCORING RULES:**
- For advertising use, prioritize overall visual impact over technical perfection
- Use 60-64 range for "minor issues but looks good overall" — these need human review
- Use 55-59 range for "noticeable issues but still has advertising appeal" — borderline cases for manual decision
- Multiple severe issues = lower score
- Obviously broken visuals (extra limbs, garbled text, physics violations) = automatic FAIL (< 55)

**Output Format (JSON Only):**
{
  "score": [Integer 0-100],
  "result": "[PASS/FAIL]",
  "needs_review": [Boolean - true if score is 55-64],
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

# Kimi K2.5 视频评分专用 Prompt
KIMI_VIDEO_SCORING_PROMPT = """
**Role:** You are an extremely strict AI Video Quality Assurance Specialist. You are evaluating raw video outputs from an AI model. Be highly critical and look for ANY deviation from reality.

**Goal:** Detect specific video artifacts and assign a quality score (0-100). The threshold for PASS is 60. If you find ANY of the critical issues below, the video MUST FAIL.

**Input Analysis Instructions:**
Watch the ENTIRE video from start to finish and analyze it holistically, looking for the following critical flaws:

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
→ If extra limbs or missing parts found: Maximum score = 60

---
### 3. HAND & FINGER ANOMALIES (手指异常) - CRITICAL  
* **Wrong Finger Count:** Does any hand have MORE or FEWER than 5 fingers? COUNT CAREFULLY!
* **Finger Deformation:** Are fingers bent at impossible angles, fused together, or twisted?
* **Finger Dislocation:** Are fingers disconnected from the hand or in wrong positions?
* **Unrealistic Poses:** Are hand/finger positions physically impossible for a real human?
→ If finger count is wrong: Maximum score = 60

---
### 4. PHYSICS & SPATIAL ANOMALIES (物理空间异常) - CRITICAL
* **Interaction Violations:** When a person touches/kicks/catches an object, does the object respond realistically?
* **Position Relationship:** Is the spatial relationship between person and objects physically impossible?
* **Gravity Violations:** Do objects defy gravity?
* **Clipping/Penetration:** Do objects pass through bodies or other objects?
* **Sliding/Moonwalking:** Are feet moving but body stationary, or vice versa?
→ If physics clearly wrong: Maximum score = 60

---
### 5. OBJECT ANOMALIES (物体异常) - CRITICAL
* **Shape Deformation:** Are objects severely distorted compared to their real-world counterparts?
* **Unrealistic Form:** Do objects look completely different from what they should be in reality?
* **Scale Inconsistency:** Are relative sizes between objects, or between objects and people, completely wrong?
  (e.g., a person holding a football that's the size of a house, or a car smaller than a person's hand)
* **Sudden Morphing:** Do objects change shape, size, or appearance between frames?
→ If severe object issues found: Maximum score = 60

---
### 6. PERSPECTIVE & VISUAL CONSISTENCY (视角一致性) - CRITICAL
* **Inconsistent Angles:** Do multiple objects appear to be viewed from completely different camera angles?
* **Perspective Conflicts:** Is there a mismatch in vanishing points or viewing perspectives within the same scene?
* **Depth Inconsistency:** Do objects at similar distances appear at different scales?
→ If severe perspective issues found: Maximum score = 60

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
* **40-59 (FAIL):** Clear problems. Severe physics anomalies, text errors.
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
            types.Part.from_text(text=GEMINI_VIDEO_SCORING_PROMPT)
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


# ============ Kimi K2.5 视频评分 API ============

def get_video_extension(filename: str) -> str:
    """从文件名获取视频扩展名"""
    # 确保文件名是 unicode 字符串
    if isinstance(filename, bytes):
        filename = filename.decode('utf-8')
    
    ext = os.path.splitext(filename)[1].lower().lstrip('.')
    # 映射常见扩展名
    ext_map = {
        'mp4': 'mp4',
        'webm': 'webm',
        'mov': 'mov',
        'avi': 'avi',
        'mkv': 'x-matroska',
        'flv': 'x-flv',
        'mpg': 'mpg',
        'mpeg': 'mpeg',
        'wmv': 'wmv',
        '3gp': '3gpp',
        '3gpp': '3gpp'
    }
    return ext_map.get(ext, 'mp4')


def score_video_with_kimi(video_bytes: bytes, filename: str = "video.mp4") -> dict:
    """
    使用 Kimi K2.5 模型对视频进行评分
    
    Args:
        video_bytes: 视频文件的二进制内容
        filename: 视频文件名
        
    Returns:
        包含评分结果的字典，包括 reasoning_content（推理过程）
    """
    try:
        # 确保文件名是正确的字符串
        if isinstance(filename, bytes):
            filename = filename.decode('utf-8')
        
        # 获取 API Key
        api_key = os.environ.get("MOONSHOT_API_KEY")
        if not api_key:
            return {
                "filename": filename,
                "status": "error",
                "error": "MOONSHOT_API_KEY environment variable not set"
            }
        
        # 初始化 OpenAI 兼容客户端
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.moonshot.cn/v1"
        )
        
        # 获取视频扩展名并构建 base64 data URL
        video_ext = get_video_extension(filename)
        video_base64 = base64.b64encode(video_bytes).decode('ascii')
        video_url = f"data:video/{video_ext};base64,{video_base64}"
        
        # 构建请求消息
        messages = [
            {
                "role": "system",
                "content": KIMI_VIDEO_SCORING_PROMPT
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {
                            "url": video_url
                        }
                    },
                    {
                        "type": "text",
                        "text": "Please analyze this video and provide a quality score based on the evaluation criteria."
                    }
                ]
            }
        ]
        
        # 调用 Kimi K2.5 API（流式响应）
        response = client.chat.completions.create(
            model="kimi-k2.5",
            messages=messages,
            stream=True
        )
        
        # 收集流式响应
        reasoning_content = ""
        final_content = ""
        
        for chunk in response:
            if chunk.choices and len(chunk.choices) > 0:
                choice = chunk.choices[0]
                if choice.delta:
                    # 收集推理内容
                    if hasattr(choice.delta, "reasoning_content") and choice.delta.reasoning_content:
                        reasoning_content += choice.delta.reasoning_content
                    # 收集最终内容
                    if choice.delta.content:
                        final_content += choice.delta.content
        
        # 尝试解析 JSON 结果
        if final_content:
            try:
                # 清理可能的 markdown 代码块标记
                content_to_parse = final_content.strip()
                if content_to_parse.startswith("```json"):
                    content_to_parse = content_to_parse[7:]
                if content_to_parse.startswith("```"):
                    content_to_parse = content_to_parse[3:]
                if content_to_parse.endswith("```"):
                    content_to_parse = content_to_parse[:-3]
                content_to_parse = content_to_parse.strip()
                
                result = json.loads(content_to_parse)
                result["filename"] = filename
                result["status"] = "success"
                result["reasoning_content"] = reasoning_content
                return result
            except json.JSONDecodeError:
                return {
                    "filename": filename,
                    "status": "error",
                    "error": "Failed to parse JSON response",
                    "raw_response": final_content,
                    "reasoning_content": reasoning_content
                }
        else:
            return {
                "filename": filename,
                "status": "error",
                "error": "No response content from model",
                "reasoning_content": reasoning_content
            }
            
    except Exception as e:
        return {
            "filename": filename,
            "status": "error",
            "error": str(e)
        }
