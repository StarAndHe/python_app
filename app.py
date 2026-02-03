import streamlit as st
import base64
import time
import concurrent.futures
from api_client import generate_chat_content, generate_video, check_video_status, score_video
from PIL import Image
import io

st.set_page_config(page_title="Gemini Image & Video App", layout="wide")

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def get_image_base64(uploaded_file):
    if uploaded_file is not None:
        bytes_data = uploaded_file.getvalue()
        return base64.b64encode(bytes_data).decode('utf-8')
    return None

# Sidebar for navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Choose Mode", ["Video Scoring", "Chat & Image Gen", "Video Generation"], index=0)

if app_mode == "Chat & Image Gen":
    st.title("Gemini 3 Pro Chat & Image Preview")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "images" in message:
                for img_data in message["images"]:
                    st.image(img_data)

    # Input area
    prompt = st.chat_input("What is up?")
    uploaded_file = st.sidebar.file_uploader("Upload an image (optional)", type=["png", "jpg", "jpeg", "webp"])

    if prompt:
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
            if uploaded_file:
                st.image(uploaded_file)
        
        # Add user message to chat history
        user_msg = {"role": "user", "content": prompt}
        image_base64 = None
        if uploaded_file:
            image_base64 = get_image_base64(uploaded_file)
            user_msg["images"] = [uploaded_file.getvalue()] # Store bytes for display
        
        st.session_state.messages.append(user_msg)

        # Call API
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = generate_chat_content(prompt, image_base64)
                    
                    # Process response
                    full_response_text = ""
                    response_images = []
                    
                    if response.candidates and response.candidates[0].content.parts:
                        for part in response.candidates[0].content.parts:
                            if part.text:
                                full_response_text += part.text
                            if part.inline_data:
                                # Handle image
                                img_bytes = part.inline_data.data
                                response_images.append(img_bytes)
                                st.image(img_bytes, caption="Generated Image")
                    
                    if full_response_text:
                        st.markdown(full_response_text)
                    
                    # Add assistant response to chat history
                    assistant_msg = {"role": "assistant", "content": full_response_text}
                    if response_images:
                        assistant_msg["images"] = response_images
                    st.session_state.messages.append(assistant_msg)

                except Exception as e:
                    st.error(f"An error occurred: {e}")

elif app_mode == "Video Generation":
    st.title("Veo 3.1 Video Generation")

    prompt = st.text_area("Enter prompt for video generation", height=100)
    uploaded_file = st.file_uploader("Upload an image (optional)", type=["png", "jpg", "jpeg", "webp"])
    aspect_ratio = st.selectbox("Aspect Ratio", ["16:9", "9:16", "1:1"], index=0)
    
    if st.button("Generate Video"):
        if not prompt:
            st.warning("Please enter a prompt.")
        else:
            with st.spinner("Submitting video generation task..."):
                try:
                    image_base64 = get_image_base64(uploaded_file)
                    result = generate_video(prompt, image_base64, aspect_ratio)
                    
                    if "name" in result:
                        operation_name = result["name"]
                        st.success(f"Task submitted! Operation ID: {operation_name}")
                        st.session_state.current_operation = operation_name
                    elif "error" in result:
                        st.error(f"Error: {result['error']}")
                    else:
                        st.error("Unknown response format")
                        st.json(result)
                        
                except Exception as e:
                    st.error(f"An error occurred: {e}")

    # Status checking area
    if "current_operation" in st.session_state:
        st.divider()
        st.subheader("Current Task Status")
        operation_name = st.session_state.current_operation
        st.code(operation_name)
        
        if st.button("Check Status"):
            with st.spinner("Checking status..."):
                try:
                    status_data = check_video_status(operation_name)
                    
                    if status_data.get("done"):
                        if "error" in status_data:
                            st.error(f"Task failed: {status_data['error']}")
                        else:
                            st.success("Video generation completed!")
                            
                            # Extract video
                            # Logic adapted from Next.js route
                            videos_found = False
                            
                            # Check response.videos (Veo 3.1 format)
                            if "response" in status_data and "videos" in status_data["response"]:
                                for video in status_data["response"]["videos"]:
                                    if "bytesBase64Encoded" in video:
                                        video_bytes = base64.b64decode(video["bytesBase64Encoded"])
                                        st.video(video_bytes)
                                        videos_found = True
                            
                            # Check predictions (fallback)
                            if not videos_found:
                                predictions = status_data.get("response", {}).get("predictions") or status_data.get("predictions")
                                if predictions:
                                    for prediction in predictions:
                                        if "bytesBase64Encoded" in prediction:
                                            video_bytes = base64.b64decode(prediction["bytesBase64Encoded"])
                                            st.video(video_bytes)
                                            videos_found = True
                            
                            if not videos_found:
                                st.warning("Task marked as done but no video found in response.")
                                st.json(status_data)
                                
                    else:
                        st.info("Task is still processing...")
                        if "metadata" in status_data:
                            st.json(status_data["metadata"])
                            
                except Exception as e:
                    st.error(f"Error checking status: {e}")

elif app_mode == "Video Scoring":
    st.title("🎬 AI 视频质量评分")
    st.markdown("""
    上传视频文件，使用 Gemini AI 模型对视频质量进行评分。
    
    **评分标准：**
    - **85-100**: 稳定、一致，物理正确，仅有轻微瑕疵
    - **60-84 (PASS)**: 可观看，有轻微背景闪烁或小问题
    - **0-59 (FAIL)**: 严重畸形、物理滑步或乱码文字
    """)
    
    # 初始化 session state
    if "scoring_results" not in st.session_state:
        st.session_state.scoring_results = []
    if "scoring_in_progress" not in st.session_state:
        st.session_state.scoring_in_progress = False
    if "uploaded_videos_data" not in st.session_state:
        st.session_state.uploaded_videos_data = []
    
    # 视频上传区域
    st.subheader("📤 上传视频")
    uploaded_files = st.file_uploader(
        "选择要评分的视频文件（支持批量上传）",
        type=["mp4", "webm", "mov", "avi", "mkv"],
        accept_multiple_files=True,
        key="video_uploader"
    )
    
    # 显示已上传的视频列表
    if uploaded_files:
        st.write(f"已选择 **{len(uploaded_files)}** 个视频文件：")
        cols = st.columns(min(len(uploaded_files), 4))
        for idx, file in enumerate(uploaded_files):
            with cols[idx % 4]:
                st.write(f"📹 {file.name}")
                st.caption(f"大小: {file.size / 1024 / 1024:.2f} MB")
    
    # 并发数设置（固定为100，不在页面显示）
    max_workers = 100
    
    # 开始评分按钮
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        start_scoring = st.button("🚀 开始打分", type="primary", disabled=not uploaded_files)
    with col2:
        rescore_all = st.button("🔄 重新打分", disabled=not st.session_state.scoring_results)
    with col3:
        if st.button("🗑️ 清除结果"):
            st.session_state.scoring_results = []
            st.session_state.uploaded_videos_data = []
            st.rerun()
    
    # 评分逻辑
    should_score = False
    videos_data = []
    
    if start_scoring and uploaded_files:
        st.session_state.scoring_results = []
        st.session_state.scoring_in_progress = True
        should_score = True
        
        # 保存上传的视频数据（用于后续显示和重新评分）
        for file in uploaded_files:
            videos_data.append({
                "name": file.name,
                "bytes": file.read(),
                "type": file.type
            })
        st.session_state.uploaded_videos_data = videos_data
    
    elif rescore_all and st.session_state.uploaded_videos_data:
        st.session_state.scoring_results = []
        st.session_state.scoring_in_progress = True
        should_score = True
        videos_data = st.session_state.uploaded_videos_data
    
    if should_score and videos_data:
        
        st.divider()
        st.subheader("⏳ 评分进度")
        
        # 进度条
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 结果展示区域
        results_container = st.container()
        
        # 使用线程池并发评分（最大100并发）
        completed_count = 0
        total_count = len(videos_data)
        actual_workers = min(max_workers, total_count)  # 实际并发数不超过视频数量
        
        def score_single_video(video_info):
            """单个视频评分任务"""
            result = score_video(video_info["bytes"], video_info["name"])
            result["video_bytes"] = video_info["bytes"]
            result["video_type"] = video_info["type"]
            return result
        
        # 使用 ThreadPoolExecutor 并发执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=actual_workers) as executor:
            # 提交所有任务
            future_to_video = {
                executor.submit(score_single_video, video): video 
                for video in videos_data
            }
            
            # 实时获取完成的结果
            for future in concurrent.futures.as_completed(future_to_video):
                video = future_to_video[future]
                try:
                    result = future.result()
                    st.session_state.scoring_results.append(result)
                    completed_count += 1
                    
                    # 更新进度
                    progress = completed_count / total_count
                    progress_bar.progress(progress)
                    status_text.text(f"已完成: {completed_count}/{total_count} 个视频")
                    
                except Exception as e:
                    completed_count += 1
                    error_result = {
                        "filename": video["name"],
                        "status": "error",
                        "error": str(e),
                        "video_bytes": video["bytes"],
                        "video_type": video["type"]
                    }
                    st.session_state.scoring_results.append(error_result)
                    progress_bar.progress(completed_count / total_count)
        
        st.session_state.scoring_in_progress = False
        status_text.text(f"✅ 全部完成! 共评分 {total_count} 个视频")
        st.rerun()  # 刷新页面以显示所有结果
    
    # 显示评分结果
    if st.session_state.scoring_results:
        st.divider()
        st.subheader("📊 评分结果")
        
        # 统计信息
        results = st.session_state.scoring_results
        passed = sum(1 for r in results if r.get("result") == "PASS")
        failed = sum(1 for r in results if r.get("result") == "FAIL")
        errors = sum(1 for r in results if r.get("status") == "error")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("总数", len(results))
        with col2:
            st.metric("通过 ✅", passed, delta=None)
        with col3:
            st.metric("未通过 ❌", failed, delta=None)
        with col4:
            st.metric("错误 ⚠️", errors, delta=None)
        
        st.divider()
        
        # 详细结果展示
        for idx, result in enumerate(results):
            with st.container():
                col_video, col_result = st.columns([1, 1])
                
                with col_video:
                    st.markdown(f"### 📹 {result.get('filename', 'Unknown')}")
                    # 显示视频
                    if "video_bytes" in result:
                        st.video(result["video_bytes"])
                
                with col_result:
                    if result.get("status") == "error":
                        st.error(f"❌ 评分失败: {result.get('error', 'Unknown error')}")
                    else:
                        score = result.get("score", 0)
                        pass_fail = result.get("result", "UNKNOWN")
                        
                        # 根据分数显示不同颜色
                        if score >= 85:
                            st.success(f"🏆 评分: **{score}** / 100")
                        elif score >= 60:
                            st.info(f"✅ 评分: **{score}** / 100")
                        else:
                            st.error(f"❌ 评分: **{score}** / 100")
                        
                        # 显示结果标签
                        if pass_fail == "PASS":
                            st.markdown("**结果:** :green[PASS ✓]")
                        else:
                            st.markdown("**结果:** :red[FAIL ✗]")
                        
                        # 显示主要缺陷
                        primary_defect = result.get("primary_defect", "None")
                        st.markdown(f"**主要问题:** {primary_defect}")
                        
                        # 显示问题时间点
                        timestamps = result.get("time_stamps_of_failure", [])
                        if timestamps and timestamps != ["None"]:
                            st.markdown(f"**问题时间点:** {', '.join(timestamps)}")
                        
                        # 显示详细原因
                        reason = result.get("detailed_reason", "")
                        if reason:
                            st.markdown(f"**详细原因:** {reason}")
                
                st.divider()
