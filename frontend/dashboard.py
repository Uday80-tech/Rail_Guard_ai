import streamlit as st
import requests 
import streamlit.components.v1 as components

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Railguard AI",
    page_icon="🚆",
    layout="wide"
)

if "processing_started" not in st.session_state:
    st.session_state.processing_started = False

try:
    status_response = requests.get(
        f"{API_URL}/video/status",
        timeout=3
    )

    if status_response.ok:
        st.session_state.processing_started = (
            status_response.json()["is_running"]
        )

except requests.exceptions.RequestException:
    st.warning("Unable to connect to FastAPI.")
    

st.title("🚆 RailGuard AI")
st.subheader("Railway Platform Safety Monitoring System")

st.divider()

# Divide dashboard into two vertical sections
left_col, right_col = st.columns([1.5, 1])

# LEFT SIDE: Video Feed
with left_col:
    st.header("📹 Live Video Feed")

    if st.session_state.processing_started:

        components.html(
            f"""
            <div style="
                width:100%;
                aspect-ratio:16/9;
                background:#111;
                overflow:hidden;
                border-radius:10px;
            ">
                <img
                    src="{API_URL}/video/feed"
                    style="
                        width:100%;
                        height:100%;
                        object-fit:contain;
                    "
                />
            </div>
            """,
            height=450
        )
    else:
        st.info("Upload a video or start your camera to begin monitoring.")
        
    
# RIGHT SIDE: Railway Safety Overview
with right_col:
    st.header("🚦 Railway Safety Overview")

    train_box = st.empty()
    safe_box = st.empty()
    danger_box = st.empty()
    total_box = st.empty()
    alert_box = st.empty()

    train_box.metric("🚆 Train Status", "Stopped")
    safe_box.metric("🟢 Safe Zone Passengers", 0)
    danger_box.metric("🔴 Danger Zone Passengers", 0)
    total_box.metric("👥 Total Passengers", 0)
    

# VIDEO SOURCE SECTION
st.divider()
st.header("🎥 Video Source")

video_source = st.radio(
    "Choose video input:",
    ["Upload Video", "Live Camera"],
    horizontal=True
)

if video_source == "Upload Video":

    uploaded_file = st.file_uploader(
        "Upload railway video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    # Upload button always visible
    if st.button("Upload", key="upload_process"):

        if uploaded_file is None:
            st.warning("Please select a video first.")

        else:
            try:
                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                upload_response = requests.post(
                    f"{API_URL}/video/upload",
                    files=files,
                    timeout=120
                )

                if upload_response.ok:

                    st.success("Video uploaded successfully!")

                    start_response = requests.post(
                        f"{API_URL}/video/start",
                        timeout=30
                    )

                    if start_response.ok:
                        st.success("Video processing started!")
                        st.session_state.processing_started = True
                        st.rerun()

                    else:
                        st.error("Unable to start video processing")
                        st.code(start_response.text)

                else:
                    st.error("Video upload failed")
                    st.code(upload_response.text)

            except requests.exceptions.RequestException as e:
                st.error(f"Backend connection error: {e}")

    # Stop button always visible
    if st.button("Stop", key="stop_processing"):

        try:
            response = requests.post(
                f"{API_URL}/video/stop",
                timeout=5
            )

            if response.ok:
                st.session_state.processing_started = False
                st.success("Stop signal sent!")
                st.rerun()

            else:
                st.error(response.text)

        except requests.exceptions.RequestException as e:
            st.error(f"Backend connection error: {e}")


elif video_source == "Live Camera":

    if st.button("Live Camera"):

        try:
            response = requests.post(
                f"{API_URL}/camera/start",
                timeout=5
            )

            if response.ok:
                st.session_state.processing_started = True
                st.success("Live camera started!")
                st.rerun()

            else:
                st.error(response.text)

        except requests.exceptions.RequestException as e:
            st.error(f"Backend connection error: {e}")

    if st.button("stop"):

        try:
            response = requests.post(
                f"{API_URL}/video/stop",
                timeout=5
            )

            if response.ok:
                st.session_state.processing_started = False
                st.success("Stop signal sent!")
                st.rerun()

            else:
                st.error(response.text)

        except requests.exceptions.RequestException as e:
            st.error(f"Backend connection error: {e}")
   

if st.session_state.processing_started:

    @st.fragment(run_every="1s")
    def update_dashboard():

        if not st.session_state.processing_started:
            return

        try:
            response = requests.get(
                f"{API_URL}/stats",
                timeout=3
            )

            
            if response.ok:
                stats = response.json()

                train_box.metric(
                    "🚆 Train Status",
                    stats["train_status"]
                )

                safe_box.metric(
                    "🟢 Safe Zone Passengers",
                    stats["safe_count"]
                )

                danger_box.metric(
                    "🔴 Danger Zone Passengers",
                    stats["danger_count"]
                )

                total_box.metric(
                    "👥 Total Passengers",
                    stats["total_passengers"]
                )

                danger_ids = stats.get("danger_persons" ,[])

                if danger_ids:
                    alert_box.error(
                        "⚠️ Danger Zone Alert! Person IDs: "
                        + ", ".join(map(str, danger_ids))
                    )
                else:
                    alert_box.success("No persons in danger zone")

        except requests.exceptions.RequestException as e:
            st.warning(f"Backend connection error: {e}")    
            
    update_dashboard()