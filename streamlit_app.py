"""PulseLens - camera-based heart-rate estimation with Responsible AI built in.

Run:  streamlit run streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="PulseLens: camera heart rate", page_icon=":material/favorite:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/live.py", title="Live measurement", icon=":material/favorite:", default=True,
                help="Measure your heart rate from the webcam in real time, with face enhancement, "
                     "signal-quality checks and a live pulse waveform."),
        st.Page("app_pages/video.py", title="Analyze a video", icon=":material/movie:",
                help="Upload a face video, or generate a synthetic test video with a known heart rate, "
                     "and get a BPM timeline. Works without a webcam."),
        st.Page("app_pages/responsible_ai.py", title="Responsible AI", icon=":material/verified_user:",
                help="Evaluation results for accuracy, skin-tone fairness, hallucination, privacy, "
                     "differential privacy and machine unlearning."),
        st.Page("app_pages/privacy_data.py", title="Privacy & my data", icon=":material/shield_person:",
                help="See what is stored about you, delete it with verified machine unlearning, and "
                     "view differentially private community statistics."),
        st.Page("app_pages/guide.py", title="How it works", icon=":material/menu_book:",
                help="The rPPG pipeline explained, tips for an accurate reading, and setup steps."),
    ],
    position="top",
)
page.run()
