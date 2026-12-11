import streamlit as st

from app_shared import DISCLAIMER

st.title("How it works")
st.caption(DISCLAIMER)

st.markdown("""
**Remote photoplethysmography (rPPG)** measures your pulse without touching you. With every heartbeat, the
volume of blood in the skin of your face changes very slightly, which changes how much green, red and blue
light the skin absorbs. A webcam can pick up these changes (about 0.1-1% of brightness), and signal
processing turns them into a heart rate.
""")

st.mermaid_chart("""
flowchart TB
    subgraph P["1. Perception path: enhanced image"]
        direction LR
        A[Webcam frame] --> B[Face enhancement<br/>white balance, gamma,<br/>denoise, CLAHE] --> C[Face tracking<br/>detector + optical flow] --> D[Adaptive skin<br/>model]
    end
    subgraph S["2. Signal path: raw pixels"]
        direction LR
        E[Skin-weighted colour<br/>forehead, cheeks] --> F[POS + CHROM<br/>+ GREEN] --> G[SNR-weighted<br/>fusion] --> H{Quality<br/>gate}
        H -- reliable --> I[BPM with<br/>95% interval]
        H -- unreliable --> J[Abstain and<br/>say why]
    end
    P -- "face box + skin weights" --> S
""", alt="Pipeline from webcam frame through enhancement, tracking, skin modelling, pulse extraction, "
         "fusion and the quality gate to a displayed heart rate or an abstention")

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/auto_fix_high: Signal-safe face enhancement")
        st.markdown(
            "The enhanced image makes the face **visible** to the detector and the skin segmenter in dim, "
            "back-lit or colour-cast light, for every skin tone. The pulse itself is read from the **raw** "
            "pixels, because nonlinear enhancement (CLAHE, gamma) distorts the tiny colour changes the "
            "pulse is made of. The evaluation proves this choice: feeding enhanced pixels into the signal "
            "multiplies the error.")
with c2:
    with st.container(border=True, height="stretch"):
        st.markdown("#### :material/neurology: Knowing when not to answer")
        st.markdown(
            "A frequency spectrum always has a highest peak, even for a photo. A learned quality gate scores "
            "every 10-second window using SNR, peak clarity, agreement between face regions, motion, "
            "brightness, over-exposure and a **pulse-colour signature** (green changes most in real blood "
            "pulsations; lamp flicker and head bobbing change all colours equally). If it is not confident, "
            "the app says why instead of showing a number.")

st.subheader("Tips for an accurate reading")
st.markdown("""
- **Light from the front**: face a window or a desk lamp. Avoid strong light behind you.
- **Stay still** and breathe normally for 15 seconds. Talking and nodding add noise.
- **Uncover your forehead and cheeks** (hair, a hat or a hand over them reduce the signal).
- **Distance** of about 40-70 cm; your face should fill a good part of the frame.
- **Close other apps** that use the camera (Teams, Zoom, the Camera app).
- Compare with a smartwatch or pulse oximeter on the *Live measurement* page.
""")

st.subheader("Setup on a Windows laptop")
st.markdown("Run these in PowerShell, in the project folder (see `README.md` for details):")
st.code("""py -3.12 -m venv .venv
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py""", language="powershell")
st.markdown("Or double-click `run_app.bat`. To re-run the Responsible AI evaluation:")
st.code(".venv\\Scripts\\python.exe -m evaluation.run_evaluation", language="powershell")

st.subheader("References")
st.markdown("""
- Verkruysse, Svaasand & Nelson (2008). Remote plethysmographic imaging using ambient light. *Optics Express*.
- de Haan & Jeanne (2013). Robust pulse rate from chrominance-based rPPG (CHROM). *IEEE TBME*.
- Wang, den Brinker, Stuijk & de Haan (2017). Algorithmic principles of remote PPG (POS). *IEEE TBME*.
- Nowara, McDuff & Veeraraghavan (2020). A meta-analysis of the impact of skin type and gender on non-contact photoplethysmography measurements. *CVPR Workshops*.
- Bourtoule et al. (2021). Machine Unlearning (SISA). *IEEE S&P*.
- Abadi et al. (2016). Deep Learning with Differential Privacy. *ACM CCS*. Mironov (2017). Renyi Differential Privacy. *IEEE CSF*.
""")
