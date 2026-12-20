import os, requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
st.set_page_config(page_title="CareerPath AI", page_icon="🎯", layout="centered")

# ---------- Sidebar: backend status ----------
with st.sidebar:
    st.header("⚙️ System status")
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=5).json()
        info = requests.get(f"{BACKEND_URL}/model-info", timeout=5).json()
        st.success("Backend online ✅")
        st.caption(f"Model v{info['version']} · accuracy {info['accuracy']:.0%}")
    except Exception:
        st.error("Backend offline ❌")
        st.stop()

st.title("🎯 CareerPath AI")
st.write("Check your placement chances and get personalised AI advice.")

# ---------- Input form ----------
with st.form("profile"):
    c1, c2 = st.columns(2)
    cgpa = c1.slider("CGPA", 4.0, 10.0, 7.5, 0.1)
    communication = c2.slider("Communication (self-rating)", 1.0, 10.0, 6.5, 0.5)
    internships = c1.number_input("Internships", 0, 10, 1)
    projects = c2.number_input("Projects", 0, 20, 2)
    certifications = c1.number_input("Certifications", 0, 20, 1)
    goal = c2.text_input("Dream role", "software engineer")
    want_advice = st.checkbox("Also get AI career advice (uses the LLM)", value=True)
    submitted = st.form_submit_button("🔮 Analyse my profile", type="primary")

if submitted:
    profile = {"cgpa": cgpa, "internships": internships, "projects": projects,
               "communication": communication, "certifications": certifications}
    with st.spinner("Asking the backend..."):
        try:
            if want_advice:
                r = requests.post(f"{BACKEND_URL}/advice", json={**profile, "goal": goal}, timeout=60)
                r.raise_for_status()
                pred, advice = r.json()["prediction"], r.json()["advice"]
            else:
                r = requests.post(f"{BACKEND_URL}/predict", json=profile, timeout=30)
                r.raise_for_status()
                pred, advice = r.json(), None
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    st.metric("Placement chance", f"{pred['probability']:.0%}")
    st.progress(pred["probability"])
    (st.success if pred["placed"] else st.warning)(
        "Great profile! Keep it up 🚀" if pred["placed"] else "Some work needed, but you can get there 💪")
    if advice:
        st.subheader("🧭 Your AI action plan")
        st.markdown(advice)
