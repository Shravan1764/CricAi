import streamlit as st
import tempfile
import os
from analyzer import CricketAnalyzer

st.set_page_config(
    page_title="CricAI - Cricket Technique Analyzer",
    page_icon="🏏",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .shot-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        border-left: 4px solid #1B5E20;
    }
    .score-big {
        font-size: 3rem;
        font-weight: bold;
        color: #1B5E20;
        text-align: center;
    }
    .strength { color: #2e7d32; }
    .issue { color: #c62828; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>🏏 CricAI</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#666;'>AI-Powered Cricket Technique Analyzer</p>", unsafe_allow_html=True)

# Initialize analyzer
@st.cache_resource
def get_analyzer():
    return CricketAnalyzer()

analyzer = get_analyzer()

# Sidebar
with st.sidebar:
    st.header("Settings")
    analysis_type = st.selectbox("Analysis Type", ["Batting", "Bowling"])
    
    api_key = st.text_input("OpenAI API Key", type="password", 
                            value=os.getenv("OPENAI_API_KEY", ""),
                            help="For AI-powered detailed analysis")
    
    if api_key:
        analyzer.set_api_key(api_key)
    
    st.divider()
    st.markdown("**How to use:**")
    st.markdown("1. Upload a cricket video")
    st.markdown("2. Select analysis type")
    st.markdown("3. Click Analyze")
    st.markdown("4. Get detailed feedback")

# Main content
uploaded_file = st.file_uploader(
    "Upload your cricket video",
    type=["mp4", "mov", "avi", "mkv"],
    help="Upload a video of batting or bowling practice"
)

if uploaded_file:
    # Show video preview
    st.video(uploaded_file)
    
    if st.button("🔍 Analyze Technique", type="primary", use_container_width=True):
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        
        try:
            with st.spinner("Analyzing your technique... This may take a moment."):
                results = analyzer.analyze(tmp_path, analysis_type.lower())
            
            if "error" in results:
                st.error(results["error"])
            else:
                _display_results(results)
        
        finally:
            os.unlink(tmp_path)

def _display_results(results):
    """Display analysis results"""
    
    # Score
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        score = results.get("score", 0)
        st.markdown(f"<div class='score-big'>{score}/100</div>", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align:center;'>Overall Technique Score</p>", unsafe_allow_html=True)
    
    st.divider()
    
    # Shots detected
    shots = results.get("shots", [])
    if shots:
        st.subheader(f"🏏 Shots Detected: {len(shots)}")
        
        cols = st.columns(min(len(shots), 3))
        for i, shot in enumerate(shots):
            with cols[i % 3]:
                quality_color = {"good": "🟢", "average": "🟡", "poor": "🔴"}.get(shot.get("quality", ""), "⚪")
                st.markdown(f"""
                <div class='shot-card'>
                    <strong>Shot {i+1}: {shot.get('shot_type', 'Unknown')}</strong><br>
                    {quality_color} Quality: {shot.get('quality', 'N/A')}<br>
                    <small>{shot.get('details', '')}</small>
                </div>
                """, unsafe_allow_html=True)
    
    # Assessment
    assessment = results.get("overall_assessment", "")
    if assessment:
        st.subheader("📊 Overall Assessment")
        st.write(assessment)
    
    # Strengths and Improvements
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("✅ Strengths")
        for s in results.get("strengths", []):
            st.markdown(f"- {s}")
    
    with col_right:
        st.subheader("⚠️ Areas to Improve")
        for i in results.get("improvements", []):
            st.markdown(f"- {i}")
    
    # Frame info
    st.caption(f"Analyzed {results.get('frames_analyzed', 0)} frames")
