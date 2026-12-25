import streamlit as st
import pymupdf
import re
from io import BytesIO
from datetime import datetime

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. CONFIGURE PAGE
# ==========================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# ==========================================
# 2. PROFESSIONAL CUSTOM CSS STYLING
# ==========================================

st.markdown("""
<style>

/* Main application background */

.stApp {
    background: #f4f7fc;
    color: #1e293b;
}

/* Main content spacing */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Main headings */

h1 {
    color: #163b75;
    text-align: center;
    font-size: 42px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #1e3a8a;
    font-weight: 700;
}

/* Paragraph text */

p {
    color: #475569;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #2563eb, #1d4ed8);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: 700;
    transition: 0.3s;
}

/* Button hover effect */

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #1e40af);
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* Text area */

.stTextArea textarea {
    background-color: white;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    color: #1e293b;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: white;
    border: 2px dashed #93c5fd;
    border-radius: 12px;
    padding: 18px;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

/* Expanders */

.streamlit-expanderHeader {
    background: white;
    border-radius: 10px;
    font-weight: 600;
}

/* Progress bar */

.stProgress > div > div > div {
    background-color: #2563eb;
}

/* Horizontal divider */

hr {
    border-color: #dbeafe;
    margin-top: 25px;
    margin-bottom: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. ADVANCED SKILL ALIAS DATABASE
# ==========================================

skill_aliases = {

    "Python": ["python", "py"],
    "SQL": ["sql", "structured query language"],
    "Java": ["java"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],

    "Natural Language Processing": [
        "natural language processing", "nlp"
    ],

    "TensorFlow": ["tensorflow"],
    "NumPy": ["numpy"],
    "Pandas": ["pandas"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript", "js"],
    "Scikit-learn": ["scikit-learn", "sklearn"]
}


# ==========================================
# 4. SKILL LEARNING RECOMMENDATIONS
# ==========================================

skill_recommendations = {

    "Python": "Learn Python fundamentals, functions, OOP, and problem-solving.",

    "SQL": "Practice SQL queries, joins, subqueries, and database management.",

    "Java": "Study Java fundamentals, OOP, collections, and exception handling.",

    "Machine Learning": "Learn supervised learning, unsupervised learning, and model evaluation.",

    "Deep Learning": "Study neural networks, CNNs, RNNs, and backpropagation.",

    "Natural Language Processing": "Learn text preprocessing, tokenization, and NLP applications.",

    "TensorFlow": "Practice building, training, and evaluating neural network models.",

    "NumPy": "Practice arrays, indexing, mathematical operations, and numerical computing.",

    "Pandas": "Learn DataFrames, data cleaning, filtering, and data analysis.",

    "HTML": "Learn HTML elements, forms, semantic tags, and page structure.",

    "CSS": "Practice selectors, layouts, Flexbox, Grid, and responsive design.",

    "JavaScript": "Learn variables, functions, DOM manipulation, and asynchronous JavaScript.",

    "Scikit-learn": "Practice preprocessing, classification, regression, and model evaluation."
}


# ==========================================
# 5. RESUME QUALITY ANALYSIS FUNCTION
# ==========================================

def analyze_resume_quality(resume_text):

    quality_checks = {}

    # Check resume length

    word_count = len(resume_text.split())

    quality_checks["Resume Length"] = (
        word_count >= 150,
        f"Resume contains {word_count} words."
    )
    


    # Check email address

    email_pattern = (
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
    )

    email_found = re.search(email_pattern, resume_text)

    quality_checks["Email Address"] = (
        bool(email_found),
        "Email address found."
        if email_found
        else "Add a valid email address."
    )

    # Check phone number

    phone_pattern = r'\b(?:\+91[-\s]?)?[6-9]\d{9}\b'

    phone_found = re.search(phone_pattern, resume_text)

    quality_checks["Phone Number"] = (
        bool(phone_found),
        "Phone number found."
        if phone_found
        else "Add your contact number."
    )

    # Check important resume sections

    sections = {

        "Skills Section": r'\b(skills|technical skills|core competencies)\b',

        "Education Section": r'\b(education|academic background|qualifications)\b',

        "Experience Section": r'\b(experience|internship|work history)\b',

        "Projects Section": r'\b(projects|academic projects|personal projects)\b'
    }

    for section, pattern in sections.items():

        found = re.search(
            pattern,
            resume_text,
            re.IGNORECASE
        )

        quality_checks[section] = (
            bool(found),
            f"{section} found."
            if found
            else f"Consider adding a {section.lower()}."
        )

    return quality_checks

# ==========================================
# RESUME IMPROVEMENT SUGGESTIONS FUNCTION
# ==========================================

def generate_resume_suggestions(resume_text):

    suggestions = []

    text = resume_text.lower()

    # Check professional summary

    if not re.search(
        r'\b(summary|professional summary|career objective|profile)\b',
        text
    ):

        suggestions.append(
            "Add a professional summary or career objective "
            "that highlights your skills and career goals."
        )

    # Check technical skills

    if not re.search(
        r'\b(skills|technical skills|core competencies)\b',
        text
    ):

        suggestions.append(
            "Add a dedicated Technical Skills section "
            "to highlight your programming and technical knowledge."
        )

    # Check projects

    if not re.search(
        r'\b(projects|academic projects|personal projects)\b',
        text
    ):

        suggestions.append(
            "Include relevant academic or personal projects "
            "to demonstrate your practical knowledge."
        )

    # Check internship or experience

    if not re.search(
        r'\b(internship|experience|work history)\b',
        text
    ):

        suggestions.append(
            "Include internship experience, training, "
            "or relevant practical experience."
        )

    # Check certifications

    if not re.search(
        r'\b(certifications|certificates|courses|credentials)\b',
        text
    ):

        suggestions.append(
            "Add relevant certifications and completed courses "
            "to strengthen your profile."
        )

    # Check achievements

    if not re.search(
        r'\b(achievements|accomplishments|awards)\b',
        text
    ):

        suggestions.append(
            "Include academic achievements, awards, "
            "or other notable accomplishments."
        )

    # Check action words

    action_words = [
        "developed",
        "designed",
        "implemented",
        "created",
        "built",
        "managed",
        "analyzed",
        "improved",
        "automated",
        "optimized"
    ]

    found_action_words = [
        word for word in action_words
        if re.search(r'\b' + word + r'\b', text)
    ]

    if not found_action_words:

        suggestions.append(
            "Use strong action verbs such as Developed, "
            "Designed, Implemented, Created, and Analyzed "
            "to describe your work."
        )

    return suggestions

# ==========================================
# PDF RESUME ANALYSIS REPORT GENERATOR
# ==========================================

def generate_pdf_report(
    hybrid_score,
    match_percentage,
    text_similarity_percentage,
    matched_skills,
    missing_skills,
    quality_checks,
    suggestions
):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=(8.5 * inch, 11 * inch),
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1e3a8a"),
        fontSize=22,
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#2563eb"),
        spaceBefore=15,
        spaceAfter=10
    )

    normal_style = styles["BodyText"]

    story = []

    # Report title

    story.append(
        Paragraph(
            "AI Resume Analysis Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
            normal_style
        )
    )

    story.append(Spacer(1, 20))

    # Match scores

    story.append(
        Paragraph("Resume Match Overview", heading_style)
    )

    score_data = [
        ["Metric", "Score"],
        ["Hybrid Match Score", f"{hybrid_score:.2f}%"],
        ["Skill Match Score", f"{match_percentage:.2f}%"],
        ["Text Similarity", f"{text_similarity_percentage:.2f}%"]
    ]

    score_table = Table(
        score_data,
        colWidths=[3.5 * inch, 2 * inch]
    )

    score_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563eb")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
        ])
    )

    story.append(score_table)

    # Matched skills

    story.append(
        Paragraph("Matched Skills", heading_style)
    )

    if matched_skills:

        for skill in matched_skills:

            story.append(
                Paragraph(f"&#8226; {skill}", normal_style)
            )

    else:

        story.append(
            Paragraph("No matching skills found.", normal_style)
        )

    # Missing skills

    story.append(
        Paragraph("Missing Skills", heading_style)
    )

    if missing_skills:

        for skill in missing_skills:

            story.append(
                Paragraph(f"&#8226; {skill}", normal_style)
            )

    else:

        story.append(
            Paragraph("No missing skills found.", normal_style)
        )

    # Resume quality checklist

    story.append(
        Paragraph("Resume Quality Checklist", heading_style)
    )

    for check, (passed, message) in quality_checks.items():

        status = "PASS" if passed else "NEEDS IMPROVEMENT"

        story.append(
            Paragraph(
                f"{check}: {status} - {message}",
                normal_style
            )
        )

        story.append(Spacer(1, 5))

    # Improvement suggestions

    story.append(
        Paragraph("Resume Improvement Suggestions", heading_style)
    )

    if suggestions:

        for index, suggestion in enumerate(
            suggestions,
            start=1
        ):

            story.append(
                Paragraph(
                    f"{index}. {suggestion}",
                    normal_style
                )
            )

            story.append(Spacer(1, 5))

    else:

        story.append(
            Paragraph(
                "No basic improvement suggestions identified.",
                normal_style
            )
        )

    # Disclaimer

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Disclaimer: The scores are experimental indicators "
            "based on keyword matching and TF-IDF text similarity. "
            "They are not official ATS scores or hiring predictions.",
            styles["Italic"]
        )
    )

    pdf.build(story)

    buffer.seek(0)

    return buffer.getvalue()




# ==========================================
# 6. PROFESSIONAL APPLICATION HEADER
# ==========================================

st.markdown("""
<div style="
    background: linear-gradient(135deg, #1e3a8a, #2563eb);
    padding: 35px 25px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
">
    <h1 style="
        color: white;
        font-size: 42px;
        margin-bottom: 10px;
    ">
        📄 AI Resume Analyzer
    </h1>
    <p style="
        color: #dbeafe;
        font-size: 17px;
        margin-bottom: 0;
    ">
        Smart Resume Analysis | Skill Gap Detection |
        Career Readiness Insights
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<p style="text-align:center; color:#64748b; font-size:15px;">
Upload your resume and compare it with a job description
to discover your strengths and areas for improvement.
</p>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# 7. RESUME UPLOAD
# ==========================================

st.subheader("📄 Upload Your Resume")

uploaded_file = st.file_uploader(
    "Choose your resume in PDF format",
    type=["pdf"],
    help="Upload a text-based PDF resume."
)


# ==========================================
# 8. JOB DESCRIPTION INPUT
# ==========================================

st.subheader("💼 Job Description")

job_description = st.text_area(
    "Paste the job description here:",
    height=200,
    placeholder="Paste the job responsibilities, required skills, and qualifications..."
)


# ==========================================
# 9. ANALYZE BUTTON
# ==========================================

analyze = st.button(
    "🔍 Analyze Resume",
    use_container_width=True
)


if analyze:

    if uploaded_file is None:
        st.warning("Please upload your resume.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:

        # ==========================================
        # STEP 1: EXTRACT TEXT FROM PDF
        # ==========================================

        try:
            pdf_file = pymupdf.open(
                stream=uploaded_file.getvalue(),
                filetype="pdf"
            )

            resume_text = ""

            for page in pdf_file:
                resume_text += page.get_text() + "\n"

            pdf_file.close()

            if not resume_text.strip():
                st.error(
                    "No readable text found in this PDF. "
                    "Please upload a text-based PDF."
                )
                st.stop()

        except Exception as error:
            st.error(
                "Unable to read this PDF. Please upload a valid PDF."
            )
            st.stop()


        # ==========================================
        # STEP 2: DETECT SKILLS IN RESUME
        # ==========================================

        resume_skills = []

        for standard_skill, aliases in skill_aliases.items():
            for alias in aliases:
                pattern = r"\b" + re.escape(alias) + r"\b"

                if re.search(pattern, resume_text, re.IGNORECASE):
                    resume_skills.append(standard_skill)
                    break


        # ==========================================
        # STEP 3: DETECT SKILLS IN JOB DESCRIPTION
        # ==========================================

        job_skills = []

        for standard_skill, aliases in skill_aliases.items():
            for alias in aliases:
                pattern = r"\b" + re.escape(alias) + r"\b"

                if re.search(pattern, job_description, re.IGNORECASE):
                    job_skills.append(standard_skill)
                    break


        # ==========================================
        # STEP 4: FIND MATCHED SKILLS
        # ==========================================

        matched_skills = [
            skill for skill in job_skills
            if skill in resume_skills
        ]


        # ==========================================
        # STEP 5: FIND MISSING SKILLS
        # ==========================================

        missing_skills = [
            skill for skill in job_skills
            if skill not in resume_skills
        ]


        # ==========================================
        # STEP 6: CALCULATE SKILL MATCH PERCENTAGE
        # ==========================================

        total_job_skills = len(job_skills)

        if total_job_skills > 0:
            match_percentage = (
                len(matched_skills) / total_job_skills
            ) * 100
        else:
            match_percentage = 0.0


        # ==========================================
        # STEP 7: CALCULATE TF-IDF TEXT SIMILARITY
        # ==========================================

        documents = [resume_text, job_description]

        try:
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(documents)

            similarity = cosine_similarity(
                tfidf_matrix[0:1],
                tfidf_matrix[1:2]
            )

            text_similarity_percentage = float(similarity[0][0] * 100)

        except ValueError:
            text_similarity_percentage = 0.0


        # ==========================================
        # STEP 8: CALCULATE HYBRID MATCH SCORE
        # ==========================================

        skill_weight = 0.60
        text_weight = 0.40

        hybrid_score = (
            match_percentage * skill_weight
            + text_similarity_percentage * text_weight
        )


        # ==========================================
        # STEP 9: PROFESSIONAL DASHBOARD
        # ==========================================

        st.divider()
        st.header("📊 Resume Analysis Dashboard")

        st.caption(
            "Here is a detailed overview of your resume's compatibility "
            "with the selected job description."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "🎯 Hybrid Match Score",
                f"{hybrid_score:.2f}%"
            )

        with col2:
            st.metric(
                "🛠️ Skill Match Score",
                f"{match_percentage:.2f}%"
            )

        with col3:
            st.metric(
                "📄 Text Similarity",
                f"{text_similarity_percentage:.2f}%"
            )

        col4, col5 = st.columns(2)

        with col4:
            st.metric("✅ Matched Skills", len(matched_skills))

        with col5:
            st.metric("❌ Missing Skills", len(missing_skills))

        st.info(
            "The Hybrid Match Score uses experimental weights: "
            "60% skill matching and 40% text similarity. "
            "It is not an official ATS score."
        )


        # ==========================================
        # STEP 10: OVERALL COMPATIBILITY
        # ==========================================

        st.subheader("Overall Compatibility")

        st.progress(match_percentage / 100)

        st.write(
            f"Your resume matches {match_percentage:.2f}% "
            "of the identified job skills."
        )

        st.caption(
            "This is a keyword-based skill coverage score, "
            "not an official ATS score."
        )


        # ==========================================
        # STEP 11: PROFESSIONAL SKILLS ANALYSIS
        # ==========================================

        st.divider()
        st.header("🧠 Skills Analysis")

        st.caption(
            "Compare your existing skills with the skills required "
            "for the selected job."
        )

        left_column, right_column = st.columns(2)

        with left_column:
            with st.container(border=True):
                st.subheader("✅ Matched Skills")
                st.metric(
                    "Skills You Already Have",
                    len(matched_skills)
                )

                if matched_skills:
                    for skill in matched_skills:
                        st.success(f"✓ {skill}")
                else:
                    st.info("No matching skills found.")

        with right_column:
            with st.container(border=True):
                st.subheader("📌 Skills to Develop")
                st.metric(
                    "Skills You Need to Learn",
                    len(missing_skills)
                )

                if missing_skills:
                    for skill in missing_skills:
                        recommendation = skill_recommendations.get(
                            skill,
                            "Explore beginner-friendly tutorials and practical projects."
                        )

                        with st.expander(f"📚 {skill}"):
                            st.write("Learning Recommendation:")
                            st.info(recommendation)
                else:
                    st.success("Excellent! No missing skills identified.")


        # ==========================================
        # STEP 12: RESUME QUALITY ANALYSIS
        # ==========================================

        st.divider()
        st.header("📝 Resume Quality Analysis")

        quality_checks = analyze_resume_quality(resume_text)

        passed_checks = sum(
            1
            for passed, message in quality_checks.values()
            if passed
        )

        total_checks = len(quality_checks)

        quality_percentage = (
            passed_checks / total_checks
        ) * 100 if total_checks else 0

        st.metric(
            "Resume Quality Checklist",
            f"{quality_percentage:.2f}%"
        )

        st.progress(quality_percentage / 100)

        for check, (passed, message) in quality_checks.items():
            if passed:
                st.success(f"✅ {check}: {message}")
            else:
                st.warning(f"⚠️ {check}: {message}")

        st.caption(
            "This checklist checks basic resume elements. "
            "It does not evaluate writing quality or guarantee ATS compatibility."
        )


        # ==========================================
        # STEP 13: DETAILED SKILL ANALYSIS
        # ==========================================

        with st.expander("View Detailed Skill Analysis"):
            st.write("Skills Found in Your Resume:")
            st.write(resume_skills)

            st.write("Skills Required by the Job:")
            st.write(job_skills)

            st.write("Matched Skills:")
            st.write(matched_skills)

            st.write("Missing Skills:")
            st.write(missing_skills)


        # ==========================================
        # STEP 14: RESUME IMPROVEMENT SUGGESTIONS
        # ==========================================

        st.divider()
        st.header("🚀 Resume Improvement Suggestions")

        suggestions = generate_resume_suggestions(resume_text)

        if suggestions:
            st.write(
                "Here are some ways you can improve your resume:"
            )

            for index, suggestion in enumerate(suggestions, start=1):
                st.info(f"💡 Suggestion {index}: {suggestion}")
        else:
            st.success(
                "Great! Your resume includes all the basic elements checked."
            )


        # ==========================================
        # STEP 15: DOWNLOAD PDF REPORT
        # ==========================================

        st.divider()
        st.header("📥 Download Your Resume Analysis Report")

        pdf_report = generate_pdf_report(
            hybrid_score,
            match_percentage,
            text_similarity_percentage,
            matched_skills,
            missing_skills,
            quality_checks,
            suggestions
        )

        st.download_button(
            label="📄 Download Resume Analysis Report",
            data=pdf_report,
            file_name="AI_Resume_Analysis_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
