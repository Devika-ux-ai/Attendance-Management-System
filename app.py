import streamlit as st
import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt
import face_recognition
import numpy as np

from datetime import datetime

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Attendance AI",
    page_icon="📋",
    layout="wide"
)

# ==========================================
# FILES
# ==========================================

ATTENDANCE_FILE = "attendance.csv"
EMPLOYEE_FILE = "employees.csv"
ENCODING_FILE = "encodings.pickle"
FACE_FOLDER = "employee_faces"

os.makedirs(FACE_FOLDER, exist_ok=True)

# ==========================================
# CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #f5f9ff;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12345a, #245b91);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #173b62;
}

.subtitle {
    color: #718096;
    font-size: 15px;
}

.hero {
    background: linear-gradient(120deg, #245b91, #66a9e8);
    padding: 30px;
    border-radius: 18px;
    margin: 20px 0;
}

.hero h2 {
    color: white;
    font-size: 28px;
}

.hero p {
    color: #eaf5ff;
}

.metric-card {
    background: white;
    padding: 23px;
    border-radius: 16px;
    border: 1px solid #e3edf8;
    box-shadow: 0 4px 15px rgba(30,80,130,0.06);
    min-height: 120px;
}

.metric-label {
    color: #718096;
    font-size: 14px;
}

.metric-value {
    color: #245b91;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.section-title {
    color: #173b62;
    font-size: 21px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

div.stButton > button {
    background: #347fbd;
    color: white;
    border: none;
    border-radius: 9px;
}

div.stButton > button:hover {
    background: #1d578c;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA FUNCTIONS
# ==========================================

def load_csv(filename, columns):

    if os.path.exists(filename):
        try:
            data = pd.read_csv(filename)
        except Exception:
            data = pd.DataFrame(columns=columns)
    else:
        data = pd.DataFrame(columns=columns)

    for col in columns:
        if col not in data.columns:
            data[col] = ""

    return data[columns].fillna("")


def save_csv(data, filename):
    data.to_csv(filename, index=False)


def load_encodings():

    empty_data = {
        "ids": [],
        "names": [],
        "encodings": []
    }

    if not os.path.exists(ENCODING_FILE):
        return empty_data

    try:

        with open(ENCODING_FILE, "rb") as f:
            old_data = pickle.load(f)

        if not isinstance(old_data, dict):
            return empty_data

        ids = old_data.get("ids", [])
        names = old_data.get("names", [])
        encodings = old_data.get("encodings", [])

        # Support old pickle files without IDs
        if not ids:
            employee_data = load_csv(
                EMPLOYEE_FILE,
                ["Employee ID", "Name", "Department", "Email"]
            )

            for old_name in names:
                match = employee_data[
                    employee_data["Name"].astype(str) == str(old_name)
                ]

                if not match.empty:
                    ids.append(str(match.iloc[0]["Employee ID"]))
                else:
                    ids.append("")

        # Keep all lists aligned
        length = min(
            len(ids),
            len(names),
            len(encodings)
        )

        return {
            "ids": list(ids[:length]),
            "names": list(names[:length]),
            "encodings": list(encodings[:length])
        }

    except Exception:
        return empty_data


def save_encodings(data):

    with open(ENCODING_FILE, "wb") as f:
        pickle.dump(data, f)


def create_encoding(image_path):

    image = face_recognition.load_image_file(image_path)

    locations = face_recognition.face_locations(image)

    if len(locations) != 1:
        return None

    encodings = face_recognition.face_encodings(
        image,
        locations
    )

    if len(encodings) != 1:
        return None

    return encodings[0]


def mark_attendance(name):

    current_time = datetime.now()

    date_value = current_time.strftime("%Y-%m-%d")
    time_value = current_time.strftime("%H:%M:%S")

    data = load_csv(
        ATTENDANCE_FILE,
        ["Name", "Date", "Time"]
    )

    already_marked = (
        (data["Name"] == name) &
        (data["Date"] == date_value)
    ).any()

    if already_marked:
        return False

    new_row = pd.DataFrame([{
        "Name": name,
        "Date": date_value,
        "Time": time_value
    }])

    data = pd.concat(
        [data, new_row],
        ignore_index=True
    )

    save_csv(data, ATTENDANCE_FILE)

    return True


# ==========================================
# LOAD DATA
# ==========================================

employees = load_csv(
    EMPLOYEE_FILE,
    ["Employee ID", "Name", "Department", "Email"]
)

df = load_csv(
    ATTENDANCE_FILE,
    ["Name", "Date", "Time"]
)

face_data = load_encodings()

today = datetime.now().strftime("%Y-%m-%d")

today_df = df[df["Date"] == today]

total_employees = len(employees)
present_today = today_df["Name"].nunique()
total_records = len(df)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("""
<div style="text-align:center;padding:20px 0;">

<div style="
background:linear-gradient(135deg,#8cc8f5,#347fbd);
width:65px;
height:65px;
border-radius:18px;
display:flex;
align-items:center;
justify-content:center;
margin:auto;
font-size:28px;
font-weight:bold;">
AI
</div>

<h2 style="margin-top:12px;">Attendance AI</h2>
<p style="font-size:12px;">Smart Employee Management</p>

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Employee Management",
        "Face Attendance",
        "Attendance Records",
        "Monthly Report",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Attendance AI | Version 2.1")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Employee Attendance Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor and manage employee attendance in one place.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>Welcome to Attendance AI</h2>
        <p>Smart Face Recognition Based Employee Attendance Tracking System</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">👥 Total Employees</div>
            <div class="metric-value">{total_employees}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">✅ Present Today</div>
            <div class="metric-value">{present_today}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📋 Total Records</div>
            <div class="metric-value">{total_records}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📈 Daily Attendance Overview</div>',
        unsafe_allow_html=True
    )

    if not df.empty:

        chart_df = (
            df.groupby("Date")["Name"]
            .nunique()
            .reset_index(name="Attendance")
            .sort_values("Date")
        )

        fig, ax = plt.subplots(figsize=(11, 4))

        x = range(len(chart_df))
        y = chart_df["Attendance"]

        ax.plot(
            x,
            y,
            color="#347fbd",
            linewidth=2.8,
            marker="o",
            markersize=7
        )

        ax.fill_between(
            x,
            y,
            color="#8cc8f5",
            alpha=0.30
        )

        ax.set_xticks(list(x))
        ax.set_xticklabels(
            chart_df["Date"],
            rotation=30,
            ha="right"
        )

        ax.set_ylabel("Employees Present")
        ax.set_title("Daily Attendance Trend")
        ax.grid(axis="y", alpha=0.20)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("No attendance records available yet.")

    st.markdown(
        '<div class="section-title">📊 Employee Summary</div>',
        unsafe_allow_html=True
    )

    if not employees.empty:

        summary = employees[
            ["Employee ID", "Name", "Department"]
        ].copy()

        attendance_days = (
            df.groupby("Name")["Date"]
            .nunique()
            .to_dict()
        )

        summary["Days Present"] = (
            summary["Name"]
            .map(attendance_days)
            .fillna(0)
            .astype(int)
        )

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Register employees to see employee summary.")

    st.markdown(
        '<div class="section-title">🕒 Recent Attendance</div>',
        unsafe_allow_html=True
    )

    if not df.empty:
        st.dataframe(
            df.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Attendance records will appear here.")


# ==========================================
# EMPLOYEE MANAGEMENT
# ==========================================

elif page == "Employee Management":

    st.markdown(
        '<div class="main-title">Employee Management</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Register and manage employee details.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### ➕ Register New Employee")

    # Inputs outside form so uploaded image preview is visible

    emp_id = st.text_input(
        "Employee ID",
        key="new_emp_id"
    )

    name = st.text_input(
        "Employee Name",
        key="new_emp_name"
    )

    department = st.text_input(
        "Department",
        key="new_emp_department"
    )

    email = st.text_input(
        "Email",
        key="new_emp_email"
    )

    face_photo = st.file_uploader(
        "📷 Upload Employee Face Photo",
        type=["jpg", "jpeg", "png"],
        key="employee_photo"
    )

    if face_photo is not None:
        st.image(
            face_photo,
            caption="Uploaded Employee Photo",
            width=220
        )

    consent = st.checkbox(
        "Employee has agreed to the use of this face photo for attendance.",
        key="employee_consent"
    )

    if st.button("Register Employee"):

        if not emp_id.strip() or not name.strip():
            st.error("Employee ID and Name are required.")

        elif emp_id in employees["Employee ID"].astype(str).values:
            st.error("Employee ID already exists.")

        elif face_photo is None:
            st.error("Please upload an employee photo.")

        elif not consent:
            st.error("Please confirm employee consent.")

        else:

            image_path = os.path.join(
                FACE_FOLDER,
                f"{emp_id}.jpg"
            )

            try:

                # Save uploaded image
                with open(image_path, "wb") as f:
                    f.write(face_photo.getvalue())

                # Generate face encoding
                encoding = create_encoding(image_path)

                if encoding is None:

                    if os.path.exists(image_path):
                        os.remove(image_path)

                    st.error(
                        "Photo must contain exactly one clear face. "
                        "Please upload another photo."
                    )

                else:

                    new_employee = pd.DataFrame([{
                        "Employee ID": emp_id,
                        "Name": name,
                        "Department": department,
                        "Email": email
                    }])

                    employees = pd.concat(
                        [employees, new_employee],
                        ignore_index=True
                    )

                    save_csv(
                        employees,
                        EMPLOYEE_FILE
                    )

                    face_data["ids"].append(emp_id)
                    face_data["names"].append(name)
                    face_data["encodings"].append(encoding)

                    save_encodings(face_data)

                    st.success("Employee registered successfully!")
                    st.rerun()

            except Exception as e:
                st.error(f"Registration error: {e}")

    st.markdown("---")
    st.markdown("### 👥 Registered Employees")

    if not employees.empty:

        st.dataframe(
            employees,
            use_container_width=True,
            hide_index=True
        )

        employee_ids = employees[
            "Employee ID"
        ].astype(str).tolist()

        selected_id = st.selectbox(
            "Select Employee",
            employee_ids
        )

        selected_employee = employees[
            employees["Employee ID"].astype(str) == selected_id
        ].iloc[0]

        st.markdown("### ✏️ Update Employee")

        with st.form("update_employee"):

            updated_name = st.text_input(
                "Name",
                value=str(selected_employee["Name"])
            )

            updated_department = st.text_input(
                "Department",
                value=str(selected_employee["Department"])
            )

            updated_email = st.text_input(
                "Email",
                value=str(selected_employee["Email"])
            )

            update_button = st.form_submit_button(
                "Update Employee"
            )

            if update_button:

                employees.loc[
                    employees["Employee ID"].astype(str) == selected_id,
                    ["Name", "Department", "Email"]
                ] = [
                    updated_name,
                    updated_department,
                    updated_email
                ]

                save_csv(
                    employees,
                    EMPLOYEE_FILE
                )

                for i, saved_id in enumerate(face_data["ids"]):

                    if str(saved_id) == selected_id:
                        face_data["names"][i] = updated_name

                save_encodings(face_data)

                st.success("Employee updated!")
                st.rerun()

        if st.button("🗑 Delete Employee"):

            employees = employees[
                employees["Employee ID"].astype(str) != selected_id
            ]

            save_csv(
                employees,
                EMPLOYEE_FILE
            )

            keep = [
                i for i, saved_id in enumerate(face_data["ids"])
                if str(saved_id) != selected_id
            ]

            face_data = {
                "ids": [face_data["ids"][i] for i in keep],
                "names": [face_data["names"][i] for i in keep],
                "encodings": [face_data["encodings"][i] for i in keep]
            }

            save_encodings(face_data)

            image_path = os.path.join(
                FACE_FOLDER,
                f"{selected_id}.jpg"
            )

            if os.path.exists(image_path):
                os.remove(image_path)

            st.success("Employee deleted!")
            st.rerun()

    else:
        st.info("No employees registered yet.")


# ==========================================
# FACE ATTENDANCE
# ==========================================

elif page == "Face Attendance":

    st.markdown(
        '<div class="main-title">Face Recognition Attendance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Capture a photo to identify a registered employee.</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "Use face recognition only with employee knowledge and consent. "
        "Verify the result before confirming attendance."
    )

    if not face_data["encodings"]:

        st.info(
            "No registered face found. "
            "Register an employee first."
        )

    else:

        camera_image = st.camera_input(
            "Take Attendance Photo"
        )

        if camera_image is not None:

            try:

                image = face_recognition.load_image_file(
                    camera_image
                )

                locations = face_recognition.face_locations(
                    image
                )

                encodings = face_recognition.face_encodings(
                    image,
                    locations
                )

                if len(encodings) != 1:

                    st.error(
                        "Please capture a photo containing exactly one face."
                    )

                else:

                    matches = face_recognition.compare_faces(
                        face_data["encodings"],
                        encodings[0],
                        tolerance=0.5
                    )

                    distances = face_recognition.face_distance(
                        face_data["encodings"],
                        encodings[0]
                    )

                    best_match = int(np.argmin(distances))

                    if matches[best_match]:

                        matched_name = face_data["names"][best_match]

                        st.image(
                            camera_image,
                            caption="Captured Photo",
                            width=250
                        )

                        st.success(
                            f"Recognized Employee: {matched_name}"
                        )

                        if st.button("Confirm Attendance"):

                            result = mark_attendance(
                                matched_name
                            )

                            if result:
                                st.success(
                                    "Attendance marked successfully!"
                                )
                            else:
                                st.warning(
                                    "Attendance already marked today."
                                )

                    else:
                        st.error("Face not recognized.")

            except Exception as e:
                st.error(f"Recognition error: {e}")


# ==========================================
# ATTENDANCE RECORDS
# ==========================================

elif page == "Attendance Records":

    st.markdown(
        '<div class="main-title">Attendance Records</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Search and view employee attendance details.</div>',
        unsafe_allow_html=True
    )

    if not df.empty:

        search = st.text_input(
            "🔍 Search Employee",
            placeholder="Enter employee name..."
        )

        dates = sorted(
            df["Date"].unique().tolist(),
            reverse=True
        )

        selected_date = st.selectbox(
            "Filter by Date",
            ["All Dates"] + dates
        )

        filtered_df = df.copy()

        if search:
            filtered_df = filtered_df[
                filtered_df["Name"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        if selected_date != "All Dates":
            filtered_df = filtered_df[
                filtered_df["Date"] == selected_date
            ]

        st.metric(
            "Matching Records",
            len(filtered_df)
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Attendance CSV",
            data=csv,
            file_name="attendance_records.csv",
            mime="text/csv"
        )

    else:
        st.warning("No attendance records found.")


# ==========================================
# MONTHLY REPORT
# ==========================================

elif page == "Monthly Report":

    st.markdown(
        '<div class="main-title">Monthly Attendance Report</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">View month-wise employee attendance.</div>',
        unsafe_allow_html=True
    )

    if not df.empty:

        report_df = df.copy()

        report_df["Date"] = pd.to_datetime(
            report_df["Date"],
            errors="coerce"
        )

        report_df = report_df.dropna(
            subset=["Date"]
        )

        if not report_df.empty:

            report_df["Month"] = (
                report_df["Date"].dt.strftime("%Y-%m")
            )

            months = sorted(
                report_df["Month"].unique().tolist(),
                reverse=True
            )

            selected_month = st.selectbox(
                "Select Month",
                months
            )

            monthly_df = report_df[
                report_df["Month"] == selected_month
            ].copy()

            summary = (
                monthly_df.groupby("Name")["Date"]
                .nunique()
                .reset_index(name="Days Present")
            )

            st.metric(
                "Monthly Attendance Records",
                len(monthly_df)
            )

            st.markdown("### Employee-wise Summary")

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            monthly_df["Date"] = (
                monthly_df["Date"].dt.strftime("%Y-%m-%d")
            )

            monthly_display = monthly_df[
                ["Name", "Date", "Time"]
            ]

            st.markdown("### Monthly Details")

            st.dataframe(
                monthly_display,
                use_container_width=True,
                hide_index=True
            )

            monthly_csv = monthly_display.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇ Download Monthly Report",
                data=monthly_csv,
                file_name=f"attendance_{selected_month}.csv",
                mime="text/csv"
            )

        else:
            st.info("No valid attendance dates found.")

    else:
        st.info("No attendance records available.")


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About The Project</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>Attendance AI</h2>
        <p>AI-Based Employee Attendance Tracking System</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write("""
    Attendance AI is an employee attendance management system.

    It supports employee registration, authorized face photo
    registration, attendance tracking and monthly reporting.
    """)

    st.markdown("### Technologies Used")

    c1, c2, c3 = st.columns(3)

    c1.info("Python")
    c2.info("Streamlit")
    c3.info("OpenCV & Face Recognition")

    st.markdown("### Key Features")

    st.write("""
    - Employee registration
    - Employee details management
    - Face photo upload
    - Face recognition attendance
    - Daily attendance dashboard
    - Monthly attendance report
    - CSV download
    - Attendance analytics
    """)


# ==========================================
# FOOTER
# ==========================================

st.sidebar.markdown("---")
st.sidebar.caption("Attendance AI | Version 2.1")




