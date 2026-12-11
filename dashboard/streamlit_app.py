import os, requests, pandas as pd, streamlit as st
API = os.getenv("API_URL", "https://attritioniq-1.onrender.com"); KEY = os.getenv("API_KEY", "")
H = {"X-API-Key": KEY, "X-Actor": "dashboard"}
st.set_page_config(page_title="AttritionIQ", page_icon="📉", layout="wide")

def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", headers=H, timeout=30, **kw); r.raise_for_status()
        return r.json() if r.content else None
    except Exception as e:
        st.error(f"API error: {e}"); return None

page = st.sidebar.radio("AttritionIQ", ["Overview", "High-risk list", "Employee", "Import CSV", "Fairness"])
st.sidebar.caption("Predictions are decision support, not decisions. Do not use for discipline or termination.")

if page == "Overview":
    s = call("GET", "/analytics/summary")
    if s and s.get("employees_scored"):
        c = st.columns(3); c[0].metric("Employees scored", s["employees_scored"]); c[1].metric("Avg risk", f"{s['avg_risk']:.1%}")
        c[2].metric("High-risk", s["by_band"].get("high", 0))
        st.subheader("Average risk by department"); st.bar_chart(pd.Series(s["by_department"]))
        st.subheader("Risk bands"); st.bar_chart(pd.Series(s["by_band"]))
    else: st.info("No scored employees yet. Import a CSV or run `python -m app.seed`.")

elif page == "High-risk list":
    top = st.slider("Show top", 5, 100, 20); data = call("GET", "/high-risk", params={"top": top})
    if data: st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)

elif page == "Employee":
    emp_id = st.number_input("Employee DB id", min_value=1, step=1)
    if st.button("Score / refresh"):
        res = call("POST", f"/employees/{emp_id}/predict")
        if res:
            st.metric("Attrition risk", f"{res['risk']:.1%}", res["band"].upper())
            a, b = st.columns(2)
            with a:
                st.subheader("Why (top drivers)"); st.dataframe(pd.DataFrame(res["drivers"]), hide_index=True)
            with b:
                st.subheader("What could help"); st.dataframe(pd.DataFrame(res["recommendations"]), hide_index=True)
            st.session_state["recs"] = res["recommendations"]
    recs = st.session_state.get("recs", [])
    if recs:
        pick = st.selectbox("Create intervention", [r["action"] for r in recs]); owner = st.text_input("Owner"); notes = st.text_area("Notes")
        if st.button("Create"):
            gain = next(r["risk_reduction"] for r in recs if r["action"] == pick)
            if call("POST", "/interventions", json={"employee_id": int(emp_id), "action": pick, "owner": owner, "notes": notes, "expected_reduction": gain}):
                st.success("Intervention created")
    ints = call("GET", f"/employees/{int(emp_id)}/interventions")
    if ints: st.subheader("Interventions"); st.dataframe(pd.DataFrame(ints), hide_index=True)

elif page == "Import CSV":
    f = st.file_uploader("CSV with the EmployeeIn columns", type="csv")
    if f and st.button("Import & score"):
        res = call("POST", "/employees/bulk", files={"file": (f.name, f.getvalue(), "text/csv")})
        if res: st.success(f"Imported {res['imported']} rows"); st.write(res["errors"]) if res["error_count"] else None

elif page == "Fairness":
    d = call("GET", "/analytics/fairness")
    if d and d["groups"]:
        st.dataframe(pd.DataFrame(d["groups"]), use_container_width=True, hide_index=True); st.caption(d["note"])
