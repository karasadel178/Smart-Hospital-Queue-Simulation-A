from pathlib import Path
import pandas as pd
import streamlit as st
from Smart_Hospital_Simulation import DEPARTMENTS, STAFF_IDS, run_replications_crn

st.set_page_config(page_title="Smart Hospital Simulation", page_icon="🏥", layout="wide")
st.title("🏥 Smart Hospital Queue Simulation")
st.caption("BAS221 Modeling and Simulation, Sphinx University. Supervised by Dr. Amr A. Hassanain.")

SCENARIOS = {
    "A: Baseline": ([2, 2, 2, 3, 2, 1, 2], "fcfs_shared"),
    "B: +4 doctors": ([2, 2, 4, 5, 2, 1, 2], "fcfs_shared"),
    "C: +3 front desk": ([4, 3, 2, 3, 2, 1, 2], "fcfs_shared"),
    "D: Priority + balanced": ([2, 3, 3, 5, 3, 2, 3], "priority_shared"),
    "Optimized": ([3, 2, 2, 4, 2, 2, 3], "priority_shared"),
}

@st.cache_data
def run(staff, policy, rate, reps):
    return run_replications_crn(dict(zip(STAFF_IDS, staff)), policy, rate, reps=reps)

with st.sidebar:
    st.header("Settings")
    name = st.selectbox("Scenario", list(SCENARIOS))
    base, pol = SCENARIOS[name]
    policy = st.radio("Queue policy", ["fcfs_shared", "priority_shared"],
                      index=int(pol == "priority_shared"), key=f"p{name}",
                      format_func=lambda p: "Priority" if p.startswith("priority") else "First come, first served")
    staff = tuple(st.slider(d[1], 1, 8, n, key=f"{name}{d[0]}") for d, n in zip(DEPARTMENTS, base))
    rate = st.slider("Patients per hour", 12, 27, 18)
    reps = st.slider("Replications", 5, 50, 25)

live, results, compare = st.tabs(["Live animation", "Results", "Compare scenarios"])

with live:
    st.info("This animation has its own controls inside it; the sidebar applies to the other two tabs.")
    st.iframe(Path(__file__).with_name("hospital_sim.html"), height=1600)

with results:
    r = run(staff, policy, rate, reps)
    cols = st.columns(4)
    cols[0].metric("Average wait (min)", f"{r['avg_wait']:.1f}")
    cols[1].metric("Red patients' wait (min)", f"{r['er_wait']:.1f}")
    cols[2].metric("Left without care", f"{r['abandon_pct']:.1f}%")
    cols[3].metric("Staff cost per hour", f"${r['cost']:,.0f}")
    if r["cost"] > 1350:
        st.warning("This setup is over the $1,350 per hour budget.")
    df = pd.DataFrame([{"Department": d[1], "Utilization": r["depts"][d[0]]["util"],
                        "Wait (min)": r["depts"][d[0]]["wait"]} for d in DEPARTMENTS]).set_index("Department")
    for col in df.columns:
        st.subheader(col)
        st.bar_chart(df[col])

with compare:
    rows = []
    for n, (s, p) in SCENARIOS.items():
        x = run(tuple(s), p, rate, reps)
        rows.append({"Scenario": n, "Average wait": x["avg_wait"], "Red wait": x["er_wait"],
                     "Left %": x["abandon_pct"], "Cost/hr": x["cost"]})
    t = pd.DataFrame(rows).set_index("Scenario")
    st.dataframe(t.style.format("{:.1f}"), width="stretch")
    st.bar_chart(t["Average wait"])
