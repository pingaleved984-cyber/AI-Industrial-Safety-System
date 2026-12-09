"""
Streamlit dashboard for the AI-Powered Industrial Safety Intelligence System.

Run from the project folder:
    streamlit run detection/dashboard.py
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

# Make sure Python can find files inside detection/
DETECTION_FOLDER = Path(__file__).resolve().parent
PROJECT_FOLDER = DETECTION_FOLDER.parent
sys.path.insert(0, str(DETECTION_FOLDER))

from database import DATABASE_PATH, get_all_incidents, initialize_database  # noqa: E402

st.set_page_config(
    page_title="Industrial Safety Dashboard",
    page_icon="🦺",
    layout="wide",
)

LEVEL_ORDER = ["HIGH", "MEDIUM", "LOW"]
TYPE_COLOURS = {
    "Missing PPE": "#ff9f40",
    "Restricted zone": "#e8504d",
    "Zone + missing PPE": "#8b0000",
}
TYPE_LABELS = {
    "RESTRICTED_ZONE": "Restricted zone",
    "PPE_VIOLATION": "Missing PPE",
    "ZONE_AND_PPE": "Zone + missing PPE",
}


def _parse_time(value):
    try:
        return datetime.fromisoformat(value).replace(tzinfo=None)
    except (TypeError, ValueError):
        return pd.NaT


def load_incidents():
    initialize_database()
    rows = get_all_incidents()
    frame = pd.DataFrame(rows, columns=[
        "id", "timestamp", "incident_type", "risk_score", "risk_level",
        "description", "worker_count", "ppe_missing", "snapshot_path", "source",
    ])
    frame["time"] = pd.to_datetime(frame["timestamp"].map(_parse_time))
    frame["date"] = frame["time"].dt.date
    frame["type_label"] = frame["incident_type"].map(TYPE_LABELS).fillna(frame["incident_type"])
    return frame


def snapshot_file(relative):
    if not isinstance(relative, str) or not relative:
        return None
    path = Path(relative)
    if not path.is_absolute():
        path = PROJECT_FOLDER / path
    return path if path.exists() else None


# --------------------------------------------------------------------------- #
st.title("AI Industrial Safety Dashboard")
st.caption("Industrial Safety Intelligence System · PPE compliance, restricted zones and risk")

try:
    all_incidents = load_incidents()
except Exception as error:
    st.error("Unable to load safety incident data.")
    st.exception(error)
    st.stop()

# Sidebar --------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    types = sorted(all_incidents["incident_type"].unique())
    chosen_types = st.multiselect(
        "Incident type", types, default=types,
        format_func=lambda t: TYPE_LABELS.get(t, t),
    )
    chosen_levels = st.multiselect("Risk level", LEVEL_ORDER, default=LEVEL_ORDER)

    if all_incidents["time"].notna().any():
        first = all_incidents["time"].min().date()
        last = max(all_incidents["time"].max().date(), datetime.now().date())
    else:
        first = last = datetime.now().date()
    date_range = st.date_input("Date range", value=(first, last), min_value=first, max_value=last)

    st.header("Live updates")
    auto_refresh = st.toggle("Auto-refresh", value=True)
    refresh_seconds = st.slider("Refresh every (seconds)", 2, 60, 5)

    st.divider()
    st.caption(f"Database: {DATABASE_PATH.name}")


def apply_filters(frame):
    filtered = frame[
        frame["incident_type"].isin(chosen_types) & frame["risk_level"].isin(chosen_levels)
    ]
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = date_range
        filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]
    return filtered


@st.fragment(run_every=timedelta(seconds=refresh_seconds) if auto_refresh else None)
def live_section():
    incidents = apply_filters(load_incidents())
    today = datetime.now().date()

    # KPIs -----------------------------------------------------------------
    st.subheader("Safety overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Incidents", len(incidents))
    c2.metric("High risk", int((incidents["risk_level"] == "HIGH").sum()))
    c3.metric("PPE violations", int(incidents["incident_type"].isin(["PPE_VIOLATION", "ZONE_AND_PPE"]).sum()))
    c4.metric("Zone violations", int(incidents["incident_type"].isin(["RESTRICTED_ZONE", "ZONE_AND_PPE"]).sum()))
    c5.metric("Today", int((incidents["date"] == today).sum()))
    st.caption(f"Last updated {datetime.now().strftime('%H:%M:%S')}")

    if incidents.empty:
        st.warning("No incidents match the filters. Run the monitor "
                   "(python detection/yolo_camera.py) to record some.")
        return

    # Latest incident --------------------------------------------------------
    latest = incidents.iloc[0]
    st.subheader("Latest incident")
    left, right = st.columns([2, 3])
    with left:
        level_colour = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}.get(latest["risk_level"], "gray")
        st.markdown(
            f"**#{latest['id']} · {latest['type_label']}**  \n"
            f"{latest['time']:%d %b %Y, %H:%M:%S}  \n"
            f"Risk: :{level_colour}[**{latest['risk_level']} ({latest['risk_score']}/100)**]  \n"
            f"{latest['description']}"
        )
        if pd.notna(latest["worker_count"]):
            st.write(f"Workers in frame: {int(latest['worker_count'])}")
        if isinstance(latest["ppe_missing"], str):
            st.write(f"Missing PPE: {latest['ppe_missing']}")
    with right:
        image = snapshot_file(latest["snapshot_path"])
        if image:
            st.image(str(image), caption="Incident snapshot", width="stretch")
        else:
            st.info("No snapshot stored for this incident.")

    # Charts -----------------------------------------------------------------
    st.subheader("Trends")
    t1, t2 = st.columns([3, 2])
    with t1:
        st.markdown("**Incidents per day, by type**")
        per_day = (
            incidents.groupby(["date", "type_label"]).size()
            .unstack(fill_value=0).sort_index()
        )
        per_day.index = per_day.index.astype(str)
        st.bar_chart(per_day, color=[TYPE_COLOURS.get(c, "#888888") for c in per_day.columns])
    with t2:
        st.markdown("**Incidents by risk level**")
        by_level = (
            incidents["risk_level"].value_counts().reindex(LEVEL_ORDER, fill_value=0)
            .rename_axis("Risk level").reset_index(name="Incidents")
        )
        st.bar_chart(by_level, x="Risk level", y="Incidents", sort=False, color="#d62728")

    ppe = incidents["ppe_missing"].dropna()
    if not ppe.empty:
        st.markdown("**Missing PPE items (number of incidents)**")
        items = ppe.str.split(", ").explode().value_counts()
        items.index = items.index.map({"hardhat": "hard hat", "vest": "safety vest", "mask": "mask"}.get)
        st.bar_chart(items, horizontal=True, color="#ff7f0e")

    # Table ------------------------------------------------------------------
    st.subheader("Incident history")
    table = incidents[[
        "id", "time", "type_label", "risk_score", "risk_level",
        "worker_count", "ppe_missing", "description", "source",
    ]].rename(columns={
        "id": "ID", "time": "Time", "type_label": "Type", "risk_score": "Risk score",
        "risk_level": "Risk level", "worker_count": "Workers", "ppe_missing": "Missing PPE",
        "description": "Description", "source": "Source",
    })
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "Risk score": st.column_config.ProgressColumn(
                "Risk score", min_value=0, max_value=100, format="%d"
            ),
            "Time": st.column_config.DatetimeColumn("Time", format="DD MMM YYYY, HH:mm:ss"),
        },
    )
    st.download_button(
        "Download CSV", table.to_csv(index=False).encode("utf-8"),
        file_name="safety_incidents.csv", mime="text/csv",
    )

    # Snapshot gallery -------------------------------------------------------
    with_images = []
    for _, row in incidents.head(60).iterrows():
        path = snapshot_file(row["snapshot_path"])
        if path:
            with_images.append((row, path))
        if len(with_images) == 6:
            break
    if with_images:
        st.subheader("Recent incident snapshots")
        columns = st.columns(3)
        for i, (row, path) in enumerate(with_images):
            columns[i % 3].image(
                str(path), width="stretch",
                caption=f"#{row['id']} {row['type_label']} · {row['risk_level']} · {row['time']:%H:%M:%S}",
            )


live_section()
