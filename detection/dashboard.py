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

from live_status import read_live  # noqa: E402
from database import (  # noqa: E402
    DATABASE_PATH, SOURCE_TYPES, classify_source, get_all_incidents, initialize_database,
)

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
    "Near machinery": "#7b3fbf",
}
TYPE_LABELS = {
    "RESTRICTED_ZONE": "Restricted zone",
    "PPE_VIOLATION": "Missing PPE",
    "ZONE_AND_PPE": "Zone + missing PPE",
    "MACHINERY_PROXIMITY": "Near machinery",
}


AI_LABELS = {
    "confirmed": "Confirmed by AI",
    "rejected": "False alarm (AI)",
    "uncertain": "AI unsure",
    "error": "AI check failed",
}
AI_COLOURS = {"confirmed": "red", "rejected": "green", "uncertain": "orange", "error": "gray"}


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
        "ai_verdict", "ai_note",
    ])
    frame["ai_label"] = frame["ai_verdict"].map(AI_LABELS).fillna("Not checked")
    frame["time"] = pd.to_datetime(frame["timestamp"].map(_parse_time))
    frame["date"] = frame["time"].dt.date
    frame["type_label"] = frame["incident_type"].map(TYPE_LABELS).fillna(frame["incident_type"])
    frame["source_type"] = frame["source"].map(classify_source)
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
    present = [t for t in SOURCE_TYPES if t in set(all_incidents["source_type"])]
    chosen_sources = st.multiselect(
        "Data source", present, default=present,
        help="Live camera = webcam runs; Image files / Video file = test inputs; "
             "Earlier records = incidents logged before sources were recorded.",
    )
    types = sorted(all_incidents["incident_type"].unique())
    chosen_types = st.multiselect(
        "Incident type", types, default=types,
        format_func=lambda t: TYPE_LABELS.get(t, t),
    )
    chosen_levels = st.multiselect("Risk level", LEVEL_ORDER, default=LEVEL_ORDER)
    ai_present = [a for a in [*AI_LABELS.values(), "Not checked"]
                  if a in set(all_incidents["ai_label"])]
    chosen_ai = st.multiselect(
        "AI check", ai_present, default=ai_present,
        help="Result of the second-stage AI (Gemini) check. Untick "
             "'False alarm (AI)' to hide incidents the AI rejected.",
    )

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
        frame["incident_type"].isin(chosen_types)
        & frame["risk_level"].isin(chosen_levels)
        & frame["source_type"].isin(chosen_sources)
        & frame["ai_label"].isin(chosen_ai)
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
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Incidents", len(incidents))
    c2.metric("High risk", int((incidents["risk_level"] == "HIGH").sum()))
    c3.metric("PPE violations", int(incidents["incident_type"].isin(["PPE_VIOLATION", "ZONE_AND_PPE"]).sum()))
    c4.metric("Zone violations", int(incidents["incident_type"].isin(["RESTRICTED_ZONE", "ZONE_AND_PPE"]).sum()))
    c5.metric("Near machinery", int(incidents["description"].str.contains("machinery", na=False).sum()))
    c6.metric("Today", int((incidents["date"] == today).sum()))
    checked = incidents[incidents["ai_verdict"].isin(["confirmed", "rejected", "uncertain"])]
    if not checked.empty:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("AI-verified incidents", len(checked))
        a2.metric("Confirmed by AI", int((checked["ai_verdict"] == "confirmed").sum()))
        a3.metric("False alarms caught", int((checked["ai_verdict"] == "rejected").sum()),
                  help="Incidents the AI (Gemini) judged to be false detections - "
                       "no phone alert was sent for these.")
        a4.metric("AI unsure", int((checked["ai_verdict"] == "uncertain").sum()))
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
        if isinstance(latest["ai_verdict"], str):
            colour = AI_COLOURS.get(latest["ai_verdict"], "gray")
            st.markdown(f"**AI check:** :{colour}[**{latest['ai_label']}**]")
            if isinstance(latest["ai_note"], str):
                st.caption(latest["ai_note"])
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
        "worker_count", "ppe_missing", "description", "ai_label", "ai_note",
        "source_type", "source",
    ]].rename(columns={
        "id": "ID", "time": "Time", "type_label": "Type", "risk_score": "Risk score",
        "risk_level": "Risk level", "worker_count": "Workers", "ppe_missing": "Missing PPE",
        "description": "Description", "ai_label": "AI check", "ai_note": "AI explanation",
        "source_type": "Source", "source": "Input",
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
                caption=f"#{row['id']} {row['type_label']} · {row['risk_level']} · {row['time']:%H:%M:%S}"
                        + (f" · {row['ai_label']}" if isinstance(row["ai_verdict"], str) else ""),
            )


LEVEL_COLOURS = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}
STATUS_TEXT = {
    "ZONE_AND_PPE": "ALERT: worker without PPE in restricted zone",
    "RESTRICTED_ZONE": "WARNING: worker in restricted zone",
    "PPE_VIOLATION": "WARNING: missing PPE",
    "MACHINERY_PROXIMITY": "WARNING: worker near heavy machinery",
    "MACHINERY": "WARNING: worker near heavy machinery",
}


@st.fragment(run_every=timedelta(seconds=1) if auto_refresh else None)
def live_panel():
    status, frame, is_live = read_live()
    header, badge = st.columns([4, 1])
    header.subheader("Live monitor")
    if is_live:
        badge.success("● LIVE")
    else:
        badge.warning("○ OFFLINE")

    if status is None:
        st.info("The monitor is not running. Start it in another terminal with  "
                "`python detection/yolo_camera.py`  and the live view appears here.")
        return

    left, right = st.columns([3, 2])
    with left:
        if frame:
            caption = f"Source: {status.get('source')} · {status.get('updated', '')}"
            if not is_live:
                caption = "Last frame before the monitor stopped · " + caption
            st.image(frame, caption=caption, width="stretch")
    with right:
        level = status.get("risk_level", "LOW")
        colour = LEVEL_COLOURS.get(level, "gray")
        st.markdown(f"### :{colour}[{level} RISK · {status.get('risk_score', 0)}/100]")
        condition = status.get("condition")
        for part in (condition or "").split("+"):
            if part in STATUS_TEXT:
                (st.error if level == "HIGH" else st.warning)(STATUS_TEXT[part])
        if not condition:
            st.success("Safety status: normal")
        m1, m2, m3 = st.columns(3)
        m1.metric("Workers", status.get("worker_count", 0))
        m2.metric("In zone", status.get("workers_in_zone", 0))
        m3.metric("FPS", status.get("fps") or "-")
        workers = status.get("workers") or []
        if workers:
            table = pd.DataFrame(workers).rename(columns={
                "id": "ID", "helmet": "Helmet", "vest": "Vest", "mask": "Mask",
                "in_zone": "In zone", "seconds_in_zone": "Seconds in zone",
                "near_machinery": "Near machinery",
            })
            if "Near machinery" in table and table["Near machinery"].isna().all():
                table = table.drop(columns="Near machinery")
            st.dataframe(table, hide_index=True, width="stretch")

    st.divider()


live_panel()

live_section()
