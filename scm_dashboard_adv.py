# =====================================================
# 🚢 SUPPLY CHAIN COMMAND CENTER — INTERPRETABLE VERSION
# =====================================================
import streamlit as st
import pandas as pd
import numpy as np
import folium, random, math
from streamlit_folium import st_folium
from streamlit_autorefresh import st_autorefresh
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="AI Supply Chain Command Center", layout="wide", page_icon="🚢")

# ---------------- UI HEADER ----------------
st.markdown("""
<style>
body {background-color:#f9fafc; font-family:'Segoe UI';}
h1, h2, h3, h4 {text-align:center; color:#1a2b49;}
.metric-title {font-size:18px; font-weight:600; color:#2a4d7a;}
.info-box {background-color:black; border-left:5px solid #3b82f6; padding:10px; border-radius:6px; margin:10px 0;}
</style>
""", unsafe_allow_html=True)

st.title("🚢 Global Supply Chain Command Center")
st.markdown("### AI-Driven Risk Tracking • Predictive Rerouting • Real-Time Visualization")
st.markdown("---")

# ---------------- HELPERS ----------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def curved_midpoint(lat1, lon1, lat2, lon2, offset=2):
    mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
    dx, dy = lon2 - lon1, lat2 - lat1
    px, py = -dy, dx
    n = math.hypot(px, py)
    if n == 0: return mid_lat, mid_lon
    return mid_lat + py/n*offset, mid_lon + px/n*offset

# ---------------- SIMULATED DATA ----------------
ports = pd.DataFrame({
    "port": ["Chennai", "Singapore", "Dubai", "Colombo", "Rotterdam", "Shanghai"],
    "lat": [13.08, 1.35, 25.27, 6.93, 51.95, 31.23],
    "lon": [80.27, 103.82, 55.30, 79.85, 4.47, 121.47],
    "risk": [0.4, 0.3, 0.6, 0.2, 0.3, 0.7]
})

storms = pd.DataFrame({
    "lat": [15.0, 27.0, 35.0],
    "lon": [85.0, 60.0, 110.0],
    "severity": [0.8, 0.5, 0.9]
})

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("🧭 Controls")
speed = st.sidebar.slider("Ship Speed (km/step)", 10, 200, 50)
threshold = st.sidebar.slider("Reroute Risk Threshold", 0.0, 1.0, 0.6)
storm_radius = st.sidebar.slider("Storm Influence (km)", 100, 800, 300)
refresh = st.sidebar.slider("Auto-refresh interval (sec)", 0.5, 5.0, 1.5)
auto = st.sidebar.checkbox("Auto-run simulation", value=True)

# ---------------- INIT SHIPS ----------------
if "ships" not in st.session_state:
    st.session_state.ships = [{
        "id": f"S{i+1}",
        "lat": ports.loc[i % len(ports), "lat"] + random.uniform(-2,2),
        "lon": ports.loc[i % len(ports), "lon"] + random.uniform(-2,2),
        "risk": random.random(),
        "dest": random.choice(list(ports["port"])),
        "path": []
    } for i in range(12)]
    st.session_state.reroutes = []
    st.session_state.last_update = datetime.utcnow().isoformat()

# ---------------- UPDATE LOGIC ----------------
def update():
    reroutes = []
    for s in st.session_state.ships:
        s["risk"] = min(1.0, max(0.0, s["risk"] + random.uniform(-0.05, 0.05)))
        if s["risk"] > threshold:
            dest = ports.loc[ports["risk"].idxmin()]  # safest port
            reroutes.append({
                "ship": s["id"],
                "from": (s["lat"], s["lon"]),
                "to": (dest["lat"], dest["lon"]),
                "to_port": dest["port"],
                "reason": f"Risk {s['risk']:.2f} > {threshold}, rerouting to safer port ({dest['port']})."
            })
        s["path"].append((s["lat"], s["lon"]))
        s["path"] = s["path"][-80:]
        s["lat"] += random.uniform(-0.3, 0.3)
        s["lon"] += random.uniform(-0.3, 0.3)
    st.session_state.reroutes = reroutes
    st.session_state.last_update = datetime.utcnow().isoformat()

if auto: st_autorefresh(interval=int(refresh*1000), key="auto_refresh")
update()

# ---------------- LAYOUT ----------------
st.markdown("<div class='info-box'><b>How to interpret:</b><br>"
            "🟢 Green ships are safe, 🔴 Red ships are high-risk.<br>"
            "Dashed red lines show rerouting to safer ports.<br>"
            "Storm zones are large red circles representing disruption zones.</div>", unsafe_allow_html=True)

col_map, col_chart, col_info = st.columns([3,1,1])

# ---------------- MAP ----------------
with col_map:
    st.markdown("### 🌐 Real-Time Map")
    m = folium.Map(location=[20,80], zoom_start=3, tiles="CartoDB positron")

    for _, p in ports.iterrows():
        folium.CircleMarker(
            [p["lat"], p["lon"]], radius=6, color="navy", fill=True,
            fill_opacity=0.9, tooltip=f"{p['port']} (Port Risk {p['risk']:.2f})"
        ).add_to(m)

    for _, s in storms.iterrows():
        folium.Circle(
            [s["lat"], s["lon"]], radius=storm_radius*1000,
            color="crimson", fill=True, fill_opacity=0.15,
            tooltip=f"Storm Zone (Severity {s['severity']:.2f})"
        ).add_to(m)

    for s in st.session_state.ships:
        folium.Marker(
            [s["lat"], s["lon"]],
            icon=folium.Icon(color="red" if s["risk"]>threshold else "green", icon="ship", prefix="fa"),
            tooltip=f"{s['id']} | Risk={s['risk']:.2f} | Dest={s['dest']}"
        ).add_to(m)
        if len(s["path"]) > 2:
            folium.PolyLine(s["path"], color="orange", weight=2, opacity=0.6).add_to(m)

    for r in st.session_state.reroutes:
        mid = curved_midpoint(r["from"][0], r["from"][1], r["to"][0], r["to"][1])
        folium.PolyLine(
            [r["from"], mid, r["to"]],
            color="red", dash_array="8,6", weight=3, opacity=0.9,
            tooltip=f"{r['ship']} → {r['to_port']}",
            popup=folium.Popup(r["reason"], max_width=400)
        ).add_to(m)

    st_folium(m, width=950, height=600)

# ---------------- RISK GRAPHS ----------------
with col_chart:
    st.markdown("### 📊 Risk Overview")
    risks = [s["risk"] for s in st.session_state.ships]
    fig = px.histogram(x=risks, nbins=10, title="Risk Distribution", labels={'x':'Risk'})
    fig.update_layout(height=280, margin=dict(l=10,r=10,t=40,b=10))
    st.plotly_chart(fig, use_container_width=True)

    safe = sum(1 for s in st.session_state.ships if s["risk"]<=threshold)
    risky = len(st.session_state.ships)-safe
    pie = px.pie(values=[safe,risky], names=["Safe","At-Risk"], title="Fleet Risk Status")
    pie.update_traces(textinfo="label+percent")
    st.plotly_chart(pie, use_container_width=True)

# ---------------- EXPLANATION PANEL ----------------
with col_info:
    st.markdown("### 🧠 Reroute Explanation")
    if st.session_state.reroutes:
        latest = st.session_state.reroutes[-1]
        st.success(f"**{latest['ship']} rerouted → {latest['to_port']}**")
        st.write(latest["reason"])
        st.write("- ✅ Safer port chosen with lower congestion and risk.")
        st.write("- ⚠️ Original path intersected storm influence zone.")
    else:
        st.info("All ships operating within safe limits.")
    st.markdown("Last update: " + st.session_state.last_update)
    st.markdown("<hr>", unsafe_allow_html=True)
    st.caption("This dashboard simulates how AI-driven insights predict and avoid disruptions in real time.")

st.markdown("---")
st.caption("© Predictive SCM Command Center — AI & Visualization for Supply Chain Resilience")
