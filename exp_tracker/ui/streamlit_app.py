"""
Streamlit dashboard for experiment tracking visualization.
"""
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any
from uuid import UUID

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests


# Configuration
API_URL = os.getenv("TRACKER_API_URL", "http://localhost:8000").rstrip("/")


# Helper functions
def get_stats() -> Dict[str, Any]:
    """Get experiment statistics."""
    response = requests.get(f"{API_URL}/api/runs/stats")
    response.raise_for_status()
    return response.json()


def get_runs(
    limit: int = 100,
    status: str = None,
    tags: str = None
) -> List[Dict[str, Any]]:
    """Get list of runs."""
    params = {"limit": limit}
    if status:
        params["status"] = status
    if tags:
        params["tags"] = tags

    response = requests.get(f"{API_URL}/api/runs/", params=params)
    response.raise_for_status()
    return response.json()


def search_runs(query: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Search runs."""
    params = {"query": query, "limit": limit}
    response = requests.get(f"{API_URL}/api/runs/search", params=params)
    response.raise_for_status()
    return response.json()


def get_run(run_id: str) -> Dict[str, Any]:
    """Get run details."""
    response = requests.get(f"{API_URL}/api/runs/{run_id}")
    response.raise_for_status()
    return response.json()


def get_metrics(run_id: str, name: str = None) -> List[Dict[str, Any]]:
    """Get metrics for a run."""
    params = {}
    if name:
        params["name"] = name

    response = requests.get(f"{API_URL}/api/runs/{run_id}/metrics/", params=params)
    response.raise_for_status()
    return response.json()


def get_metric_names(run_id: str) -> List[str]:
    """Get unique metric names for a run."""
    response = requests.get(f"{API_URL}/api/runs/{run_id}/metrics/names")
    response.raise_for_status()
    return response.json()


def get_parameters(run_id: str) -> Dict[str, Any]:
    """Get parameters for a run."""
    response = requests.get(f"{API_URL}/api/runs/{run_id}/parameters/dict")
    response.raise_for_status()
    return response.json()


def get_artifacts(run_id: str) -> List[Dict[str, Any]]:
    """Get artifacts for a run."""
    response = requests.get(f"{API_URL}/api/runs/{run_id}/artifacts/")
    response.raise_for_status()
    return response.json()


# Page configuration
st.set_page_config(
    page_title="ML Experiment Tracker",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Sidebar
st.sidebar.title("🔬 Experiment Tracker")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Runs", "Run Details", "Compare Runs", "Search"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### API Status")

try:
    response = requests.get(f"{API_URL}/health", timeout=2)
    if response.status_code == 200:
        st.sidebar.success("✅ API Connected")
    else:
        st.sidebar.error("❌ API Error")
except Exception as e:
    st.sidebar.error(f"❌ API Offline")


# Dashboard Page
if page == "Dashboard":
    st.title("📊 Experiment Dashboard")

    try:
        stats = get_stats()

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Runs", stats["total_runs"])

        with col2:
            st.metric("Running", stats["running_runs"], delta=None, delta_color="normal")

        with col3:
            st.metric("Completed", stats["completed_runs"])

        with col4:
            st.metric("Failed", stats["failed_runs"])

        st.markdown("---")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Metrics", f"{stats['total_metrics']:,}")

        with col2:
            st.metric("Total Parameters", f"{stats['total_parameters']:,}")

        with col3:
            st.metric("Total Artifacts", f"{stats['total_artifacts']:,}")

        st.markdown("---")

        # Recent runs
        st.subheader("📝 Recent Runs")

        runs = get_runs(limit=20)

        if runs:
            df = pd.DataFrame(runs)
            df["created_at"] = pd.to_datetime(df["created_at"])

            # Display table
            display_cols = ["name", "status", "created_at", "user"]
            display_df = df[display_cols].copy()
            display_df["created_at"] = display_df["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            # Status distribution chart
            st.subheader("📈 Run Status Distribution")
            status_counts = df["status"].value_counts()

            fig = px.pie(
                values=status_counts.values,
                names=status_counts.index,
                title="Runs by Status"
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No runs found. Start tracking experiments!")

    except Exception as e:
        st.error(f"Error loading dashboard: {e}")


# Runs Page
elif page == "Runs":
    st.title("🏃 Experiment Runs")

    # Filters
    col1, col2, col3 = st.columns(3)

    with col1:
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", "running", "completed", "failed", "terminated"]
        )

    with col2:
        limit = st.number_input("Limit", min_value=10, max_value=500, value=50, step=10)

    with col3:
        tags_filter = st.text_input("Filter by Tags (comma-separated)")

    try:
        # Get runs
        runs = get_runs(
            limit=limit,
            status=None if status_filter == "All" else status_filter,
            tags=tags_filter if tags_filter else None
        )

        if runs:
            df = pd.DataFrame(runs)
            df["created_at"] = pd.to_datetime(df["created_at"])

            st.write(f"**Total: {len(df)} runs**")

            # Display table with clickable links
            for _, run in df.iterrows():
                with st.expander(f"**{run['name']}** - {run['status']} - {run['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                    col1, col2 = st.columns(2)

                    with col1:
                        st.write(f"**ID:** `{run['id']}`")
                        st.write(f"**Status:** {run['status']}")
                        st.write(f"**Created:** {run['created_at'].strftime('%Y-%m-%d %H:%M:%S')}")

                    with col2:
                        if run.get("user"):
                            st.write(f"**User:** {run['user']}")
                        if run.get("tags"):
                            st.write(f"**Tags:** {', '.join(run['tags'])}")
                        if run.get("description"):
                            st.write(f"**Description:** {run['description']}")

                    if st.button(f"View Details", key=f"view_{run['id']}"):
                        st.session_state["selected_run_id"] = run["id"]
                        st.rerun()

        else:
            st.info("No runs found.")

    except Exception as e:
        st.error(f"Error loading runs: {e}")


# Run Details Page
elif page == "Run Details":
    st.title("🔍 Run Details")

    # Run selection
    run_id = st.text_input(
        "Enter Run ID",
        value=st.session_state.get("selected_run_id", "")
    )

    if run_id:
        try:
            run = get_run(run_id)

            # Run info
            st.subheader("ℹ️ Run Information")

            col1, col2 = st.columns(2)

            with col1:
                st.write(f"**Name:** {run['name']}")
                st.write(f"**Status:** {run['status']}")
                st.write(f"**Created:** {run['created_at']}")

            with col2:
                if run.get("user"):
                    st.write(f"**User:** {run['user']}")
                if run.get("tags"):
                    st.write(f"**Tags:** {', '.join(run['tags'])}")

            if run.get("description"):
                st.write(f"**Description:** {run['description']}")

            st.markdown("---")

            # Parameters
            st.subheader("⚙️ Parameters")
            try:
                params = get_parameters(run_id)
                if params:
                    params_df = pd.DataFrame([
                        {"Parameter": k, "Value": v}
                        for k, v in params.items()
                    ])
                    st.dataframe(params_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No parameters logged.")
            except Exception as e:
                st.error(f"Error loading parameters: {e}")

            st.markdown("---")

            # Metrics
            st.subheader("📊 Metrics")
            try:
                metric_names = get_metric_names(run_id)

                if metric_names:
                    selected_metrics = st.multiselect(
                        "Select metrics to visualize",
                        metric_names,
                        default=metric_names[:3]  # Default to first 3
                    )

                    if selected_metrics:
                        for metric_name in selected_metrics:
                            metrics = get_metrics(run_id, name=metric_name)

                            if metrics:
                                df = pd.DataFrame(metrics)
                                df["timestamp"] = pd.to_datetime(df["timestamp"])

                                fig = px.line(
                                    df,
                                    x="step",
                                    y="value",
                                    title=f"{metric_name}",
                                    markers=True
                                )
                                fig.update_layout(
                                    xaxis_title="Step",
                                    yaxis_title="Value"
                                )
                                st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No metrics logged.")
            except Exception as e:
                st.error(f"Error loading metrics: {e}")

            st.markdown("---")

            # Artifacts
            st.subheader("📦 Artifacts")
            try:
                artifacts = get_artifacts(run_id)

                if artifacts:
                    artifacts_df = pd.DataFrame(artifacts)
                    display_cols = ["name", "artifact_type", "size_bytes", "created_at"]
                    st.dataframe(
                        artifacts_df[display_cols],
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info("No artifacts logged.")
            except Exception as e:
                st.error(f"Error loading artifacts: {e}")

        except Exception as e:
            st.error(f"Error loading run details: {e}")
    else:
        st.info("Enter a Run ID to view details.")


# Compare Runs Page
elif page == "Compare Runs":
    st.title("🔄 Compare Runs")

    # Run selection
    st.write("Enter Run IDs to compare (one per line):")
    run_ids_text = st.text_area("Run IDs", height=150)

    if run_ids_text:
        run_ids = [rid.strip() for rid in run_ids_text.split("\n") if rid.strip()]

        if len(run_ids) < 2:
            st.warning("Please enter at least 2 run IDs to compare.")
        elif len(run_ids) > 10:
            st.warning("Maximum 10 runs can be compared at once.")
        else:
            try:
                # Load runs
                runs = []
                for run_id in run_ids:
                    run = get_run(run_id)
                    runs.append(run)

                # Parameters comparison
                st.subheader("⚙️ Parameters Comparison")

                all_params = {}
                for run in runs:
                    params = get_parameters(run["id"])
                    all_params[run["name"]] = params

                if all_params:
                    params_df = pd.DataFrame(all_params).T
                    st.dataframe(params_df, use_container_width=True)
                else:
                    st.info("No parameters to compare.")

                st.markdown("---")

                # Metrics comparison
                st.subheader("📊 Metrics Comparison")

                # Get all unique metric names
                all_metric_names = set()
                for run in runs:
                    metric_names = get_metric_names(run["id"])
                    all_metric_names.update(metric_names)

                if all_metric_names:
                    selected_metric = st.selectbox(
                        "Select metric to compare",
                        sorted(all_metric_names)
                    )

                    if selected_metric:
                        # Load metrics for all runs
                        fig = go.Figure()

                        for run in runs:
                            metrics = get_metrics(run["id"], name=selected_metric)

                            if metrics:
                                df = pd.DataFrame(metrics)
                                fig.add_trace(go.Scatter(
                                    x=df["step"],
                                    y=df["value"],
                                    mode="lines+markers",
                                    name=run["name"]
                                ))

                        fig.update_layout(
                            title=f"{selected_metric} - Comparison",
                            xaxis_title="Step",
                            yaxis_title="Value",
                            hovermode="x unified"
                        )

                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No metrics to compare.")

            except Exception as e:
                st.error(f"Error comparing runs: {e}")


# Search Page
elif page == "Search":
    st.title("🔍 Search Runs")

    query = st.text_input("Search by name or description")

    if query:
        try:
            runs = search_runs(query, limit=50)

            if runs:
                st.write(f"**Found {len(runs)} runs**")

                df = pd.DataFrame(runs)
                df["created_at"] = pd.to_datetime(df["created_at"])

                for _, run in df.iterrows():
                    with st.expander(f"**{run['name']}** - {run['created_at'].strftime('%Y-%m-%d %H:%M')}"):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.write(f"**ID:** `{run['id']}`")
                            st.write(f"**Status:** {run['status']}")
                            st.write(f"**Metrics:** {run.get('metrics_count', 0)}")

                        with col2:
                            st.write(f"**Parameters:** {run.get('parameters_count', 0)}")
                            st.write(f"**Artifacts:** {run.get('artifacts_count', 0)}")

                        if st.button(f"View Details", key=f"search_{run['id']}"):
                            st.session_state["selected_run_id"] = run["id"]
                            st.rerun()
            else:
                st.info("No runs found matching your query.")

        except Exception as e:
            st.error(f"Error searching runs: {e}")
    else:
        st.info("Enter a search query to find runs.")


# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info(
    "ML Experiment Tracker v1.0.0\n\n"
    "Track, visualize, and compare your ML experiments."
)


if __name__ == "__main__":
    pass
