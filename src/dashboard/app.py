"""
Streamlit Dashboard for Warehouse Inventory Vision System

Interactive web interface for inventory monitoring and management.
"""

import streamlit as st
import requests
from PIL import Image
import io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import sys
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Warehouse Inventory Vision",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API URL
API_URL = os.getenv('API_URL', 'http://localhost:8000')

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .alert-high {
        background-color: #ffebee;
        padding: 0.5rem;
        border-left: 4px solid #f44336;
        margin: 0.5rem 0;
    }
    .alert-medium {
        background-color: #fff3e0;
        padding: 0.5rem;
        border-left: 4px solid #ff9800;
        margin: 0.5rem 0;
    }
    .alert-low {
        background-color: #e8f5e9;
        padding: 0.5rem;
        border-left: 4px solid #4caf50;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("📦 Warehouse Vision")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        ["🔍 Live Detection", "📊 Inventory Dashboard", "🚨 Alert Center", "ℹ️ System Info"]
    )
    
    st.markdown("---")
    st.markdown("### Quick Stats")
    
    # Try to get system health
    try:
        health_response = requests.get(f"{API_URL}/api/health", timeout=2)
        if health_response.status_code == 200:
            health = health_response.json()
            st.success("✓ System Online")
            if health.get('model_loaded'):
                st.success("✓ Model Loaded")
            else:
                st.warning("⚠ Model Not Loaded")
        else:
            st.error("✗ API Unavailable")
    except:
        st.error("✗ Cannot connect to API")
        st.info(f"Make sure API is running on {API_URL}")


# Page 1: Live Detection
if page == "🔍 Live Detection":
    st.markdown('<div class="main-header">🔍 Live Warehouse Detection</div>', unsafe_allow_html=True)
    st.markdown("Upload a warehouse image to detect and count inventory items.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a warehouse image...",
            type=["jpg", "jpeg", "png"],
            help="Upload an image of warehouse shelves or items"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Original Image", use_container_width=True)
            
            # Detection controls
            conf_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.3,
                step=0.05,
                help="Minimum confidence for detections"
            )
            
            if st.button("🔍 Detect Items", type="primary"):
                with st.spinner("Detecting items..."):
                    try:
                        # Convert image to bytes
                        img_byte_arr = io.BytesIO()
                        image.save(img_byte_arr, format='JPEG')
                        img_byte_arr = img_byte_arr.getvalue()
                        
                        # Call API
                        files = {'file': ('image.jpg', img_byte_arr, 'image/jpeg')}
                        response = requests.post(f"{API_URL}/api/detect", files=files)
                        
                        if response.status_code == 200:
                            result = response.json()
                            st.session_state['detection_result'] = result
                        elif response.status_code == 503:
                            st.error("Model not loaded. Please train and load model weights first.")
                        else:
                            st.error(f"Detection failed: {response.text}")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    
    with col2:
        st.subheader("Detection Results")
        
        if 'detection_result' in st.session_state:
            result = st.session_state['detection_result']
            
            # Display metrics
            st.metric("Total Items Detected", result['count'])
            
            # Show detections
            if result['detections']:
                st.success(f"✓ Detected {result['count']} items")
                
                # Create DataFrame
                df = pd.DataFrame(result['detections'])
                df['confidence'] = df['confidence'].apply(lambda x: f"{x:.2%}")
                
                st.dataframe(
                    df[['class_name', 'confidence']],
                    use_container_width=True,
                    hide_index=True
                )
                
                # Download results
                st.download_button(
                    label="📥 Download Results (JSON)",
                    data=str(result),
                    file_name=f"detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
            else:
                st.info("No items detected. Try adjusting the confidence threshold.")
        else:
            st.info("👆 Upload an image and click 'Detect Items' to see results.")


# Page 2: Inventory Dashboard
elif page == "📊 Inventory Dashboard":
    st.markdown('<div class="main-header">📊 Inventory Dashboard</div>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Compare Inventory", "History"])
    
    with tab1:
        st.subheader("Compare Detected vs Expected Inventory")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Expected inventory input
            st.markdown("### Expected Inventory")
            location = st.text_input("Location", value="Aisle-A-Shelf-1")
            
            st.markdown("#### Set Expected Quantities")
            expected_items = st.number_input("Expected 'item' count", min_value=0, value=50)
            
            expected_inventory = {"item": expected_items}
            
            # Upload image
            st.markdown("### Upload Current State Image")
            inventory_image = st.file_uploader(
                "Choose warehouse image...",
                type=["jpg", "jpeg", "png"],
                key="inventory_uploader"
            )
            
            if inventory_image:
                image = Image.open(inventory_image)
                st.image(image, caption="Current State", use_container_width=True)
                
                if st.button("⚖️ Compare Inventory", type="primary"):
                    with st.spinner("Analyzing inventory..."):
                        try:
                            # Convert image
                            img_byte_arr = io.BytesIO()
                            image.save(img_byte_arr, format='JPEG')
                            img_byte_arr = img_byte_arr.getvalue()
                            
                            # Call API
                            files = {'file': ('image.jpg', img_byte_arr, 'image/jpeg')}
                            data = {
                                'expected_inventory': expected_inventory,
                                'location': location
                            }
                            
                            response = requests.post(
                                f"{API_URL}/api/inventory/compare",
                                files=files,
                                data={'request': str(data)}
                            )
                            
                            if response.status_code == 200:
                                st.session_state['inventory_report'] = response.json()
                            else:
                                st.error(f"Comparison failed: {response.text}")
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
        
        with col2:
            st.markdown("### Comparison Report")
            
            if 'inventory_report' in st.session_state:
                report = st.session_state['inventory_report']
                summary = report['summary']
                
                # Summary metrics
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Expected", summary['total_expected'])
                with col_b:
                    st.metric("Actual", summary['total_actual'])
                with col_c:
                    st.metric(
                        "Accuracy",
                        f"{summary['accuracy']:.1f}%",
                        delta=f"{summary['total_discrepancy']:+d}"
                    )
                
                # Discrepancy breakdown
                st.markdown("#### Discrepancies")
                st.metric("Missing Items", summary['missing_items_count'], delta_color="inverse")
                st.metric("Overstocked Items", summary['overstocked_items_count'], delta_color="inverse")
                st.metric("Correct Items", summary['correct_items_count'])
                
                # Detailed items
                if report['items']:
                    st.markdown("#### Item Details")
                    items_df = pd.DataFrame(report['items'])
                    st.dataframe(items_df, use_container_width=True, hide_index=True)
            else:
                st.info("👆 Set expected inventory and upload image to compare.")
    
    with tab2:
        st.subheader("Inventory History")
        
        try:
            response = requests.get(f"{API_URL}/api/inventory/status")
            if response.status_code == 200:
                data = response.json()
                if data['inventory']:
                    df = pd.DataFrame(data['inventory'])
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    
                    # Time series chart
                    fig = px.line(
                        df,
                        x='timestamp',
                        y='quantity',
                        color='sku',
                        title="Inventory Over Time"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Table
                    st.dataframe(df, use_container_width=True)
                else:
                    st.info("No inventory history available yet.")
            else:
                st.error("Failed to load inventory history")
        except Exception as e:
            st.error(f"Error: {str(e)}")


# Page 3: Alert Center
elif page == "🚨 Alert Center":
    st.markdown('<div class="main-header">🚨 Alert Center</div>', unsafe_allow_html=True)
    
    # Filters
    col1, col2 = st.columns([3, 1])
    with col1:
        show_acknowledged = st.checkbox("Show Acknowledged Alerts", value=False)
    with col2:
        limit = st.number_input("Limit", min_value=5, max_value=100, value=20)
    
    # Fetch alerts
    try:
        response = requests.get(
            f"{API_URL}/api/alerts",
            params={'limit': limit, 'acknowledged': show_acknowledged}
        )
        
        if response.status_code == 200:
            data = response.json()
            alerts = data['alerts']
            
            if alerts:
                st.success(f"Found {len(alerts)} alert(s)")
                
                for alert in alerts:
                    severity = alert['severity']
                    css_class = f"alert-{severity}"
                    
                    with st.container():
                        st.markdown(f'<div class="{css_class}">', unsafe_allow_html=True)
                        
                        col1, col2, col3 = st.columns([3, 1, 1])
                        
                        with col1:
                            st.markdown(f"**{alert['type'].upper()}**")
                            st.markdown(alert['message'])
                            st.caption(f"📍 {alert['location']} | 🕐 {alert['timestamp']}")
                        
                        with col2:
                            st.markdown(f"**Severity:** {severity}")
                        
                        with col3:
                            if st.button("✓ Acknowledge", key=f"ack_{alert['id']}"):
                                try:
                                    ack_response = requests.post(
                                        f"{API_URL}/api/alerts/{alert['id']}/acknowledge"
                                    )
                                    if ack_response.status_code == 200:
                                        st.success("Alert acknowledged")
                                        st.rerun()
                                except Exception as e:
                                    st.error(f"Error: {str(e)}")
                        
                        st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.info("No alerts found. System is running smoothly! ✓")
        else:
            st.error("Failed to load alerts")
    except Exception as e:
        st.error(f"Error: {str(e)}")


# Page 4: System Info
elif page == "ℹ️ System Info":
    st.markdown('<div class="main-header">ℹ️ System Information</div>', unsafe_allow_html=True)
    
    try:
        # Model info
        response = requests.get(f"{API_URL}/api/model/info")
        if response.status_code == 200:
            info = response.json()
            
            st.subheader("Model Information")
            col1, col2 = st.columns(2)
            
            with col1:
                st.json({
                    "Model Path": info.get('model_path', 'N/A'),
                    "Device": info.get('device', 'N/A'),
                    "Confidence Threshold": info.get('conf_threshold', 'N/A'),
                    "IoU Threshold": info.get('iou_threshold', 'N/A'),
                })
            
            with col2:
                if 'training_metrics' in info and info['training_metrics']:
                    st.markdown("### Training Metrics")
                    metrics = info['training_metrics']
                    st.metric("mAP50", f"{metrics.get('mAP50', 0):.3f}")
                    st.metric("mAP50-95", f"{metrics.get('mAP50_95', 0):.3f}")
                    st.metric("Precision", f"{metrics.get('precision', 0):.3f}")
                    st.metric("Recall", f"{metrics.get('recall', 0):.3f}")
        else:
            st.warning("Model information not available")
    except Exception as e:
        st.error(f"Error loading system info: {str(e)}")
    
    st.markdown("---")
    st.subheader("API Information")
    st.code(f"API URL: {API_URL}")
    st.code("Endpoints: /api/detect, /api/inventory/*, /api/alerts")


# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #666;">'
    'Warehouse Inventory Vision System v1.0 | Built with YOLOv8 + FastAPI + Streamlit'
    '</div>',
    unsafe_allow_html=True
)
