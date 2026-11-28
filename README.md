# SkinScan AI (Streamlit)

Skin lesion analysis: U-Net segmentation + EfficientNet-B2 classification (7 HAM10000 classes) with a Grad-CAM heatmap.

Run locally:

    pip install -r requirements.txt
    streamlit run streamlit_app.py

Model files go in `models/`: `seg_model.pt` and `best_model_b2_crop.pt`.

Educational tool only. Not a medical diagnosis.
