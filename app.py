"""
app.py - Aplikasi Web CNN Image Classifier (Streamlit)
Jalankan: streamlit run app.py
"""

import os
import io
import json
import time
import numpy as np
import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import model lokal
from model import get_model, CIFAR10_CLASSES


# ── Konfigurasi Halaman ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNN Image Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Kustom ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;600;800&display=swap');

    :root {
        --primary    : #6C63FF;
        --accent     : #FF6584;
        --dark       : #0F0E17;
        --card-bg    : #1A1A2E;
        --text-light : #FFFFFE;
        --text-muted : #A7A9BE;
        --success    : #2EC4B6;
        --warning    : #FF9F1C;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: var(--dark);
        color: var(--text-light);
    }

    .main-header {
        text-align: center;
        padding: 2.5rem 0 1rem;
    }
    .main-header h1 {
        font-family: 'Space Mono', monospace;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -1px;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: var(--text-muted);
        font-size: 1.05rem;
        font-weight: 300;
    }

    .card {
        background: var(--card-bg);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(108,99,255,0.2);
        margin-bottom: 1rem;
    }

    .metric-row {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .metric-box {
        flex: 1;
        min-width: 120px;
        background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(255,101,132,0.1));
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(108,99,255,0.3);
    }
    .metric-box .value {
        font-family: 'Space Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #6C63FF;
    }
    .metric-box .label {
        font-size: 0.75rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.2rem;
    }

    .prediction-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-family: 'Space Mono', monospace;
        font-size: 1.3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        color: white;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin: 0.5rem 0;
    }

    .confidence-bar-wrapper {
        margin: 0.3rem 0;
    }
    .bar-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        color: var(--text-muted);
        margin-bottom: 2px;
    }

    .stButton>button {
        background: linear-gradient(135deg, #6C63FF, #FF6584) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Space Mono', monospace !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.8rem !important;
        width: 100% !important;
        font-size: 1rem !important;
        letter-spacing: 0.5px !important;
        transition: transform 0.2s !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(108,99,255,0.4) !important;
    }

    .sidebar-section {
        background: rgba(108,99,255,0.08);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(108,99,255,0.15);
    }
    .sidebar-section h4 {
        font-family: 'Space Mono', monospace;
        color: #6C63FF;
        font-size: 0.85rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    .upload-zone {
        border: 2px dashed rgba(108,99,255,0.5);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        background: rgba(108,99,255,0.05);
    }

    footer {visibility: hidden;}
    #MainMenu {visibility: hidden;}
    .block-container { padding-top: 1rem; }
</style>
""", unsafe_allow_html=True)


# ── Konfigurasi & Konstanta ───────────────────────────────────────────────────
CHECKPOINT_PATH = "./checkpoints/best_model.pth"
DEMO_MODE = not os.path.exists(CHECKPOINT_PATH)

CLASS_EMOJIS = {
    "airplane"  : "✈️", "automobile": "🚗", "bird"     : "🐦",
    "cat"       : "🐱", "deer"      : "🦌", "dog"      : "🐶",
    "frog"      : "🐸", "horse"     : "🐴", "ship"     : "🚢",
    "truck"     : "🚛"
}

CLASS_COLORS = [
    "#6C63FF", "#FF6584", "#2EC4B6", "#FF9F1C", "#A8DADC",
    "#457B9D", "#E63946", "#2A9D8F", "#E9C46A", "#F4A261"
]


# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(checkpoint_path):
    """Load model dari checkpoint (di-cache oleh Streamlit)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if DEMO_MODE:
        # Demo mode: buat model dengan bobot acak
        model = get_model("optimized", num_classes=10, dropout_rate=0.3)
        model.eval()
        return model, device, {"epoch": 0, "val_acc": 0.0, "config": {}}
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {"model_type": "optimized", "dropout_rate": 0.3})
    
    model = get_model(
        config.get("model_type", "optimized"),
        num_classes=10,
        dropout_rate=config.get("dropout_rate", 0.3)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model, device, checkpoint


# ── Preprocessing Gambar ──────────────────────────────────────────────────────
def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocessing gambar untuk model CIFAR-10"""
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std =[0.2023, 0.1994, 0.2010]
        )
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


# ── Prediksi ──────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict(model, tensor, device, top_k=5):
    """Melakukan prediksi pada gambar"""
    tensor = tensor.to(device)
    start = time.perf_counter()
    logits = model(tensor)
    elapsed_ms = (time.perf_counter() - start) * 1000
    
    probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    top_indices = probs.argsort()[::-1][:top_k]
    
    predictions = [
        {"class": CIFAR10_CLASSES[i], "prob": float(probs[i])}
        for i in top_indices
    ]
    return predictions, elapsed_ms


# ── Visualisasi Confidence ────────────────────────────────────────────────────
def render_confidence_chart(predictions):
    """Render bar chart confidence menggunakan matplotlib"""
    labels = [f"{CLASS_EMOJIS.get(p['class'],'')} {p['class']}" for p in predictions]
    values = [p['prob'] * 100 for p in predictions]
    colors = CLASS_COLORS[:len(predictions)]
    
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor('#1A1A2E')
    ax.set_facecolor('#1A1A2E')
    
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], 
                    height=0.6, edgecolor='none')
    
    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left',
                color='white', fontsize=9, fontfamily='monospace')
    
    ax.set_xlim(0, 110)
    ax.tick_params(colors='white', labelsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#333355')
    ax.spines['left'].set_color('#333355')
    ax.set_xlabel('Confidence (%)', color='#A7A9BE', fontsize=9)
    ax.xaxis.label.set_color('#A7A9BE')
    plt.tight_layout()
    
    return fig


# ── Load Training History ─────────────────────────────────────────────────────
@st.cache_data
def load_history():
    path = "./checkpoints/history.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def render_training_curves(history):
    """Render kurva pelatihan"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    fig.patch.set_facecolor('#1A1A2E')
    
    epochs = range(1, len(history["train_acc"]) + 1)
    
    for ax, (metric, title) in zip(axes, [("acc", "Accuracy (%)"), ("loss", "Loss")]):
        ax.set_facecolor('#0F0E17')
        if metric == "acc":
            ax.plot(epochs, history["train_acc"], color="#6C63FF", lw=2, label="Train")
            ax.plot(epochs, history["val_acc"],   color="#FF6584",  lw=2, label="Val", ls='--')
        else:
            ax.plot(epochs, history["train_loss"], color="#6C63FF", lw=2, label="Train")
            ax.plot(epochs, history["val_loss"],   color="#FF6584",  lw=2, label="Val", ls='--')
        
        ax.set_title(title, color="white", fontsize=11, fontfamily="monospace")
        ax.tick_params(colors='#A7A9BE', labelsize=8)
        ax.spines['bottom'].set_color('#333355')
        ax.spines['left'].set_color('#333355')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(labelcolor="white", fontsize=8, framealpha=0.2)
        ax.set_xlabel("Epoch", color="#A7A9BE", fontsize=8)
    
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  UI UTAMA
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
        <h1>🧠 CNN Image Classifier</h1>
        <p>Klasifikasi Gambar berbasis Convolutional Neural Network · Dataset CIFAR-10</p>
    </div>
    """, unsafe_allow_html=True)
    
    if DEMO_MODE:
        st.warning("⚠️ **Demo Mode**: Model belum dilatih. Jalankan `python train.py` untuk melatih model. Prediksi saat ini menggunakan bobot acak.")
    
    # ── Load model ───────────────────────────────────────────────────────────
    with st.spinner("Memuat model..."):
        model, device, checkpoint = load_model(CHECKPOINT_PATH)
    
    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🔧 Panel Kontrol")
        
        # Info Model
        st.markdown('<div class="sidebar-section"><h4>📊 Info Model</h4>', unsafe_allow_html=True)
        epoch = checkpoint.get("epoch", "–")
        val_acc = checkpoint.get("val_acc", 0.0)
        config = checkpoint.get("config", {})
        
        st.metric("Best Val Accuracy", f"{val_acc:.2f}%" if val_acc else "N/A")
        st.metric("Trained Epochs", epoch)
        st.metric("Device", str(device).upper())
        
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        st.metric("Parameters", f"{params:,}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Arsitektur
        if config:
            st.markdown('<div class="sidebar-section"><h4>⚙️ Konfigurasi</h4>', unsafe_allow_html=True)
            for k, v in config.items():
                if k not in ("data_dir", "save_dir"):
                    st.write(f"**{k}:** `{v}`")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Kelas CIFAR-10
        st.markdown('<div class="sidebar-section"><h4>🏷️ Kelas CIFAR-10</h4>', unsafe_allow_html=True)
        cols_cls = st.columns(2)
        for i, cls in enumerate(CIFAR10_CLASSES):
            cols_cls[i % 2].write(f"{CLASS_EMOJIS[cls]} {cls}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # ── Konten Utama ─────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["🔍 Prediksi", "📈 Riwayat Training", "ℹ️ Tentang Model"])
    
    # ── TAB 1: Prediksi ───────────────────────────────────────────────────────
    with tab1:
        col_upload, col_result = st.columns([1, 1], gap="large")
        
        with col_upload:
            st.markdown("### 📤 Upload Gambar")
            
            # Upload zone
            uploaded_file = st.file_uploader(
                "Pilih gambar (JPG, PNG, JPEG)",
                type=["jpg", "png", "jpeg"],
                label_visibility="collapsed"
            )
            
            # Contoh gambar
            st.markdown("**atau coba contoh gambar:**")
            demo_cols = st.columns(5)
            sample_classes = ["airplane", "cat", "dog", "ship", "truck"]
            
            # Note: Demo buttons (dalam aplikasi nyata, ini akan memuat gambar sample)
            for i, cls in enumerate(sample_classes):
                if demo_cols[i].button(f"{CLASS_EMOJIS[cls]}", help=cls):
                    st.info(f"Demo: Tombol '{cls}' ditekan. Pada aplikasi nyata, ini memuat sample gambar.")
            
            # Tampilkan gambar yang diupload
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Gambar Input", use_column_width=True)
                
                st.markdown("**Info Gambar:**")
                st.write(f"• Ukuran: `{image.size[0]}×{image.size[1]}` px")
                st.write(f"• Format: `{image.format or 'Unknown'}`")
                st.write(f"• Mode: `{image.mode}`")
                
                if st.button("🚀 Klasifikasikan!"):
                    with st.spinner("Menganalisis gambar..."):
                        tensor = preprocess_image(image)
                        preds, ms = predict(model, tensor, device)
                    st.session_state["predictions"] = preds
                    st.session_state["infer_ms"] = ms
                    st.rerun()
        
        with col_result:
            st.markdown("### 🎯 Hasil Prediksi")
            
            if "predictions" in st.session_state:
                preds = st.session_state["predictions"]
                ms    = st.session_state["infer_ms"]
                top   = preds[0]
                
                # Badge prediksi utama
                emoji = CLASS_EMOJIS.get(top["class"], "")
                st.markdown(f"""
                <div style="text-align:center; padding:1.5rem; background:rgba(108,99,255,0.1); 
                     border-radius:16px; border:1px solid rgba(108,99,255,0.3); margin-bottom:1rem;">
                    <div style="font-size:4rem;">{emoji}</div>
                    <div class="prediction-badge">{top['class']}</div>
                    <div style="font-size:1.5rem; font-family:monospace; color:#2EC4B6; font-weight:700; margin-top:0.5rem;">
                        {top['prob']*100:.1f}%
                    </div>
                    <div style="color:#A7A9BE; font-size:0.85rem; margin-top:0.3rem;">
                        ⚡ {ms:.1f} ms inferensi
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Chart Top-5
                st.markdown("**Top-5 Prediksi:**")
                fig = render_confidence_chart(preds[:5])
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                
                # Tabel detail
                with st.expander("📋 Detail semua kelas"):
                    all_data = {c: 0.0 for c in CIFAR10_CLASSES}
                    for p in preds:
                        all_data[p["class"]] = p["prob"]
                    
                    for cls, prob in sorted(all_data.items(), key=lambda x: -x[1]):
                        pct = prob * 100
                        st.write(f"{CLASS_EMOJIS[cls]} **{cls}**: {pct:.2f}%")
                        st.progress(float(prob))
            
            else:
                st.markdown("""
                <div style="text-align:center; padding:3rem; color:#A7A9BE;">
                    <div style="font-size:3rem;">🖼️</div>
                    <p>Upload gambar dan klik<br><strong>Klasifikasikan!</strong></p>
                    <p style="font-size:0.8rem;">Model dapat mendeteksi:<br>
                    pesawat · mobil · burung · kucing · rusa<br>
                    anjing · katak · kuda · kapal · truk</p>
                </div>
                """, unsafe_allow_html=True)
    
    # ── TAB 2: Training History ───────────────────────────────────────────────
    with tab2:
        st.markdown("### 📈 Kurva Pelatihan Model")
        
        history = load_history()
        if history:
            # Metrics ringkasan
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Best Val Accuracy", f"{max(history['val_acc']):.2f}%")
            c2.metric("Final Train Acc", f"{history['train_acc'][-1]:.2f}%")
            c3.metric("Best Val Loss", f"{min(history['val_loss']):.4f}")
            c4.metric("Total Epochs", len(history['train_acc']))
            
            # Kurva
            fig = render_training_curves(history)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            
            # Tabel history
            with st.expander("📊 Data Training per Epoch"):
                import pandas as pd
                df = pd.DataFrame({
                    "Epoch"      : range(1, len(history["train_acc"]) + 1),
                    "Train Loss" : [f"{x:.4f}" for x in history["train_loss"]],
                    "Train Acc"  : [f"{x:.2f}%" for x in history["train_acc"]],
                    "Val Loss"   : [f"{x:.4f}" for x in history["val_loss"]],
                    "Val Acc"    : [f"{x:.2f}%" for x in history["val_acc"]],
                    "LR"         : [f"{x:.6f}" for x in history["lr"]],
                })
                st.dataframe(df, use_container_width=True)
        else:
            st.info("Belum ada data training. Jalankan `python train.py` terlebih dahulu.")
            
            # Tampilkan data simulasi
            st.markdown("**Contoh kurva training (simulasi):**")
            sim_epochs = 30
            sim_train_acc = [40 + i * 1.8 + np.random.randn() * 0.5 for i in range(sim_epochs)]
            sim_val_acc   = [38 + i * 1.7 + np.random.randn() * 0.8 for i in range(sim_epochs)]
            sim_history = {
                "train_acc": sim_train_acc, "val_acc": sim_val_acc,
                "train_loss": [2.5 - i*0.07 + np.random.randn()*0.05 for i in range(sim_epochs)],
                "val_loss"  : [2.6 - i*0.065 + np.random.randn()*0.08 for i in range(sim_epochs)],
                "lr"        : [0.001] * sim_epochs,
            }
            fig = render_training_curves(sim_history)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    
    # ── TAB 3: Tentang Model ──────────────────────────────────────────────────
    with tab3:
        st.markdown("### ℹ️ Arsitektur & Informasi Model")
        
        c_arch, c_feat = st.columns(2)
        
        with c_arch:
            st.markdown("""
            #### 🏗️ Arsitektur CNN
            ```
            Input (3×32×32)
               ↓
            ┌─────────────────────┐
            │  Block 1            │
            │  Conv2d(3→64)       │
            │  BatchNorm + ReLU   │
            │  Conv2d(64→64)      │
            │  MaxPool(2×2)       │
            └─────────────────────┘
               ↓ (64×16×16)
            ┌─────────────────────┐
            │  Block 2            │
            │  Conv2d(64→128)     │
            │  BatchNorm + ReLU   │
            │  Conv2d(128→128)    │
            │  MaxPool(2×2)       │
            └─────────────────────┘
               ↓ (128×8×8)
            ┌─────────────────────┐
            │  Block 3            │
            │  Conv2d(128→256)×3  │
            │  MaxPool(2×2)       │
            └─────────────────────┘
               ↓
            Global Avg Pool
               ↓
            FC(256→512) + Dropout
            FC(512→256) + Dropout
            FC(256→10)
               ↓
            Softmax → Prediksi
            ```
            """)
        
        with c_feat:
            st.markdown("""
            #### ✨ Fitur Optimasi
            
            **1. Batch Normalization**
            - Mempercepat konvergensi pelatihan
            - Mengurangi sensitivitas terhadap learning rate
            - Berfungsi sebagai regularizer ringan
            
            **2. Dropout**
            - Spatial Dropout (Conv): 0.1–0.3
            - Standard Dropout (FC): 0.4–0.5
            - Mencegah co-adaptasi neuron
            
            **3. Data Augmentation**
            - Random Crop (padding=4)
            - Random Horizontal Flip
            - Color Jitter (brightness, contrast)
            - Random Rotation ±15°
            
            **4. Learning Rate Scheduler**
            - Cosine Annealing LR
            - Warm restarts opsional
            - eta_min = 1e-6
            
            **5. Teknik Lain**
            - Label Smoothing (0.1)
            - Gradient Clipping (max_norm=1.0)
            - He Weight Initialization
            - Early Stopping (patience=10)
            """)
        
        # Info dataset
        st.markdown("---")
        st.markdown("#### 📦 Dataset CIFAR-10")
        cols_ds = st.columns(4)
        cols_ds[0].metric("Total Gambar", "60,000")
        cols_ds[1].metric("Training Set", "50,000")
        cols_ds[2].metric("Test Set", "10,000")
        cols_ds[3].metric("Resolusi", "32×32 px")
        
        st.markdown("""
        **CIFAR-10** adalah dataset benchmark populer yang terdiri dari 60,000 gambar berwarna (32×32 piksel) 
        dalam **10 kategori**: pesawat, mobil, burung, kucing, rusa, anjing, katak, kuda, kapal, dan truk.
        """)


if __name__ == "__main__":
    main()
