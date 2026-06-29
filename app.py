import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image
import io
import time

st.set_page_config(
    page_title="Neural Vision AI", 
    page_icon="🧠", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    :root {
        --primary-color: #6366f1;
        --secondary-color: #8b5cf6;
        --accent-color: #ec4899;
        --success-color: #10b981;
        --background-color: #0f172a;
        --surface-color: #1e293b;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    .main-header {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .sub-header {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: rgba(99, 102, 241, 0.5);
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(99, 102, 241, 0.2);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }
    
    [data-testid="stSidebar"] h1 {
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 800;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5);
    }
    
    .stButton>button[kind="primary"] {
        background: linear-gradient(135deg, #ec4899 0%, #8b5cf6 100%);
    }
    
    .stAlert {
        border-radius: 12px;
        border: none;
        backdrop-filter: blur(10px);
    }
    
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 1rem;
    }
    
    [data-testid="stMetricValue"] {
        color: #6366f1;
        font-weight: 700;
    }
    
    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.6);
        border: 2px dashed rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 2rem;
    }
    
    [data-testid="stRadio"] label {
        font-size: 1.05rem;
        padding: 0.5rem 0;
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #6366f1 0%, #ec4899 100%);
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(30, 41, 59, 0.6);
        border-radius: 8px;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
    }
</style>
""", unsafe_allow_html=True)

if 'model' not in st.session_state:
    st.session_state.model = None
if 'history' not in st.session_state:
    st.session_state.history = None
if 'class_names' not in st.session_state:
    st.session_state.class_names = None
if 'x_test' not in st.session_state:
    st.session_state.x_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None

@st.cache_resource
def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    class_names = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 
                   'Dog', 'Frog', 'Horse', 'Ship', 'Truck']
    return x_train, y_train, x_test, y_test, class_names

def build_model():
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        data_augmentation,
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    return model

def train_model():
    x_train, y_train, x_test, y_test, class_names = load_data()
    st.session_state.class_names = class_names
    st.session_state.x_test = x_test
    st.session_state.y_test = y_test
    model = build_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    class StreamlitCallback(callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress = (epoch + 1) / 20
            progress_bar.progress(min(progress, 1.0))
            status_text.text(f"Epoch {epoch+1}/20 - Loss: {logs['loss']:.4f} - Val Acc: {logs['val_accuracy']:.4f}")

    status_text.text("Starting training...")
    history = model.fit(
        x_train, y_train,
        epochs=20,
        batch_size=64,
        validation_split=0.15,
        callbacks=[early_stop, reduce_lr, StreamlitCallback()],
        verbose=0
    )
    progress_bar.progress(1.0)
    status_text.text("Training Complete!")
    st.session_state.model = model
    st.session_state.history = history

def page_dashboard():
    st.markdown('<h1 class="main-header">📊 Model Analytics</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Deep dive into your neural network performance</p>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("⚠️ No trained model found. Please go to the **Train Model** page to train the CNN first.")
        return

    history = st.session_state.history.history
    model = st.session_state.model
    x_test = st.session_state.x_test
    y_test = st.session_state.y_test
    class_names = st.session_state.class_names

    col1, col2, col3, col4 = st.columns(4)
    
    final_train_acc = history['accuracy'][-1] * 100
    final_val_acc = history['val_accuracy'][-1] * 100
    final_train_loss = history['loss'][-1]
    final_val_loss = history['val_loss'][-1]
    
    with col1:
        st.metric("Train Accuracy", f"{final_train_acc:.2f}%", delta=f"{final_train_acc - 50:.1f}%")
    with col2:
        st.metric("Val Accuracy", f"{final_val_acc:.2f}%", delta=f"{final_val_acc - 50:.1f}%")
    with col3:
        st.metric("Train Loss", f"{final_train_loss:.4f}", delta=f"-{final_train_loss:.3f}", delta_color="inverse")
    with col4:
        st.metric("Val Loss", f"{final_val_loss:.4f}", delta=f"-{final_val_loss:.3f}", delta_color="inverse")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📈 Accuracy Evolution")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history['accuracy'], label='Train Accuracy', linewidth=2.5, color='#6366f1')
        ax.plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2.5, color='#ec4899')
        ax.set_title('Model Accuracy Over Time', fontsize=14, fontweight='bold', color='#f1f5f9')
        ax.set_xlabel('Epoch', fontsize=12, color='#94a3b8')
        ax.set_ylabel('Accuracy', fontsize=12, color='#94a3b8')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_facecolor('#1e293b')
        fig.patch.set_facecolor('#0f172a')
        st.pyplot(fig)
        
    with col2:
        st.markdown("### 📉 Loss Convergence")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history['loss'], label='Train Loss', linewidth=2.5, color='#6366f1')
        ax.plot(history['val_loss'], label='Validation Loss', linewidth=2.5, color='#ec4899')
        ax.set_title('Model Loss Over Time', fontsize=14, fontweight='bold', color='#f1f5f9')
        ax.set_xlabel('Epoch', fontsize=12, color='#94a3b8')
        ax.set_ylabel('Loss', fontsize=12, color='#94a3b8')
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_facecolor('#1e293b')
        fig.patch.set_facecolor('#0f172a')
        st.pyplot(fig)

    st.markdown("---")
    
    st.markdown("### 🔍 Confusion Matrix Analysis")
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', 
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                cbar_kws={'label': 'Count'})
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold', color='#f1f5f9')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold', color='#f1f5f9')
    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', color='#f1f5f9', pad=20)
    plt.xticks(rotation=45, ha='right', fontsize=10, color='#94a3b8')
    plt.yticks(rotation=0, fontsize=10, color='#94a3b8')
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    st.pyplot(fig)

    st.markdown("### 📋 Detailed Classification Report")
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(
        report_df.style.background_gradient(cmap='Purples', axis=0),
        use_container_width=True
    )

def page_train():
    st.markdown('<h1 class="main-header">🚀 Neural Network Training</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Train your CNN on CIFAR-10 dataset</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #6366f1; margin-top: 0;">📦 Dataset</h3>
            <p style="color: #94a3b8; margin: 0;">CIFAR-10<br>60,000 images<br>10 classes</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #8b5cf6; margin-top: 0;">🔧 Architecture</h3>
            <p style="color: #94a3b8; margin: 0;">3 Conv Blocks<br>Batch Norm<br>Dropout</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #ec4899; margin-top: 0;">⚡ Regularization</h3>
            <p style="color: #94a3b8; margin: 0;">Data Augmentation<br>Early Stopping<br>LR Scheduling</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    if st.session_state.model is not None:
        st.success("✅ Model is trained and ready! Check the Dashboard for detailed analytics.")
        if st.button("🔄 Retrain Model"):
            train_model()
    else:
        st.info("👇 Click below to start training your neural network")
        if st.button("🎯 Start Training", type="primary", use_container_width=True):
            train_model()

def page_inference():
    st.markdown('<h1 class="main-header">🔮 Live Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload an image and watch the AI classify it in real-time</p>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train the model first before making predictions.")
        return

    model = st.session_state.model
    class_names = st.session_state.class_names
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns([1, 1.2])
        
        with col1:
            st.markdown("### 📷 Input Image")
            st.image(image, use_container_width=True)
        
        img_array = np.array(image.resize((32, 32)))
        img_array = img_array.astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array)
        predicted_class = class_names[np.argmax(predictions)]
        confidence = np.max(predictions) * 100
        
        with col2:
            st.markdown("### 🎯 Prediction Results")
            
            st.markdown(f"""
            <div class="metric-card" style="text-align: center; padding: 2rem;">
                <h2 style="color: #6366f1; margin: 0;">{predicted_class}</h2>
                <p style="color: #94a3b8; font-size: 2rem; margin: 0.5rem 0;">{confidence:.1f}%</p>
                <p style="color: #94a3b8; margin: 0;">Confidence Score</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 📊 Probability Distribution")
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['#6366f1' if i == np.argmax(predictions) else '#334155' for i in range(len(class_names))]
            bars = ax.barh(class_names, predictions[0] * 100, color=colors, edgecolor='none')
            ax.set_xlabel('Probability (%)', fontsize=12, color='#94a3b8')
            ax.set_title('Class Probabilities', fontsize=14, fontweight='bold', color='#f1f5f9')
            ax.set_xlim(0, 100)
            ax.grid(True, alpha=0.3, axis='x', linestyle='--')
            ax.set_facecolor('#1e293b')
            fig.patch.set_facecolor('#0f172a')
            
            for i, bar in enumerate(bars):
                width = bar.get_width()
                if width > 5:
                    ax.text(width - 2, bar.get_y() + bar.get_height()/2, 
                           f'{width:.1f}%', 
                           ha='right', va='center', color='white', fontsize=10, fontweight='bold')
            
            st.pyplot(fig)

def main():
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 2rem 0;">
        <h1 style="font-size: 2rem; margin: 0;">🧠 Neural Vision</h1>
        <p style="color: #94a3b8; margin-top: 0.5rem;">AI Image Classifier</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["📊 Dashboard", "🚀 Train Model", "🔮 Live Inference"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    
    if st.session_state.model is not None:
        st.sidebar.success("✅ Model Ready")
    else:
        st.sidebar.warning("⚠️ Train Model First")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 1rem; color: #64748b; font-size: 0.85rem;">
        <p style="margin: 0;">Built with ❤️ using</p>
        <p style="margin: 0.5rem 0 0 0; font-weight: 600;">TensorFlow & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

    if page == "📊 Dashboard":
        page_dashboard()
    elif page == "🚀 Train Model":
        page_train()
    elif page == "🔮 Live Inference":
        page_inference()

if __name__ == "__main__":
    main()