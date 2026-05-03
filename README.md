\# 🧠 CNN Image Classifier – CIFAR-10



Proyek klasifikasi gambar menggunakan \*\*Convolutional Neural Network (CNN)\*\* yang dioptimasi dengan teknik modern.



\## 📁 Struktur Proyek



```

cnn\_project/

├── model.py          # Definisi arsitektur CNN (OptimizedCNN, ResNet variant)

├── train.py          # Script pelatihan + hyperparameter tuning

├── app.py            # Aplikasi web Streamlit

├── requirements.txt  # Dependensi Python

├── README.md

├── data/             # Dataset CIFAR-10 (diunduh otomatis)

└── checkpoints/

&#x20;   ├── best\_model.pth  # Bobot model terbaik

&#x20;   └── history.json    # Riwayat pelatihan

```



\## 🚀 Cara Menjalankan



\### 1. Install dependensi

```bash

pip install -r requirements.txt

```



\### 2. Latih model

```bash

\# Pelatihan standar

python train.py



\# Dengan hyperparameter tuning

python train.py --tune

```



\### 3. Jalankan aplikasi web

```bash

streamlit run app.py

```



Buka browser di `http://localhost:8501`



\## 🏗️ Fitur Model



| Fitur | Detail |

|-------|--------|

| Batch Normalization | Setiap layer konvolusi |

| Dropout | Spatial (0.1–0.3) + FC (0.4–0.5) |

| Data Augmentation | Crop, Flip, ColorJitter, Rotation |

| LR Scheduler | Cosine Annealing |

| Early Stopping | Patience = 10 epoch |

| Label Smoothing | 0.1 |

| Gradient Clipping | max\_norm = 1.0 |



\## 📊 Target Performa



| Konfigurasi | Val Accuracy |

|-------------|-------------|

| Baseline CNN | \~75% |

| + BatchNorm | \~82% |

| + Dropout | \~84% |

| + Augmentation | \~88% |

| + Tuning | \~90%+ |



\## 🌐 Deploy



\### Streamlit Cloud

1\. Push ke GitHub

2\. Login ke \[share.streamlit.io](https://share.streamlit.io)

3\. Deploy dengan menunjuk ke `app.py`



\### Hugging Face Spaces

1\. Buat Space baru dengan SDK = Streamlit

2\. Upload semua file

3\. Aplikasi otomatis berjalan



\## 👥 Tim Pengembang



Proyek akhir mata kuliah Deep Learning — 2024/2025



