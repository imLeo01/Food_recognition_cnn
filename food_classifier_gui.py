import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os

# ====== Config ======
MODEL_PATH = "vn_food_cnn.h5"
CLASSES = ['bun bo', 'com tam', 'hu tieu', 'my quang', 'pho']
IMG_SIZE = 128

# ====== Load model ======
def load_model_once():
    global model
    if 'model' in globals() and model is not None:
        return model
    if not os.path.exists(MODEL_PATH):
        messagebox.showerror("Không tìm thấy model", f"File model không tồn tại: {MODEL_PATH}")
        return None
    try:
        m = tf.keras.models.load_model(MODEL_PATH)
        return m
    except Exception as e:
        messagebox.showerror("Lỗi load model", str(e))
        return None

# ====== Image preprocess ======
def preprocess_image(pil_img):
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

# ====== Predict ======
def predict_image():
    global current_image_path
    if current_image_path is None:
        messagebox.showinfo("Chưa chọn ảnh", "Hãy chọn ảnh trước khi nhận diện.")
        return

    m = load_model_once()
    if m is None:
        return

    try:
        pil = Image.open(current_image_path)
        arr = preprocess_image(pil)
        probs = m.predict(arr, verbose=0)[0]  # (num_classes,)

        top_idx = int(np.argmax(probs))
        top_cls = CLASSES[top_idx]
        top_prob = float(probs[top_idx])

        result_label.config(text=f"Kết quả: {top_cls} ({top_prob*100:.2f}%)")

        # Clear frame trước khi vẽ mới
        for widget in detail_frame.winfo_children():
            widget.destroy()

        tk.Label(detail_frame, text="Top-3 dự đoán", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=2)

        top3_idx = np.argsort(probs)[::-1][:3]
        for i in top3_idx:
            row = tk.Frame(detail_frame)
            row.pack(fill="x", pady=2)

            tk.Label(row, text=f"{CLASSES[i]:<10}", font=("Segoe UI", 11)).pack(side="left", padx=5)

            pb = ttk.Progressbar(row, length=200, maximum=100)
            pb.pack(side="left", padx=5)
            pb["value"] = probs[i]*100

            tk.Label(row, text=f"{probs[i]*100:.1f}%", font=("Segoe UI", 11)).pack(side="left")

    except Exception as e:
        messagebox.showerror("Lỗi dự đoán", str(e))

# ====== Choose image ======
def choose_image():
    global current_image_path, display_img
    filetypes = [("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")]
    path = filedialog.askopenfilename(title="Chọn ảnh", filetypes=filetypes)
    if not path:
        return
    current_image_path = path

    try:
        pil = Image.open(path).convert("RGB")
        pil_thumb = pil.copy()
        pil_thumb.thumbnail((400, 400))
        display_img = ImageTk.PhotoImage(pil_thumb)
        preview_label.config(image=display_img, text="")
        file_label.config(text=f"Ảnh: {os.path.basename(path)}")
        result_label.config(text="Kết quả: (chưa nhận diện)")
        for widget in detail_frame.winfo_children():
            widget.destroy()
    except Exception as e:
        messagebox.showerror("Lỗi mở ảnh", str(e))

# ====== UI ======
root = tk.Tk()
root.title("🍜 VN Food Classifier")
root.geometry("700x650")
root.configure(bg="#f5f5f5")
root.resizable(False, False)

# Tiêu đề
tk.Label(root, text="🍲 Nhận diện món ăn Việt Nam 🍲",
         font=("Segoe UI", 18, "bold"), fg="#2c3e50", bg="#f5f5f5").pack(pady=15)

# Nút chọn ảnh và nhận diện
btn_frame = tk.Frame(root, bg="#f5f5f5")
btn_frame.pack(pady=5)

tk.Button(btn_frame, text="📂 Chọn ảnh", font=("Segoe UI", 11),
          command=choose_image, bg="#3498db", fg="white", width=12).pack(side="left", padx=10)
tk.Button(btn_frame, text="🔍 Nhận diện", font=("Segoe UI", 11),
          command=predict_image, bg="#2ecc71", fg="white", width=12).pack(side="left", padx=10)

file_label = tk.Label(root, text="Ảnh: (chưa chọn)", font=("Segoe UI", 10), bg="#f5f5f5")
file_label.pack(pady=5)

# Preview
preview_frame = tk.LabelFrame(root, text="Ảnh đã chọn", font=("Segoe UI", 11, "bold"),
                              padx=10, pady=10, bg="white")
preview_frame.pack(padx=15, pady=10)
preview_label = tk.Label(preview_frame, text="(Chưa có ảnh)", width=400, height=300,
                         bg="#ecf0f1", fg="#7f8c8d", relief="sunken")
preview_label.pack()

# Kết quả
result_frame = tk.LabelFrame(root, text="Kết quả", font=("Segoe UI", 11, "bold"),
                             padx=10, pady=10, bg="white")
result_frame.pack(fill="x", padx=15, pady=10)

result_label = tk.Label(result_frame, text="Kết quả: (chưa nhận diện)",
                        font=("Segoe UI", 12, "bold"), fg="#e74c3c", bg="white")
result_label.pack(anchor="w")

detail_frame = tk.Frame(result_frame, bg="white")
detail_frame.pack(fill="x", pady=5)

# Ghi chú
tk.Label(root, text=f"Model: {MODEL_PATH}\nClasses: {', '.join(CLASSES)}",
         fg="#7f8c8d", bg="#f5f5f5", font=("Segoe UI", 9)).pack(pady=5)

root.mainloop()
