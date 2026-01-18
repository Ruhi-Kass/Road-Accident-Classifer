import sys
print("Loading libraries... (this might take a moment)")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import pandas as pd
import numpy as np
import os
import threading
import warnings
warnings.filterwarnings("ignore")

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import LabelEncoder, PowerTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

os.makedirs('visualizations', exist_ok=True)
#
class ModernAccidentClassifier(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Road Accident Severity Classifier")
        self.geometry("1200x900")

        self.bg_color = "#1e1e2d"
        self.card_color = "#2a2a40"
        self.accent_color = "#9b59b6"

        self.configure(fg_color=self.bg_color)

        self.file_path = tk.StringVar()
        self.status = tk.StringVar(value="Ready")

        self.create_modern_ui()

    def create_modern_ui(self):
        self.main_scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.main_scroll.pack(fill="both", expand=True)

        header = ctk.CTkFrame(self.main_scroll, fg_color="transparent")
        header.pack(pady=20)
        title = ctk.CTkLabel(header, text="Road Accident Severity Classifier", font=ctk.CTkFont(size=32, weight="bold"))
        title.pack()
        subtitle = ctk.CTkLabel(header, text="Deep Neural Network", font=ctk.CTkFont(size=16), text_color="#aaa")
        subtitle.pack(pady=5)

        file_card = ctk.CTkFrame(self.main_scroll, corner_radius=20, fg_color=self.card_color)
        file_card.pack(pady=10, padx=50, fill="x")
        ctk.CTkLabel(file_card, text="Load Dataset", font=ctk.CTkFont(size=18, weight="bold")).pack(pady=15)
        file_entry = ctk.CTkFrame(file_card, fg_color="transparent")
        file_entry.pack(pady=10, padx=30, fill="x")
        ctk.CTkEntry(file_entry, textvariable=self.file_path, width=600).pack(side="left", expand=True, fill="x", padx=10)
        ctk.CTkButton(file_entry, text="Browse Dataset", command=self.browse_file).pack(side="right", padx=10)

        run_card = ctk.CTkFrame(self.main_scroll, corner_radius=20, fg_color=self.card_color)
        run_card.pack(pady=10, padx=50, fill="x")
        self.run_button = ctk.CTkButton(run_card, text="Start Neural Network Training", font=ctk.CTkFont(size=20, weight="bold"),
                                        height=60, corner_radius=30, fg_color=self.accent_color,
                                        command=self.start_training_thread)
        self.run_button.pack(pady=25)

        status_frame = ctk.CTkFrame(self.main_scroll, fg_color="transparent")
        status_frame.pack(pady=10)
        self.progress = ttk.Progressbar(status_frame, mode='indeterminate', length=700)
        self.progress.pack(pady=10)
        ctk.CTkLabel(status_frame, textvariable=self.status, font=ctk.CTkFont(size=14), text_color="#aaa").pack()

        self.metrics_container = ctk.CTkFrame(self.main_scroll, fg_color="transparent")
        self.metrics_container.pack(pady=20, fill="x", padx=50)

        self.metric_canvases = {}
        metrics_list = ["Accuracy", "precision", "recall", "f1", "sensitivity", "specificity"]
        
        for i, metric in enumerate(metrics_list):
            frame = ctk.CTkFrame(self.metrics_container, fg_color=self.card_color, corner_radius=15)
            frame.grid(row=i//3, column=i%3, padx=10, pady=10, sticky="nsew")
            ctk.CTkLabel(frame, text=metric.title(), font=ctk.CTkFont(size=16, weight="bold")).pack(pady=10)
            canvas = tk.Canvas(frame, width=150, height=150, bg=self.card_color, highlightthickness=0)
            canvas.pack(pady=10)
            self.draw_progress_ring(canvas, 0, self.accent_color)
            self.metric_canvases[metric] = canvas
            
        self.metrics_container.grid_columnconfigure((0,1,2), weight=1)

        self.tabview = ctk.CTkTabview(self.main_scroll, corner_radius=20, fg_color=self.card_color)
        self.tabview.pack(pady=20, padx=50, expand=True, fill="both")

        tabs = ["Class Distribution", "Training Curves", "Confusion Matrix", "Report"]
        for tab in tabs:
            self.tabview.add(tab)

        self.plot_labels = {}
        for tab in tabs[:3]:
            frame = ctk.CTkFrame(self.tabview.tab(tab))
            frame.pack(fill="both", expand=True, padx=20, pady=20)
            label = ctk.CTkLabel(frame, text="Result will appear after training")
            label.pack(expand=True)
            self.plot_labels[tab] = label

        self.report_text = ctk.CTkTextbox(self.tabview.tab("Report"), font=ctk.CTkFont(size=12))
        self.report_text.pack(fill="both", expand=True, padx=20, pady=20)

    def draw_progress_ring(self, canvas, progress, color="#9b59b6"):
        canvas.delete("all")
        x, y, r, w = 75, 75, 60, 10
        canvas.create_oval(x-r, y-r, x+r, y+r, outline="#333333", width=w)
        extent = -3.6 * progress
        canvas.create_arc(x-r, y-r, x+r, y+r, start=90, extent=extent, outline=color, width=w, style="arc")
        canvas.create_text(x, y, text=f"{progress:.1f}%", fill="white", font=("Helvetica", 16, "bold"))

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Excel files", "*.xlsx *.xls")])
        if filename:
            self.file_path.set(filename)

    def start_training_thread(self):
        if not self.file_path.get():
            messagebox.showerror("Error", "Please select an Excel file first!")
            return
        threading.Thread(target=self.run_classification, daemon=True).start()

    def safe_numeric_convert(self, series):
        return pd.to_numeric(series, errors='coerce').fillna(0)

    def run_classification(self):
        try:
            self.progress.start()
            self.update_status("Loading data...")

            df = pd.read_excel(self.file_path.get())
            target_col = 'Accident Type'

            if target_col not in df.columns:
                raise ValueError(f"Target column '{target_col}' not found!")

            df = df.dropna(subset=[target_col]).reset_index(drop=True)

            def clean_target(val):
                val = str(val).strip().upper()
                mapping = {
                    'FATAL': 'Fatal', 'FATAL ACCIDENT': 'Fatal',
                    'SERIOUS': 'Serious', 'SERIOUS INJURY': 'Serious',
                    'MINOR': 'Minor', 'MINOR INJURY': 'Minor',
                    'PDO': 'PDO', 'P.D.O': 'PDO', 'PROPERTY DAMAGE ONLY': 'PDO', 'POD': 'PDO', 'DAMAGE ONLY': 'PDO'
                }
                return mapping.get(val, val.title())

            df[target_col] = df[target_col].apply(clean_target)

            class_counts = df[target_col].value_counts()
            valid_classes = class_counts[class_counts >= 5].index
            df = df[df[target_col].isin(valid_classes)].reset_index(drop=True)

            drop_cols = ['Accident ID', 'Location Easting', 'Location Northing', 'Zone', 'Woreda (Sub-city)',
                         'Victim-1 Type', 'Victim-2 Type', 'Victim-3 Type', 'Victim-1 Sex', 'Victim-2 Sex',
                         'Victim-1 age', 'Victim-2 age', 'Victim-3 age', 'Date']
            df = df.drop(columns=[c for c in drop_cols if c in df.columns])

            if 'Time' in df.columns:
                def extract_hour_safe(x):
                    try:
                        x_str = str(x).strip()
                        if '-' in x_str:
                            parts = x_str.split('-')
                            return (float(parts[0].split(':')[0]) + float(parts[1].split(':')[0])) / 2
                        return float(x_str.split(':')[0])
                    except:
                        return 12.0
                df['Hour'] = df['Time'].apply(extract_hour_safe)
                df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
                df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
                df['Is_Night'] = ((df['Hour'] < 6) | (df['Hour'] > 20)).astype(int)
                df['Is_Rush_Hour'] = (((df['Hour'] >= 7) & (df['Hour'] <= 9)) | ((df['Hour'] >= 16) & (df['Hour'] <= 19))).astype(int)
            else:
                df['Hour'] = df['Hour_sin'] = df['Hour_cos'] = df['Is_Night'] = df['Is_Rush_Hour'] = 0

            if 'Primary Collision type' in df.columns:
                df['Is_Pedestrian'] = df['Primary Collision type'].astype(str).str.contains('Pedestrian', case=False, na=False).astype(int)
            else:
                df['Is_Pedestrian'] = 0

            if 'Driver age' in df.columns:
                df['Driver_age_num'] = self.safe_numeric_convert(df['Driver age'])
                df['Young_Driver'] = (df['Driver_age_num'] < 25).astype(int)
            else:
                df['Driver_age_num'] = 30.0
                df['Young_Driver'] = 0

            df = df.reset_index(drop=True)

            y_series = df[target_col].copy()
            X_df = df.drop(target_col, axis=1).copy()

            le = LabelEncoder()
            y = le.fit_transform(y_series)

            object_cols = X_df.select_dtypes(include=['object', 'category']).columns.tolist()
            if object_cols:
                X_encoded = pd.get_dummies(X_df[object_cols], drop_first=True, dtype=float)
                X_numeric = X_df.drop(object_cols, axis=1).fillna(0)
                X = pd.concat([X_numeric, X_encoded], axis=1)
            else:
                X = X_df.fillna(0)

            for col in X.columns:
                X[col] = self.safe_numeric_convert(X[col])

            scaler = PowerTransformer(method='yeo-johnson', standardize=True)
            X_scaled = scaler.fit_transform(X.values.astype(np.float64))

            self.update_status("Starting 5-fold Neural Network training...")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            class ResidualBlock(nn.Module):
                def __init__(self, in_features, out_features, dropout=0.4):
                    super().__init__()
                    self.fc1 = nn.Linear(in_features, out_features)
                    self.bn1 = nn.BatchNorm1d(out_features)
                    self.relu = nn.ReLU()
                    self.dropout = nn.Dropout(dropout)
                    self.fc2 = nn.Linear(out_features, out_features)
                    self.bn2 = nn.BatchNorm1d(out_features)
                    self.shortcut = nn.Sequential()
                    if in_features != out_features:
                        self.shortcut = nn.Sequential(nn.Linear(in_features, out_features), nn.BatchNorm1d(out_features))

                def forward(self, x):
                    residual = self.shortcut(x)
                    out = self.relu(self.bn1(self.fc1(x)))
                    out = self.dropout(out)
                    out = self.bn2(self.fc2(out))
                    out += residual
                    return self.relu(out)

            class AccidentNeuralNet(nn.Module):
                def __init__(self, input_size, num_classes, dropout=0.5):
                    super().__init__()
                    self.net = nn.Sequential(
                        nn.Linear(input_size, 1024),
                        nn.BatchNorm1d(1024),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                        ResidualBlock(1024, 768, dropout),
                        ResidualBlock(768, 512, dropout),
                        ResidualBlock(512, 256, dropout),
                        ResidualBlock(256, 128, dropout),
                        nn.Linear(128, num_classes)
                    )

                def forward(self, x):
                    return self.net(x)

            n_splits = 5
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            final_probs = np.zeros((len(X_scaled), len(le.classes_)))
            fold_scores = []
            train_losses_all = []
            val_losses_all = []
            val_accs_all = []

            for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
                X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]

                train_tensor_x = torch.tensor(X_train, dtype=torch.float32)
                train_tensor_y = torch.tensor(y_train, dtype=torch.long)
                val_tensor_x = torch.tensor(X_val, dtype=torch.float32)
                val_tensor_y = torch.tensor(y_val, dtype=torch.long)

                train_dataset = TensorDataset(train_tensor_x, train_tensor_y)
                val_dataset = TensorDataset(val_tensor_x, val_tensor_y)
                train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=512)

                model = AccidentNeuralNet(X_scaled.shape[1], len(le.classes_), dropout=0.5).to(device)
                criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0 / class_counts[i] for i in range(len(class_counts))], dtype=torch.float32).to(device))
                optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

                best_val_acc = 0.0
                train_losses, val_losses, val_accs = [], [], []

                for epoch in range(80):
                    model.train()
                    epoch_loss = 0
                    for xb, yb in train_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        optimizer.zero_grad()
                        outputs = model(xb)
                        loss = criterion(outputs, yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                        epoch_loss += loss.item()
                    train_losses.append(epoch_loss / len(train_loader))

                    model.eval()
                    val_loss = 0
                    preds = []
                    with torch.no_grad():
                        for xb, yb in val_loader:
                            xb, yb = xb.to(device), yb.to(device)
                            outputs = model(xb)
                            val_loss += criterion(outputs, yb).item()
                            preds.extend(outputs.argmax(1).cpu().numpy())
                    val_losses.append(val_loss / len(val_loader))
                    val_acc = accuracy_score(y_val, preds)
                    val_accs.append(val_acc)
                    scheduler.step(val_loss)

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc

                train_losses_all.append(train_losses)
                val_losses_all.append(val_losses)
                val_accs_all.append(val_accs)

                model.eval()
                with torch.no_grad():
                    full_probs = torch.softmax(model(torch.tensor(X_scaled, dtype=torch.float32).to(device)), dim=1).cpu().numpy()
                final_probs += full_probs / n_splits
                fold_scores.append(best_val_acc)

                self.update_status(f"Fold {fold+1}/{n_splits} – Best Val Acc: {best_val_acc*100:.1f}%")

            preds = np.argmax(final_probs, axis=1)

            acc = accuracy_score(y, preds) * 100
            precision = precision_score(y, preds, average='weighted', zero_division=0) * 100
            recall = recall_score(y, preds, average='weighted', zero_division=0) * 100
            f1 = f1_score(y, preds, average='weighted', zero_division=0) * 100
            auc = roc_auc_score(y, final_probs, multi_class='ovr', average='weighted')

            cm = confusion_matrix(y, preds)

            specificity = []
            sensitivity = []
            for i in range(len(cm)):
                tn = cm.sum() - (cm[i,:].sum() + cm[:,i].sum() - cm[i,i])
                fp = cm[:,i].sum() - cm[i,i]
                specificity.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
                sensitivity.append(cm[i,i] / cm[i,:].sum() if cm[i,:].sum() > 0 else 0)

            avg_specificity = np.mean(specificity) * 100
            avg_sensitivity = np.mean(sensitivity) * 100

            report = classification_report(y, preds, target_names=le.classes_, zero_division=0)
            report += f"\n{'='*60}\n"
            report += f"5-Fold CV Accuracy (mean): {np.mean(fold_scores)*100:.2f}%\n"
            report += f"Final Neural Net Accuracy: {acc:.2f}%\n"
            report += f"Precision: {precision:.2f}% | Recall: {recall:.2f}% | F1: {f1:.2f}% | AUC: {auc*100:.2f}%\n"

            # Training curves (average across folds)
            avg_train_loss = np.mean(train_losses_all, axis=0)
            avg_val_loss = np.mean(val_losses_all, axis=0)
            avg_val_acc = np.mean(val_accs_all, axis=0)

            plt.figure(figsize=(10,6))
            plt.plot(avg_train_loss, label='Train Loss', color='#9b59b6')
            plt.plot(avg_val_loss, label='Val Loss', color='#e91e63')
            plt.twinx()
            plt.plot(avg_val_acc, label='Val Accuracy', color='#2ecc71', linestyle='--')
            plt.title('Neural Network Training Curves')
            plt.legend()
            plt.tight_layout()
            plt.savefig('training_curves.png', dpi=150)
            plt.close()

            # Other plots same as before
            plt.figure(figsize=(10,6))
            pd.Series(le.inverse_transform(y)).value_counts().sort_index().plot(kind='bar', color='skyblue')
            plt.title('Class Distribution')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('class_distribution.png', dpi=150)
            plt.savefig('visualizations/class_distribution.png', dpi=150)
            plt.close()

            plt.figure(figsize=(8,6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
            plt.title('Confusion Matrix')
            plt.tight_layout()
            plt.savefig('confusion_matrix.png', dpi=150)
            plt.close()

            self.after(0, lambda: self.draw_progress_ring(self.metric_canvases["Accuracy"], acc, self.accent_color))
            self.after(0, lambda: self.draw_progress_ring(self.metric_canvases["precision"], precision, "#2ecc71"))
            self.after(0, lambda: self.draw_progress_ring(self.metric_canvases["recall"], recall, "#3498db"))
            self.after(0, lambda: self.draw_progress_ring(self.metric_canvases["f1"], f1, "#e74c3c"))
            self.after(0, lambda: self.draw_progress_ring(self.metric_canvases["sensitivity"], avg_sensitivity, "#f1c40f"))
            self.after(0, lambda: self.draw_progress_ring(self.metric_canvases["specificity"], avg_specificity, "#9b59b6"))
            self.after(0, lambda: self.report_text.delete("1.0", "end"))
            self.after(0, lambda: self.report_text.insert("end", report))
            self.after(0, self.load_images)

            with open("FINAL_REPORT.txt", "w") as f:
                f.write(report)

            self.update_status(f"Neural Network Training Complete! Accuracy: {acc:.1f}%")
            self.progress.stop()
            messagebox.showinfo("Success", f"Neural Network Training Finished!\nAccuracy: {acc:.1f}%\nCV Mean: {np.mean(fold_scores)*100:.1f}%")

        except Exception as e:
            self.progress.stop()
            self.update_status("ERROR")
            messagebox.showerror("Error", str(e))
            import traceback
            with open("error_log.txt", "w") as f:
                f.write(traceback.format_exc())

    def load_images(self):
        plots = {
            "Class Distribution": ["class_distribution.png", "visualizations/class_distribution.png"],
            "Training Curves": ["training_curves.png"],
            "Confusion Matrix": ["confusion_matrix.png"]
        }
        for tab, paths in plots.items():
            loaded = False
            for path in paths:
                if os.path.exists(path):
                    try:
                        img = Image.open(path)
                        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(800, 500))
                        self.plot_labels[tab].configure(image=ctk_img, text="")
                        self.plot_labels[tab].image = ctk_img
                        loaded = True
                        break
                    except:
                        continue
            if not loaded:
                self.plot_labels[tab].configure(text="Image not found")

    def update_status(self, text):
        self.after(0, lambda: self.status.set(text))


if __name__ == "__main__":
    app = ModernAccidentClassifier()
    app.mainloop()