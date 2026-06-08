# sentiment_gui.py
# GUI for the Sentiment Analysis Model
# Run with: python sentiment_gui.py

import threading
import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ── THEME ─────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

BG       = "#181818"
PANEL    = "#1f1f1f"
CARD     = "#0f3460"
ACCENT   = "#e94560"
GREEN    = "#3aad64"
RED      = "#f87171"
TEXT     = "#e2e8f0"
SUBTEXT  = "#94a3b8"
FONT     = ("Segoe UI", 13)
FONT_SM  = ("Segoe UI", 12)
FONT_LG  = ("Segoe UI", 20, "bold")
FONT_XL  = ("Segoe UI", 28, "bold")


class SentimentGUI(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Sentiment Analysis — SVM + Stacking Classifier")
        self.geometry("1400x860")
        self.minsize(1100, 700)
        self.configure(fg_color=BG)
        self.module  = None
        self.trained = False
        self._build_layout()
    # ── LAYOUT ────────────────────────────────────────────────────────────────

    def _build_layout(self):
        # ── Top bar
        top = ctk.CTkFrame(self, fg_color=PANEL, height=65, corner_radius=0)
        top.pack(fill="x", side="top")
        ctk.CTkLabel(top, text="🤖  Sentiment Analysis Model",
                     font=FONT_XL, text_color=TEXT).pack(side="left", padx=20, pady=12)
        ctk.CTkLabel(top, text="SVM · Stacking · Emoji-Aware NLP",
                     font=FONT_SM, text_color=SUBTEXT).pack(side="left", padx=5, pady=12)

        # ── Main body
        body = ctk.CTkFrame(self, fg_color=BG)
        body.pack(fill="both", expand=True, padx=15, pady=10)

        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # Left panel
        left = ctk.CTkFrame(body, fg_color=PANEL, corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._build_left(left)

        # Right panel (graphs + log tab)
        right = ctk.CTkFrame(body, fg_color=PANEL, corner_radius=12)
        right.grid(row=0, column=1, sticky="nsew")
        self._build_right(right)

    def _build_left(self, parent):
        parent.columnconfigure(0, weight=1)

        # ── Title
        ctk.CTkLabel(parent, text="Control Panel",
                     font=FONT_LG, text_color=TEXT).pack(anchor="w", padx=16, pady=(16, 4))
        ctk.CTkLabel(parent, text="Train the model, then test any sentence below.",
                     font=FONT_SM, text_color=SUBTEXT).pack(anchor="w", padx=16)
        ctk.CTkFrame(parent, fg_color=GREEN, height=2).pack(fill="x", padx=16, pady=10)

        # ── Train button
        self.train_btn = ctk.CTkButton(
            parent, text="▶  Train Model",
            font=("Segoe UI", 14, "bold"),
            fg_color=GREEN, hover_color="#277543",
            height=46, corner_radius=8,
            command=self._start_training
        )
        self.train_btn.pack(fill="x", padx=16, pady=(4, 4))
        self.status_lbl = ctk.CTkLabel(
            parent,
            text="Status: Not trained",
            font=("Segoe UI", 12, "bold"),
            text_color=SUBTEXT
        )
        self.status_lbl.pack(anchor="w", padx=16, pady=(0, 8))

        ctk.CTkFrame(parent, fg_color=GREEN, height=2).pack(fill="x", padx=16, pady=4)

        # ── Prediction section
        ctk.CTkLabel(parent, text="Predict Sentiment",
                     font=FONT_LG, text_color=TEXT).pack(anchor="w", padx=16, pady=(12, 2))
        ctk.CTkLabel(parent, text="Type any text — emojis supported 😊 😡",
                     font=FONT_SM, text_color=SUBTEXT).pack(anchor="w", padx=16)

        self.input_box = ctk.CTkTextbox(
            parent, height=90, font=("Segoe UI", 13),
            fg_color=BG, text_color=TEXT,
            corner_radius=8, wrap="word"
        )
        self.input_box.pack(fill="x", padx=16, pady=(8, 6))

        self.predict_btn = ctk.CTkButton(
            parent, text="🔍  Classify Sentence",
            font=("Segoe UI", 13, "bold"),
            fg_color=CARD, hover_color="#1e4080",
            height=42, corner_radius=8,
            state="disabled",
            command=self._predict
        )
        self.predict_btn.pack(fill="x", padx=16, pady=(0, 8))

        # Result card
        result_frame = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=10)
        result_frame.pack(fill="x", padx=16, pady=(0, 8))

        ctk.CTkLabel(result_frame, text="Result",
                     font=FONT_SM, text_color=SUBTEXT).pack(anchor="w", padx=14, pady=(10, 0))

        self.result_lbl = ctk.CTkLabel(
            result_frame, text="—",
            font=("Segoe UI Emoji", 26, "bold"), text_color=TEXT
        )
        self.result_lbl.pack(pady=(2, 2))

        self.cleaned_lbl = ctk.CTkLabel(
            result_frame, text="",
            font=("Consolas", 10), text_color=SUBTEXT, wraplength=290
        )
        self.cleaned_lbl.pack(padx=10, pady=(0, 12))

        # ── Accuracy display
        ctk.CTkFrame(parent, fg_color=GREEN, height=2).pack(fill="x", padx=16, pady=6)
        self.acc_lbl = ctk.CTkLabel(
            parent, text="Accuracy: —",
            font=("Segoe UI", 15, "bold"), text_color=TEXT
        )
        self.acc_lbl.pack(pady=8)

    def _build_right(self, parent):
        ctk.CTkLabel(parent, text="Visualizations & Log",
                     font=FONT_LG, text_color=TEXT).pack(anchor="w", padx=16, pady=(16, 4))
        ctk.CTkLabel(parent, text="Training log updates live. Graphs appear after training completes.",
                     font=FONT_SM, text_color=SUBTEXT).pack(anchor="w", padx=16)

        ctk.CTkFrame(parent, fg_color=GREEN, height=2).pack(fill="x", padx=16, pady=10)

        # Tab view — now includes Training Log tab
        self.tabs = ctk.CTkTabview(parent, fg_color=BG, corner_radius=8)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.tab_log   = self.tabs.add("📋  Training Log")
        self.tab_wc    = self.tabs.add("☁️  Word Clouds")
        self.tab_cm    = self.tabs.add("🎯  Confusion Matrix")
        self.tab_feat  = self.tabs.add("🔤  Top Features")
        self.tab_emoji = self.tabs.add("😀  Emoji Features")

        # ── Training log lives inside its tab — full size
        self.log_box = ctk.CTkTextbox(
            self.tab_log,
            font=("Consolas", 12),
            fg_color="#080818",
            text_color="#7dd3fc",
            corner_radius=8,
            wrap="word"
        )
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

        # Placeholder canvases for graph tabs
        self.canvas_wc    = self._placeholder(self.tab_wc,    "Train the model to see word clouds")
        self.canvas_cm    = self._placeholder(self.tab_cm,    "Train the model to see the confusion matrix")
        self.canvas_feat  = self._placeholder(self.tab_feat,  "Train the model to see top features")
        self.canvas_emoji = self._placeholder(self.tab_emoji, "Train the model to see emoji feature weights")

    def _placeholder(self, parent, message):
        fig, ax = plt.subplots(figsize=(6, 4), facecolor=BG)
        ax.set_facecolor(BG)
        ax.text(0.5, 0.5, message, ha="center", va="center",
                color=SUBTEXT, fontsize=12, transform=ax.transAxes)
        ax.axis("off")
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        plt.close(fig)
        return canvas

    # ── TRAINING ──────────────────────────────────────────────────────────────

    def _start_training(self):
        self.train_btn.configure(state="disabled", text="⏳  Training...")
        self.status_lbl.configure(text="Status: Training in progress...")
        self.log_box.delete("0.0", "end")
        # Switch to log tab so user sees progress immediately
        self.tabs.set("📋  Training Log")
        thread = threading.Thread(target=self._train_thread, daemon=True)
        thread.start()

    def _train_thread(self):
        import sys
        from sentiment_analysis_model import SentimentModule

        old_stdout = sys.stdout
        sys.stdout = _LogCapture(self._append_log)

        try:
            self.module = SentimentModule()
            self.module.combine_datasets(sample_size=100000)
            self.module.preprocess()
            self.module.vectorize()
            self.module.build_model()
            self.module.train()
            self.module.evaluate()
            self.trained = True
        except Exception as e:
            self._append_log(f"\n[ERROR] {e}\n")
        finally:
            sys.stdout = old_stdout

        if self.trained:
            self.after(0, self._on_training_done)

    def _append_log(self, text):
        self.after(0, lambda t=text: self._safe_append(t))

    def _safe_append(self, text):
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")

    def _on_training_done(self):
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(self.module.y_test, self.module.predictions)
        self.acc_lbl.configure(text=f"Accuracy: {acc * 100:.2f}%")
        self.status_lbl.configure(text="Status: ✅ Training complete")
        self.train_btn.configure(state="normal", text="🔄  Re-train Model")
        self.predict_btn.configure(state="normal")
        self._draw_word_clouds()
        self._draw_confusion_matrix()
        self._draw_top_features()
        self._show_snackbar(f"✅  Training complete!  Accuracy: {acc * 100:.2f}%")

    def _show_snackbar(self, message, color="#3aad64", duration=4000):
        """Slide-up toast notification that auto-dismisses."""
        snack = ctk.CTkFrame(self, fg_color=color, corner_radius=12)
        ctk.CTkLabel(
            snack, text=message,
            font=("Segoe UI", 13, "bold"), text_color="white"
        ).pack(pady=14, padx=28)

        def _animate(rely):
            if rely > 0.94:
                snack.place(relx=0.5, rely=rely, anchor="s", relwidth=0.46)
                self.after(10, lambda: _animate(round(rely - 0.006, 3)))
            else:
                snack.place(relx=0.5, rely=0.94, anchor="s", relwidth=0.46)

        _animate(1.04)
        self.after(duration, snack.destroy)

    # ── GRAPHS ────────────────────────────────────────────────────────────────

    def _draw_word_clouds(self):
        """Word clouds for positive and negative training samples."""
        try:
            from wordcloud import WordCloud
        except ImportError:
            self._placeholder(self.tab_wc, "Install wordcloud: pip install wordcloud")
            return

        pos_text = ' '.join(self.module.X_train[self.module.y_train == 1].tolist())
        neg_text = ' '.join(self.module.X_train[self.module.y_train == 0].tolist())

        pos_wc = WordCloud(
            width=700, height=340, background_color='#0d1b2a',
            colormap='Greens', max_words=100, collocations=False
        ).generate(pos_text)

        neg_wc = WordCloud(
            width=700, height=340, background_color='#0d1b2a',
            colormap='Reds', max_words=100, collocations=False
        ).generate(neg_text)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4), facecolor=BG)
        ax1.imshow(pos_wc, interpolation='bilinear')
        ax1.axis('off')
        ax1.set_title('Positive Sentiment', color=GREEN, fontsize=11, fontweight='bold', pad=8)

        ax2.imshow(neg_wc, interpolation='bilinear')
        ax2.axis('off')
        ax2.set_title('Negative Sentiment', color=RED, fontsize=11, fontweight='bold', pad=8)

        fig.suptitle('Word Clouds — Most Common Words per Class', color=TEXT, fontsize=11)
        fig.tight_layout()
        self._update_canvas(self.canvas_wc, self.tab_wc, fig)
        plt.close(fig)

    def _draw_confusion_matrix(self):
        cm   = confusion_matrix(self.module.y_test, self.module.predictions)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"])

        fig, ax = plt.subplots(figsize=(5, 4), facecolor=BG)
        ax.set_facecolor(BG)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Confusion Matrix", color=TEXT, fontsize=11)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(SUBTEXT)
        ax.yaxis.label.set_color(SUBTEXT)

        fig.tight_layout()
        self._update_canvas(self.canvas_cm, self.tab_cm, fig)
        plt.close(fig)

    def _draw_top_features(self, n=12):
        coef          = self.module.model.final_estimator_.coef_[0]
        feature_names = np.array(self.module.vectorizer.get_feature_names_out())
        n_base_out    = len(coef) - len(feature_names)   # auto-detect: total - vocab
        tfidf_coef    = coef[n_base_out:]

        top_pos_idx = np.argsort(tfidf_coef)[-n:]
        top_neg_idx = np.argsort(tfidf_coef)[:n]

        # ── Chart 1: Overall top positive / negative features ──────────────
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4.5), facecolor=BG)
        for ax in (ax1, ax2):
            ax.set_facecolor("#0d1b2a")
            ax.tick_params(colors=SUBTEXT, labelsize=8)
            for spine in ax.spines.values():
                spine.set_edgecolor("#2d3748")

        ax1.barh(feature_names[top_pos_idx], tfidf_coef[top_pos_idx],
                 color=GREEN, alpha=0.85)
        ax1.set_title(f"Top {n} Positive", color=TEXT, fontsize=10)
        ax1.set_xlabel("SVM Weight", color=SUBTEXT, fontsize=8)

        ax2.barh(feature_names[top_neg_idx], tfidf_coef[top_neg_idx],
                 color=RED, alpha=0.85)
        ax2.set_title(f"Top {n} Negative", color=TEXT, fontsize=10)
        ax2.set_xlabel("SVM Weight", color=SUBTEXT, fontsize=8)

        fig.suptitle("Words the SVM Learned", color=TEXT, fontsize=11)
        fig.tight_layout()
        self._update_canvas(self.canvas_feat, self.tab_feat, fig)
        plt.close(fig)

        # ── Chart 2: Top emojis directly from emoji_sentiment_map ────────────
        # Read scores straight from the CSV lookup table and display actual
        # emoji characters as y-axis labels using Segoe UI Emoji font.
        import emoji as emoji_lib
        emoji_map = self.module.emoji_sentiment_map
        if not emoji_map:
            return

        # Filter to emotionally expressive emojis only (faces, hearts, gestures)
        EMOTIONAL_KEYWORDS = {
            'face', 'heart', 'hand', 'thumb', 'finger', 'smile', 'laugh',
            'cry', 'kiss', 'hug', 'sob', 'tear', 'sweat', 'angry', 'joy',
            'fear', 'grin', 'pray', 'clap', 'wave', 'eyes', 'skull',
            'ghost', 'devil', 'angel', 'frown', 'wink', 'nerd', 'rage',
            'weary', 'tired', 'confused', 'pensive', 'relieved', 'head',
            'muscle', 'nose', 'ear', 'brain', 'eye', 'tongue', 'lip',
            'neutral', 'expressionless', 'unamused', 'persevere', 'triumph'
        }

        def _is_emotional(char):
            try:
                name = emoji_lib.demojize(char).strip(':').lower()
                return any(kw in name for kw in EMOTIONAL_KEYWORDS)
            except Exception:
                return False

        sorted_emos = sorted(
            [(c, s) for c, s in emoji_map.items() if _is_emotional(c)],
            key=lambda x: x[1])
        top_neg_emos = sorted_emos[:10]          # 10 most negative
        top_pos_emos = list(reversed(sorted_emos[-10:]))   # 10 most positive

        all_emos = top_pos_emos + top_neg_emos

        def make_label(char):
            try:
                name = emoji_lib.demojize(char).strip(':').replace('_', ' ')[:22]
            except Exception:
                name = ''
            return f"{char}  {name}"

        labels     = [make_label(c) for c, _ in all_emos]
        scores     = [s for _, s in all_emos]
        bar_colors = [GREEN if s > 0 else RED for s in scores]

        fig2, ax = plt.subplots(figsize=(8, 7), facecolor=BG)
        ax.set_facecolor("#0d1b2a")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2d3748")

        y_pos = range(len(labels))
        ax.barh(y_pos, scores, color=bar_colors, alpha=0.85)
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(labels, fontfamily="Segoe UI Emoji",
                           fontsize=10, color=TEXT)
        ax.tick_params(axis='x', colors=SUBTEXT, labelsize=8)
        ax.axvline(0, color=SUBTEXT, linewidth=0.8, linestyle='--')
        ax.set_title('Top Emojis by Sentiment Score\n(from Emoji Sentiment CSV — direct lookup)',
                     color=TEXT, fontsize=10)
        ax.set_xlabel('Sentiment Score  (−1 = most negative · +1 = most positive)',
                      color=SUBTEXT, fontsize=8)

        fig2.tight_layout()
        self._update_canvas(self.canvas_emoji, self.tab_emoji, fig2)
        plt.close(fig2)

    def _update_canvas(self, old_canvas, parent, fig):
        old_canvas.get_tk_widget().destroy()
        new_canvas = FigureCanvasTkAgg(fig, master=parent)
        new_canvas.get_tk_widget().pack(fill="both", expand=True)
        new_canvas.draw()

    # ── PREDICTION ────────────────────────────────────────────────────────────

    def _predict(self):
        if not self.trained or self.module is None:
            return

        text = self.input_box.get("0.0", "end").strip()
        if not text:
            return

        cleaned    = self.module.clean_text(text)
        vectorized = self.module.vectorizer.transform([cleaned])
        raw_score  = self.module.model.decision_function(vectorized)[0]
        ml_prob    = float(1 / (1 + np.exp(-raw_score)))
        emoji_score = self.module._compute_emoji_score(text)

        if emoji_score is not None:
            emoji_prob  = (emoji_score + 1) / 2
            final_score = 0.65 * ml_prob + 0.35 * emoji_prob
        else:
            final_score = ml_prob

        result = 1 if final_score >= 0.5 else 0

        if result == 1:
            self.result_lbl.configure(text="Positive 😊", text_color=GREEN)
        else:
            self.result_lbl.configure(text="Negative 😞", text_color=RED)

        mode = "Hybrid" if emoji_score is not None else "ML only"
        self.cleaned_lbl.configure(
            text=f"Cleaned: {cleaned[:120]}\nScore: {final_score:.3f}  [{mode}]"
        )


# ── STDOUT CAPTURE ────────────────────────────────────────────────────────────

class _LogCapture:
    """Redirect print() output to the GUI log box."""
    def __init__(self, callback):
        self.callback = callback
        self.buffer   = ""

    def write(self, text):
        self.buffer += text
        if "\n" in self.buffer:
            lines = self.buffer.split("\n")
            for line in lines[:-1]:
                self.callback(line)
            self.buffer = lines[-1]

    def flush(self):
        if self.buffer:
            self.callback(self.buffer)
            self.buffer = ""


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = SentimentGUI()
    app.mainloop()
