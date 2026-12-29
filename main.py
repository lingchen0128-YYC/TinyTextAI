from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np

from data import build_vocabulary, encode_documents, read_text_files, split_documents
from model import TinyCharMLP
from trainer import train_model

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DATA"
MODEL_DIR = BASE_DIR / "models"
CHECKPOINT = MODEL_DIR / "tinytext_checkpoint.npz"


class TinyTextAIApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("TinyTextAI 0.2 – Szövegfolytató neurális hálózat")
        self.root.geometry("1040x740")
        self.root.minsize(900, 640)

        self.messages: queue.Queue[dict] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.model: TinyCharMLP | None = None
        self.history: list[dict] = []
        self.dataset_docs: list[str] = []
        self.dataset_paths: list[Path] = []

        self._build_ui()
        self.refresh_dataset()
        self.load_checkpoint(silent=True)
        self.root.after(120, self._poll_messages)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Sub.TLabel", font=("Segoe UI", 10))
        style.configure("Action.TButton", padding=(10, 7))

        header = ttk.Frame(self.root, padding=(18, 14, 18, 8))
        header.pack(fill="x")
        ttk.Label(header, text="TinyTextAI 0.2", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Kisméretű, karakteralapú neurális nyelvi modell", style="Sub.TLabel").pack(anchor="w", pady=(2, 0))

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=8)
        self.home_tab = ttk.Frame(self.notebook, padding=16)
        self.train_tab = ttk.Frame(self.notebook, padding=16)
        self.generate_tab = ttk.Frame(self.notebook, padding=16)
        self.data_tab = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(self.home_tab, text="Áttekintés")
        self.notebook.add(self.train_tab, text="Tanítás")
        self.notebook.add(self.generate_tab, text="Szövegfolytatás")
        self.notebook.add(self.data_tab, text="Adatok")
        self._build_home()
        self._build_train()
        self._build_generate()
        self._build_data()

        self.status_var = tk.StringVar(value="Készen áll.")
        ttk.Separator(self.root).pack(fill="x", padx=14, pady=(4, 0))
        ttk.Label(self.root, textvariable=self.status_var, padding=(16, 7), anchor="w").pack(fill="x")

    def _build_home(self) -> None:
        frame = self.home_tab
        ttk.Label(frame, text="Üdv a TinyTextAI-ban!", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            frame,
            text=("A modell a DATA mappában lévő .txt fájlokból tanul, majd a megadott szöveg után "
                  "új karaktereket generál. Ez egy tanulóprojekt, nem általános kérdés-válasz chatbot."),
            wraplength=850,
        ).pack(anchor="w", pady=(8, 18))

        cards = ttk.Frame(frame)
        cards.pack(fill="x", pady=(0, 16))
        self.home_data_var = tk.StringVar(value="Adatok: –")
        self.home_model_var = tk.StringVar(value="Modell: nincs betöltve")
        self.home_params_var = tk.StringVar(value="Paraméterek: –")
        for textvar in (self.home_data_var, self.home_model_var, self.home_params_var):
            box = ttk.LabelFrame(cards, text="Állapot", padding=12)
            box.pack(side="left", fill="both", expand=True, padx=(0, 8))
            ttk.Label(box, textvariable=textvar, wraplength=250).pack(anchor="w")

        how = ttk.LabelFrame(frame, text="Gyors indulás", padding=12)
        how.pack(fill="x", pady=8)
        for line in (
            "1. Másolj magyar vagy más nyelvű .txt fájlokat a DATA mappába.",
            "2. Az Adatok fülön ellenőrizd, hogy a program megtalálta-e őket.",
            "3. A Tanítás fülön indítsd el a tanítást.",
            "4. A Szövegfolytatás fülön adj meg egy kezdőszöveget.",
        ):
            ttk.Label(how, text=line).pack(anchor="w", pady=3)

        buttons = ttk.Frame(frame)
        buttons.pack(anchor="w", pady=14)
        ttk.Button(buttons, text="DATA mappa megnyitása", command=lambda: self.open_folder(DATA_DIR), style="Action.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="Checkpoint betöltése", command=self.load_checkpoint, style="Action.TButton").pack(side="left")

        note = ttk.LabelFrame(frame, text="Hogyan működik?", padding=12)
        note.pack(fill="x", pady=8)
        ttk.Label(
            note,
            text=("A hálózat karakterbeágyazást és két rejtett, teljesen összekapcsolt réteget használ. "
                  "A bemenete az előző 32 karakter; a kimenete a következő karakter valószínűségeinek listája. "
                  "Az MLP nem érti úgy a szöveget, mint egy ember: a tanítóadatok mintázatait tanulja meg."),
            wraplength=850,
        ).pack(anchor="w")

    def _build_train(self) -> None:
        frame = self.train_tab
        ttk.Label(frame, text="Modell tanítása", style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text="A tanítás külön szálon fut, ezért a grafikus felület közben is használható.").pack(anchor="w", pady=(4, 12))

        controls = ttk.LabelFrame(frame, text="Tanítási beállítások", padding=12)
        controls.pack(fill="x")
        self.epochs_var = tk.StringVar(value="5")
        self.steps_var = tk.StringVar(value="120")
        self.batch_var = tk.StringVar(value="64")
        self.lr_var = tk.StringVar(value="0.001")
        self.fresh_var = tk.BooleanVar(value=False)
        fields = [
            ("Epochs", self.epochs_var, "Hányszor fusson végig a tanítási cikluson."),
            ("Lépés / epoch", self.steps_var, "Egy epoch frissítéseinek száma."),
            ("Batch méret", self.batch_var, "Egy frissítésben feldolgozott példák száma."),
            ("Tanulási ráta", self.lr_var, "Például 0.001."),
        ]
        for i, (label, var, help_text) in enumerate(fields):
            cell = ttk.Frame(controls)
            cell.grid(row=0, column=i, padx=(0, 12), sticky="w")
            ttk.Label(cell, text=label).pack(anchor="w")
            ttk.Entry(cell, textvariable=var, width=12).pack(anchor="w", pady=4)
            ttk.Label(cell, text=help_text, wraplength=150).pack(anchor="w")
        ttk.Checkbutton(controls, text="Új modell indítása (a meglévő checkpoint helyett)", variable=self.fresh_var).grid(row=1, column=0, columnspan=4, sticky="w", pady=(12, 0))

        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=12)
        self.start_button = ttk.Button(actions, text="Tanítás indítása / folytatása", command=self.start_training, style="Action.TButton")
        self.start_button.pack(side="left", padx=(0, 8))
        self.stop_button = ttk.Button(actions, text="Leállítás", command=self.stop_training, state="disabled", style="Action.TButton")
        self.stop_button.pack(side="left")
        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(2, 6))
        self.progress_var = tk.StringVar(value="Még nem fut tanítás.")
        ttk.Label(frame, textvariable=self.progress_var).pack(anchor="w")

        chart_frame = ttk.LabelFrame(frame, text="Veszteség alakulása (loss)", padding=8)
        chart_frame.pack(fill="x", pady=(8, 0))
        self.loss_canvas = tk.Canvas(chart_frame, height=150, background="white", highlightthickness=1, highlightbackground="#d0d0d0")
        self.loss_canvas.pack(fill="x", expand=True)
        self.loss_canvas.bind("<Configure>", lambda _event: self.draw_loss_chart())

        log_frame = ttk.LabelFrame(frame, text="Tanítási napló", padding=8)
        log_frame.pack(fill="both", expand=True, pady=(12, 0))
        self.train_log = tk.Text(log_frame, height=13, wrap="word", state="disabled", font=("Consolas", 9))
        scroll = ttk.Scrollbar(log_frame, command=self.train_log.yview)
        self.train_log.configure(yscrollcommand=scroll.set)
        self.train_log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _build_generate(self) -> None:
        frame = self.generate_tab
        ttk.Label(frame, text="Szövegfolytatás", style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text="Írj be egy kezdést, a modell pedig megpróbálja folytatni.").pack(anchor="w", pady=(4, 12))
        self.prompt_var = tk.StringVar(value="Budapest,")
        prompt_frame = ttk.LabelFrame(frame, text="Kezdőszöveg", padding=10)
        prompt_frame.pack(fill="x")
        ttk.Entry(prompt_frame, textvariable=self.prompt_var).pack(fill="x")

        options = ttk.Frame(frame)
        options.pack(fill="x", pady=10)
        self.length_var = tk.StringVar(value="240")
        self.temp_var = tk.StringVar(value="0.85")
        self.topk_var = tk.StringVar(value="12")
        for label, var in (("Új karakterek", self.length_var), ("Temperature", self.temp_var), ("Top-k", self.topk_var)):
            cell = ttk.Frame(options)
            cell.pack(side="left", padx=(0, 14))
            ttk.Label(cell, text=label).pack(anchor="w")
            ttk.Entry(cell, textvariable=var, width=12).pack(anchor="w", pady=3)

        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(0, 10))
        ttk.Button(actions, text="Generálás", command=self.generate_text, style="Action.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Checkpoint betöltése", command=self.load_checkpoint, style="Action.TButton").pack(side="left")

        output_frame = ttk.LabelFrame(frame, text="A modell folytatása", padding=8)
        output_frame.pack(fill="both", expand=True)
        self.output = tk.Text(output_frame, wrap="word", font=("Segoe UI", 11))
        output_scroll = ttk.Scrollbar(output_frame, command=self.output.yview)
        self.output.configure(yscrollcommand=output_scroll.set)
        self.output.pack(side="left", fill="both", expand=True)
        output_scroll.pack(side="right", fill="y")

    def _build_data(self) -> None:
        frame = self.data_tab
        ttk.Label(frame, text="Tanítóadatok", style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text="A program a DATA mappában és annak almappáiban keresi a .txt fájlokat.").pack(anchor="w", pady=(4, 10))
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(0, 8))
        ttk.Button(actions, text="Lista frissítése", command=self.refresh_dataset).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="DATA mappa megnyitása", command=lambda: self.open_folder(DATA_DIR)).pack(side="left")
        self.data_summary_var = tk.StringVar(value="Még nincs beolvasott adat.")
        ttk.Label(frame, textvariable=self.data_summary_var).pack(anchor="w", pady=4)
        list_frame = ttk.LabelFrame(frame, text="Talált szövegfájlok", padding=8)
        list_frame.pack(fill="both", expand=True, pady=8)
        self.data_list = tk.Listbox(list_frame, font=("Consolas", 10))
        scroll = ttk.Scrollbar(list_frame, command=self.data_list.yview)
        self.data_list.configure(yscrollcommand=scroll.set)
        self.data_list.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _append_log(self, line: str) -> None:
        self.train_log.configure(state="normal")
        self.train_log.insert("end", line + "\n")
        self.train_log.see("end")
        self.train_log.configure(state="disabled")

    def refresh_dataset(self) -> None:
        self.dataset_docs, self.dataset_paths = read_text_files(DATA_DIR)
        total_chars = sum(len(doc) for doc in self.dataset_docs)
        self.data_list.delete(0, "end")
        for path, text in zip(self.dataset_paths, self.dataset_docs):
            relative = path.relative_to(DATA_DIR)
            self.data_list.insert("end", f"{relative}    |    {len(text):,} karakter")
        self.data_summary_var.set(f"Fájlok: {len(self.dataset_paths)}    |    Összes karakter: {total_chars:,}")
        self.home_data_var.set(f"Adatok: {len(self.dataset_paths)} TXT fájl, {total_chars:,} karakter")
        self.status_var.set(f"Adatok frissítve: {len(self.dataset_paths)} fájl.")

    def load_checkpoint(self, silent: bool = False) -> None:
        if not CHECKPOINT.exists():
            if not silent:
                messagebox.showinfo("Checkpoint", "Még nincs mentett modell. Először indíts tanítást.")
            self.home_model_var.set("Modell: nincs betöltve")
            self.home_params_var.set("Paraméterek: –")
            return
        try:
            self.model, self.history = TinyCharMLP.load(CHECKPOINT)
            self.home_model_var.set(f"Modell: betöltve ({len(self.model.vocab)} karakteres szókészlet)")
            self.home_params_var.set(f"Paraméterek: {self.model.parameter_count:,} | frissítések: {self.model.optimizer_step:,}")
            self.draw_loss_chart()
            self.status_var.set("Checkpoint betöltve.")
            if not silent:
                messagebox.showinfo("Checkpoint", "A mentett modell sikeresen betöltve.")
        except Exception as exc:
            if not silent:
                messagebox.showerror("Betöltési hiba", f"Nem sikerült betölteni a modellt:\n{exc}")

    def start_training(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.refresh_dataset()
        if not self.dataset_docs:
            messagebox.showwarning("Nincs adat", "Másolj legalább egy nem üres .txt fájlt a DATA mappába!")
            return
        try:
            epochs = int(self.epochs_var.get())
            steps = int(self.steps_var.get())
            batch = int(self.batch_var.get())
            lr = float(self.lr_var.get())
            if min(epochs, steps, batch) <= 0 or lr <= 0:
                raise ValueError("Minden számnak pozitívnak kell lennie.")
        except ValueError as exc:
            messagebox.showerror("Hibás beállítás", f"Ellenőrizd a tanítási értékeket!\n{exc}")
            return

        vocab = build_vocabulary(self.dataset_docs)
        if len(vocab) < 2:
            messagebox.showwarning("Kevés adat", "A tanításhoz legalább két különböző karakter szükséges.")
            return
        if self.fresh_var.get():
            self.model = None
            self.history = []
        elif CHECKPOINT.exists():
            try:
                saved_model, saved_history = TinyCharMLP.load(CHECKPOINT)
                if saved_model.vocab == vocab:
                    self.model, self.history = saved_model, saved_history
                else:
                    messagebox.showinfo("Új szókészlet", "A DATA tartalma megváltozott, ezért új modell indul. A régi checkpointot a program felülírja.")
                    self.model, self.history = None, []
            except Exception:
                self.model, self.history = None, []

        if self.model is None:
            self.model = TinyCharMLP(vocab=vocab)
            self.history = []

        train_texts, valid_texts = split_documents(self.dataset_docs)
        train_encoded = encode_documents(train_texts, self.model.stoi)
        valid_encoded = encode_documents(valid_texts, self.model.stoi)
        if not train_encoded:
            messagebox.showwarning("Nincs tanítható adat", "A tanító szövegek túl rövidek vagy üresek.")
            return

        self.stop_event.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.progress.configure(value=0, maximum=max(1, epochs * steps))
        self.progress_var.set("Tanítás indul…")
        self._append_log(f"\n--- Tanítás indul | fájlok: {len(self.dataset_docs)} | vocab: {len(vocab)} | paraméterek: {self.model.parameter_count:,} ---")
        model_ref = self.model
        history_ref = self.history

        def worker_job() -> None:
            try:
                train_model(
                    model=model_ref,
                    train_docs=train_encoded,
                    valid_docs=valid_encoded,
                    epochs=epochs,
                    steps_per_epoch=steps,
                    batch_size=batch,
                    learning_rate=lr,
                    checkpoint_path=CHECKPOINT,
                    history=history_ref,
                    stop_event=self.stop_event,
                    callback=lambda item: self.messages.put(item),
                )
            except Exception as exc:
                self.messages.put({"type": "error", "message": repr(exc)})

        self.worker = threading.Thread(target=worker_job, daemon=True)
        self.worker.start()
        self.status_var.set("A tanítás fut…")

    def stop_training(self) -> None:
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            self.progress_var.set("Leállítás kérve – az aktuális lépés befejeződik…")
            self.stop_button.configure(state="disabled")

    def _poll_messages(self) -> None:
        try:
            while True:
                item = self.messages.get_nowait()
                kind = item.get("type")
                if kind == "progress":
                    self.progress.configure(value=item["completed"])
                    self.progress_var.set(
                        f"Epoch {item['epoch']}/{item['epochs']} | lépés {item['step']}/{item['steps_per_epoch']} "
                        f"| loss: {item['loss']:.4f} | összes frissítés: {item['global_step']}"
                    )
                elif kind == "epoch_done":
                    self._append_log(
                        f"Epoch {item['epoch']}/{item['epochs']} kész | train_loss={item['train_loss']:.4f} "
                        f"| val_loss={item['val_loss']:.4f} | update={item['global_step']}"
                    )
                    self.draw_loss_chart(item.get("history", []))
                elif kind == "finished":
                    self.load_checkpoint(silent=True)
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.progress_var.set("A tanítás befejeződött. A checkpoint elmentve.")
                    self.status_var.set("Tanítás befejezve, modell elmentve.")
                    self._append_log("Checkpoint mentve: models/tinytext_checkpoint.npz")
                elif kind == "error":
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    self.status_var.set("Hiba történt a tanítás közben.")
                    self._append_log("HIBA: " + item["message"])
                    messagebox.showerror("Tanítási hiba", item["message"])
        except queue.Empty:
            pass
        self.root.after(120, self._poll_messages)

    def draw_loss_chart(self, history: list[dict] | None = None) -> None:
        canvas = getattr(self, "loss_canvas", None)
        if canvas is None:
            return
        if history is None:
            history = self.history
        canvas.delete("all")
        width = max(canvas.winfo_width(), 420)
        height = max(canvas.winfo_height(), 140)
        left, right, top, bottom = 48, width - 18, 12, height - 28
        canvas.create_line(left, top, left, bottom, fill="#777777")
        canvas.create_line(left, bottom, right, bottom, fill="#777777")
        canvas.create_text(8, top + 2, text="loss", anchor="nw", fill="#444444")
        canvas.create_text(left, height - 8, text="régebbi", anchor="sw", fill="#666666")
        canvas.create_text(right, height - 8, text="újabb", anchor="se", fill="#666666")
        if not history:
            canvas.create_text(width / 2, height / 2, text="A tanítás után itt jelenik meg a görbe.", fill="#777777")
            return
        rows = [r for r in history if isinstance(r, dict) and "train_loss" in r and "val_loss" in r]
        if not rows:
            canvas.create_text(width / 2, height / 2, text="Még nincs kiértékelt epoch.", fill="#777777")
            return
        values = [float(r[k]) for r in rows for k in ("train_loss", "val_loss") if np.isfinite(float(r[k]))]
        if not values:
            return
        low, high = min(values), max(values)
        span = max(high - low, 0.05)
        low = max(0.0, low - span * 0.12)
        high += span * 0.12
        canvas.create_text(left - 7, top, text=f"{high:.2f}", anchor="e", fill="#666666")
        canvas.create_text(left - 7, bottom, text=f"{low:.2f}", anchor="e", fill="#666666")

        def points(key: str) -> list[float]:
            result = []
            denominator = max(1, len(rows) - 1)
            for i, row in enumerate(rows):
                value = float(row[key])
                x = left + (right - left) * i / denominator
                y = bottom - (value - low) / max(high - low, 1e-8) * (bottom - top)
                result.extend((x, y))
            return result

        if len(rows) == 1:
            for key, color in (("train_loss", "#2563eb"), ("val_loss", "#dc7a24")):
                value = float(rows[0][key])
                y = bottom - (value - low) / max(high - low, 1e-8) * (bottom - top)
                canvas.create_oval(left - 3, y - 3, left + 3, y + 3, fill=color, outline=color)
        else:
            canvas.create_line(*points("train_loss"), fill="#2563eb", width=2, smooth=True)
            canvas.create_line(*points("val_loss"), fill="#dc7a24", width=2, smooth=True)
        canvas.create_line(right - 150, top + 4, right - 130, top + 4, fill="#2563eb", width=2)
        canvas.create_text(right - 125, top + 4, text="train", anchor="w", fill="#333333")
        canvas.create_line(right - 75, top + 4, right - 55, top + 4, fill="#dc7a24", width=2)
        canvas.create_text(right - 50, top + 4, text="valid", anchor="w", fill="#333333")

    def generate_text(self) -> None:
        if self.model is None:
            self.load_checkpoint(silent=True)
        if self.model is None:
            messagebox.showwarning("Nincs modell", "Először tanítsd a modellt, vagy tölts be egy checkpointot.")
            return
        prompt = self.prompt_var.get()
        try:
            length = int(self.length_var.get())
            temperature = float(self.temp_var.get())
            top_k = int(self.topk_var.get())
            if length < 0 or temperature <= 0 or top_k < 0:
                raise ValueError("A hossz és a top-k nem lehet negatív, a temperature pedig legyen pozitív.")
        except ValueError as exc:
            messagebox.showerror("Hibás beállítás", str(exc))
            return
        generated = self.model.generate(prompt, max_new_chars=length, temperature=temperature, top_k=top_k)
        self.output.delete("1.0", "end")
        self.output.insert("1.0", generated)
        self.status_var.set("Szövegfolytatás elkészült.")

    @staticmethod
    def open_folder(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif os.name == "posix":
                import subprocess
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Mappamegnyitási hiba", str(exc))

    def _on_close(self) -> None:
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Kilépés", "A tanítás még fut. Biztosan kilépsz? A legutóbbi automatikus mentés megmarad."):
                return
            self.stop_event.set()
        self.root.destroy()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    TinyTextAIApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
