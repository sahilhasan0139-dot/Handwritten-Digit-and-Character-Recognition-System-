"""Windows desktop demo for handwritten digit recognition."""

import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk

from predict import recognize


class DigitApp(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=20)
        self.pack(fill="both", expand=True)
        root.title("Ink Reader | Digits and Letters")
        root.minsize(640, 420)

        ttk.Label(self, text="Ink Reader | Digits and Letters",
                  foreground="#175768", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(self, text="Choose an image with one row of clearly separated letters and digits.").pack(
            anchor="w", pady=(4, 14)
        )
        buttons = ttk.Frame(self)
        buttons.pack(anchor="w")
        ttk.Button(buttons, text="Choose image", command=self.choose).pack(side="left")
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="left", padx=8)
        self.result = ttk.Label(self, text="", font=("Segoe UI", 16, "bold"), wraplength=590)
        self.result.pack(anchor="w", pady=12)
        previews = ttk.Frame(self)
        previews.pack(fill="x")
        previews.columnconfigure((0, 1), weight=1)
        self.original = self.preview_panel(previews, 0, "Original image")
        self.processed = self.preview_panel(previews, 1, "Binarized image")
        segment_panel = ttk.LabelFrame(self, text="Segmented characters", padding=8)
        segment_panel.pack(fill="x", pady=(12, 0))
        self.segments = ttk.Label(segment_panel)
        self.segments.pack(anchor="w", pady=(8, 0))

    @staticmethod
    def preview_panel(parent, column, title):
        panel = ttk.LabelFrame(parent, text=title, padding=8)
        panel.grid(row=0, column=column, sticky="nsew", padx=4)
        label = ttk.Label(panel)
        label.pack()
        return label

    @staticmethod
    def show_image(label, image, size):
        image.thumbnail(size, Image.Resampling.NEAREST)
        label.image = ImageTk.PhotoImage(image)
        label.configure(image=label.image)

    def clear(self):
        self.result.configure(text="")
        for label in (self.original, self.processed, self.segments):
            label.configure(image="")
            label.image = None

    def choose(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        self.clear()
        try:
            prediction, binary, digits, dataset = recognize(path)
            with Image.open(path) as image:
                original = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError) as error:
            self.result.configure(text=str(error))
            return
        self.result.configure(text=f"Prediction: {prediction}    |    Characters detected: {len(digits)}")
        self.show_image(self.original, original, (280, 190))
        self.show_image(self.processed, binary, (280, 190))
        strip = Image.new("L", (64 * len(digits), 56))
        for index, digit in enumerate(digits):
            strip.paste(digit.resize((56, 56), Image.Resampling.NEAREST), (64 * index, 0))
        self.show_image(self.segments, strip, (580, 56))


if __name__ == "__main__":
    window = tk.Tk()
    DigitApp(window)
    window.mainloop()
