"""Output Toplevel window: log text, embedded plot images, and clipboard copy."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from sers_core.gallery_rendering import MATPLOTLIB_LOCK


class OutputWindow:
    """Manages the analysis output window and its plot-image clipboard menu."""

    def __init__(self, root: tk.Tk, status_var: tk.StringVar) -> None:
        self.root = root
        self.status_var = status_var
        self.window: tk.Toplevel | None = None
        self.text: tk.Text | None = None
        self.images: list[Any] = []
        self.plot_items: list[dict[str, Any]] = []
        self._output_generation = 0

    def hide(self) -> None:
        if self.window is not None:
            self.window.withdraw()

    def show(self) -> tk.Text:
        if self.window is not None and self.text is not None:
            self.window.deiconify()
            self.window.lift()
            return self.text

        window = tk.Toplevel(self.root)
        window.title("SERS Analysis Output")
        window.geometry("1320x900")
        window.minsize(900, 620)
        window.protocol("WM_DELETE_WINDOW", self.hide)
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)

        output_frame = ttk.LabelFrame(window, text="Output", style="Section.TLabelframe")
        output_frame.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(0, weight=1)

        text_widget = tk.Text(output_frame, wrap="none")
        text_widget.grid(row=0, column=0, sticky="nsew")
        text_widget.bind("<Button-3>", self.show_plot_context_menu)
        text_widget.bind("<Control-Button-1>", self.show_plot_context_menu)
        y_scrollbar = ttk.Scrollbar(output_frame, orient="vertical", command=text_widget.yview)
        y_scrollbar.grid(row=0, column=1, sticky="ns")
        x_scrollbar = ttk.Scrollbar(output_frame, orient="horizontal", command=text_widget.xview)
        x_scrollbar.grid(row=1, column=0, sticky="ew")
        text_widget.configure(yscrollcommand=y_scrollbar.set, xscrollcommand=x_scrollbar.set)

        self.window = window
        self.text = text_widget
        return text_widget

    def append_output(self, text: str) -> None:
        """Thread-safe append; workers must reach the Tk loop only via root.after()."""
        self.root.after(0, self.append_output_now, text)

    def append_output_now(self, text: str) -> None:
        """Direct append; only call from the Tk main thread."""
        output_text = self.show()
        output_text.insert("end", text)
        output_text.see("end")

    def clear_output(self) -> None:
        self._output_generation += 1
        self.images.clear()
        self.plot_items.clear()
        if self.text is not None:
            self.text.delete("1.0", "end")

    def append_figure_output(self, title: str, figure: Any) -> None:
        self._append_figure_when_ready(title, figure, self._output_generation)

    def _append_figure_when_ready(self, title: str, figure: Any, generation: int) -> None:
        if not MATPLOTLIB_LOCK.acquire(blocking=False):
            self.root.after(25, self._append_figure_when_ready, title, figure, generation)
            return
        try:
            import matplotlib.pyplot as plt

            try:
                if generation != self._output_generation:
                    return
                buffer = io.BytesIO()
                dpi = 68 if title == "Processing dashboard" else 85
                figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
            finally:
                plt.close(figure)
        finally:
            MATPLOTLIB_LOCK.release()
        self.append_png_output(title, buffer.getvalue())

    def append_png_output(self, title: str, png_bytes: bytes) -> None:
        output_text = self.show()
        encoded = base64.b64encode(png_bytes).decode("ascii")
        image = tk.PhotoImage(data=encoded, format="png")
        self.images.append(image)
        image_start = output_text.index("end")
        output_text.insert("end", f"\n[{title}]\n")
        image_index = output_text.index("end")
        output_text.image_create("end", image=image)
        mark_name = f"plot_image_{len(self.plot_items)}"
        output_text.mark_set(mark_name, image_index)
        output_text.mark_gravity(mark_name, "left")
        self.plot_items.append(
            {
                "mark": mark_name,
                "index": image_index,
                "width": image.width(),
                "height": image.height(),
                "png_bytes": png_bytes,
                "title": title,
            }
        )
        output_text.insert("end", "\n\n")
        output_text.see(image_start)

    def copy_png_to_clipboard(self, png_bytes: bytes) -> str:
        if os.name == "nt":
            try:
                import ctypes
                from PIL import Image

                image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                dib_buffer = io.BytesIO()
                image.save(dib_buffer, format="BMP")
                dib = dib_buffer.getvalue()[14:]
                data = ctypes.create_string_buffer(dib)
                size = len(dib)
                user32 = ctypes.windll.user32
                kernel32 = ctypes.windll.kernel32
                kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
                kernel32.GlobalAlloc.restype = ctypes.c_void_p
                kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
                kernel32.GlobalLock.restype = ctypes.c_void_p
                kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
                kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
                user32.OpenClipboard.argtypes = [ctypes.c_void_p]
                user32.EmptyClipboard.argtypes = []
                user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
                user32.SetClipboardData.restype = ctypes.c_void_p
                user32.CloseClipboard.argtypes = []
                handle = kernel32.GlobalAlloc(0x0002, size)
                if not handle:
                    raise OSError("GlobalAlloc failed")
                locked = kernel32.GlobalLock(handle)
                if not locked:
                    kernel32.GlobalFree(handle)
                    raise OSError("GlobalLock failed")
                ctypes.memmove(locked, data, size)
                kernel32.GlobalUnlock(handle)
                if not user32.OpenClipboard(None):
                    kernel32.GlobalFree(handle)
                    raise OSError("OpenClipboard failed")
                try:
                    user32.EmptyClipboard()
                    if not user32.SetClipboardData(8, handle):  # CF_DIB
                        kernel32.GlobalFree(handle)
                        raise OSError("SetClipboardData failed")
                    handle = None
                finally:
                    user32.CloseClipboard()
                return "image"
            except Exception as exc:
                self.append_output(
                    f"[Clipboard] image copy failed ({exc}); falling back to PNG file path\n"
                )

        fallback_path = Path(tempfile.gettempdir()) / "sers_copied_plot.png"
        fallback_path.write_bytes(png_bytes)
        self.root.clipboard_clear()
        self.root.clipboard_append(str(fallback_path))
        self.root.update_idletasks()
        return "path"

    def copy_plot_item_to_clipboard(self, item: dict[str, Any]) -> None:
        try:
            copied_kind = self.copy_png_to_clipboard(item["png_bytes"])
        except Exception as exc:
            messagebox.showerror("Copy plot failed", str(exc))
            return
        title = item.get("title", "plot")
        if copied_kind == "image":
            self.status_var.set(f"Copied plot image: {title}")
        else:
            self.status_var.set(f"Copied plot PNG path: {title}")

    def plot_item_box(self, text_widget: Any, item: dict[str, Any]) -> tuple[int, int, int, int] | None:
        mark_name = item.get("mark")
        if not mark_name:
            return None
        text_widget.update_idletasks()
        bbox = text_widget.bbox(mark_name)
        image_width = int(item.get("width", 0) or 0)
        image_height = int(item.get("height", 0) or 0)
        if bbox is not None:
            x, y, width, height = bbox
            return (
                int(x),
                int(y),
                max(int(width), image_width),
                max(int(height), image_height),
            )
        try:
            line_info = text_widget.dlineinfo(mark_name)
        except tk.TclError:
            line_info = None
        if line_info is None:
            return None
        x, y, width, height, _baseline = line_info
        return (
            int(x),
            int(y),
            max(int(width), image_width),
            max(int(height), image_height),
        )

    def plot_item_at_text_position(self, text_widget: Any, x_pos: int, y_pos: int) -> dict[str, Any] | None:
        clicked_index = text_widget.index(f"@{x_pos},{y_pos}")
        nearest_item: dict[str, Any] | None = None
        nearest_distance: int | None = None
        for item in reversed(self.plot_items):
            box = self.plot_item_box(text_widget, item)
            if box is not None:
                x, y, width, height = box
                if x <= x_pos <= x + width and y <= y_pos <= y + height:
                    return item
                if x_pos <= x + width + 24:
                    distance = min(abs(y_pos - y), abs(y_pos - (y + height)))
                    if nearest_distance is None or distance < nearest_distance:
                        nearest_distance = distance
                        nearest_item = item
            image_index = item.get("index")
            if image_index:
                try:
                    if text_widget.compare(clicked_index, ">=", image_index) and text_widget.compare(clicked_index, "<=", f"{image_index}+1c"):
                        return item
                except tk.TclError:
                    pass
        if nearest_item is not None and nearest_distance is not None and nearest_distance <= 18:
            return nearest_item
        return None

    def show_plot_context_menu(self, event: Any) -> str | None:
        text_widget = event.widget
        item = self.plot_item_at_text_position(text_widget, event.x, event.y)
        if item is None:
            return None
        menu = tk.Menu(text_widget, tearoff=False)
        menu.add_command(
            label=f"Copy plot image: {item.get('title', 'plot')}",
            command=lambda selected=item: self.copy_plot_item_to_clipboard(selected),
        )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"
