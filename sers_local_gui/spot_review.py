"""Owned Tk canvas for bare, non-pyplot raw spot figures."""
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class SpotReview:
    def __init__(self, parent, title, figure, owners):
        self.figure = figure
        self.owners = owners
        self.window = tk.Toplevel(parent)
        self.window.title(title)
        self.window.geometry("1000x650")
        try:
            self.canvas = FigureCanvasTkAgg(figure, master=self.window)
            self.toolbar = NavigationToolbar2Tk(self.canvas, self.window)
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            self.canvas.draw()
            self.window.protocol("WM_DELETE_WINDOW", self.close)
        except Exception:
            self.window.destroy()
            figure.clear()
            raise

    def close(self):
        if self.window is None:
            return
        self.toolbar.destroy()
        self.canvas.get_tk_widget().destroy()
        self.window.destroy()
        self.window = None
        self.figure.clear()
        if self in self.owners:
            self.owners.remove(self)
