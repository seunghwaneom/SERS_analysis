"""Browser component for the accessible step list."""
from __future__ import annotations

import param
from panel.custom import JSComponent


_RAIL_ESM = """
export function render({ model, el }) {
  // The served page has no viewport tag; without it phones lay out at 980 px.
  if (!document.querySelector('meta[name="viewport"]')) {
    const meta = document.createElement("meta");
    meta.name = "viewport";
    meta.content = "width=device-width, initial-scale=1";
    document.head.append(meta);
  }
  const nav = document.createElement("nav");
  nav.className = "sers-rail";
  const heading = document.createElement("div");
  heading.className = "sers-rail__heading";
  const title = document.createElement("span");
  const count = document.createElement("span");
  count.className = "sers-rail__count";
  heading.append(title, count);
  // Narrow screens show only the current step; the full list opens on demand.
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "sers-rail__toggle";
  toggle.setAttribute("aria-expanded", "false");
  toggle.addEventListener("click", () => {
    const open = nav.dataset.open !== "true";
    nav.dataset.open = String(open);
    toggle.setAttribute("aria-expanded", String(open));
  });
  const list = document.createElement("ol");
  list.className = "sers-rail__list";
  nav.append(heading, toggle, list);

  function draw() {
    const root = el.getRootNode();
    const active = root && root.activeElement;
    const focused = active && active.dataset ? active.dataset.step : null;
    nav.setAttribute("aria-label", model.label);
    title.textContent = model.label;
    count.textContent = model.progress_text;
    const viewed = model.steps.find((step) => step.key === model.value);
    toggle.textContent =
      (viewed ? viewed.number + " \u00b7 " + viewed.title : model.label) +
      " \u00b7 " + model.progress_text + " \u25be";
    list.replaceChildren();
    for (const step of model.steps) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sers-rail__step";
      button.dataset.step = step.key;
      button.dataset.status = step.status;
      const current = step.key === model.value;
      if (current) {
        button.setAttribute("aria-current", "step");
      }
      const marker = document.createElement("span");
      marker.className = "sers-rail__marker";
      marker.setAttribute("aria-hidden", "true");
      marker.textContent =
        step.status === "done" && !current ? "\\u2713" : String(step.number);
      const text = document.createElement("span");
      text.className = "sers-rail__text";
      const name = document.createElement("span");
      name.className = "sers-rail__name";
      name.textContent = step.number + " \\u00b7 " + step.title;
      const note = document.createElement("span");
      note.className = "sers-rail__note";
      note.textContent = step.note;
      text.append(name, note);
      button.append(marker, text);
      button.addEventListener("click", () => {
        model.value = step.key;
        nav.dataset.open = "false";
        toggle.setAttribute("aria-expanded", "false");
      });
      item.append(button);
      list.append(item);
      if (focused === step.key) {
        button.focus();
      }
    }
  }

  let lastValue = model.value;
  draw();
  model.on("steps", draw);
  model.on("value", () => {
    const changed = model.value !== lastValue;
    lastValue = model.value;
    draw();
    if (changed && typeof window !== "undefined" && typeof window.scrollTo === "function") {
      window.scrollTo({ top: 0, left: 0, behavior: "auto" });
    }
  });
  model.on("label", draw);
  model.on("progress_text", draw);
  return nav;
}
"""


class StepRail(JSComponent):
    """The step list: one button per step, its state named in words.

    ``value`` is the viewed step key; a click sets it. ``steps`` carries one
    mapping per step with ``key``, ``number``, ``title``, ``status`` (``done``,
    ``open`` or ``locked``) and ``note``.
    """

    value = param.String(default="")
    steps = param.List(default=[])
    label = param.String(default="")
    progress_text = param.String(default="")

    _esm = _RAIL_ESM
