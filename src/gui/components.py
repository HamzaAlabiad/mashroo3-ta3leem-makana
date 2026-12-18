from html import escape

from src.gui.labels import display_table

import streamlit as st


def navigate(page):
    st.session_state.page = page


def heading(section, title, subtitle):
    st.html(f'<div class="eyebrow">{escape(section)}</div>')
    st.title(title)
    st.caption(subtitle)


def metrics(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def meter(fraction, color="#174C40"):
    st.html(f'<div class="track"><div class="fill" style="width:{fraction:.2%};background:{color}"></div></div>')


def report(frame):
    markup = frame.to_html(index=False, border=0, na_rep="—", escape=True,
                           float_format=lambda value: f"{value:,.4f}".rstrip("0").rstrip("."))
    st.html(f'<div class="sheet">{markup}</div>')


def table(frame, name):
    frame = display_table(frame)
    report(frame)
    st.download_button("Download CSV", frame.to_csv(index=False), f"{name}.csv",
                       mime="text/csv", icon=":material/download:", key=name)


def headline_numbers(values, prior):
    labels = ["Bookings", "Average daily rate", "Cancellation rate", "Booking lead time"]
    formats = [",", ",.2f", ".1%", ".1f"]
    for i, column in enumerate(st.columns(4)):
        value = format(values[i], formats[i]) + (" days" if i == 3 else "")
        change = "Selected period"
        if prior:
            diff = values[i] - prior[i]
            change = [f"{diff:+,.0f} bookings", f"{diff:+.2f} rate units",
                      f"{diff*100:+.1f} percentage points", f"{diff:+.1f} days"][i]
        column.html(f"""
            <div class="panel"><div class="statline">{labels[i]}<i></i></div>
            <strong>{value}</strong><span class="delta">{change}</span></div>""")
    animate_numbers()


def animate_numbers():
    st.html(r"""
    <script>
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      for (const node of document.querySelectorAll(".panel strong:not([data-ready])")) {
        node.dataset.ready = "yes";
        const original = node.textContent;
        const total = parseFloat(original.replaceAll(",", ""));
        const suffix = original.replace(/[0-9,.]/g, "");
        const digits = original.match(/\.[0-9]+/)?.[0].length - 1 || 0;
        const start = performance.now();
        function update(now) {
          const fraction = Math.min(1, Math.max(0, (now - start) / 480));
          node.textContent = fraction === 1 ? original : (total * fraction).toFixed(digits) + suffix;
          if (fraction < 1) requestAnimationFrame(update);
        }
        requestAnimationFrame(update);
      }
    }
    </script>
    """, unsafe_allow_javascript=True)
