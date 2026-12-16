import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def compute_cost(x, y, w, b):
    """
    Compute the Squared Error Cost Function J(w, b) using NumPy vectorization.

    Formula:
        J(w, b) = (1 / (2m)) * sum((w * x + b - y)^2)

    Args:
        x (array-like (m,)): Input feature values.
        y (array-like (m,)): Target values.
        w (float): Weight parameter.
        b (float): Bias parameter.

    Returns:
        float: Total cost J(w, b).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or x.shape != y.shape:
        raise ValueError("x and y must be non-empty arrays with the same shape.")

    m = x.shape[0]
    f_wb = w * x + b
    total_cost = np.sum((f_wb - y) ** 2) / (2 * m)
    return float(total_cost)


def compute_gradient(x, y, w, b):
    """
    Compute partial derivatives (dj_dw, dj_db) using NumPy vectorization.

    Formulas:
        dj_dw = (1 / m) * sum((w * x + b - y) * x)
        dj_db = (1 / m) * sum(w * x + b - y)

    Args:
        x (array-like (m,)): Input feature values.
        y (array-like (m,)): Target values.
        w (float): Weight parameter.
        b (float): Bias parameter.

    Returns:
        tuple[float, float]: (dj_dw, dj_db)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or x.shape != y.shape:
        raise ValueError("x and y must be non-empty arrays with the same shape.")

    m = x.shape[0]
    err = (w * x + b) - y
    dj_dw = float(np.dot(err, x) / m)
    dj_db = float(np.sum(err) / m)
    return dj_dw, dj_db


def update_parameters(x, y, w, b, alpha):
    """
    Perform one simultaneous vectorized gradient descent update step for w and b.
    """
    dj_dw, dj_db = compute_gradient(x, y, w, b)
    w_new = w - alpha * dj_dw
    b_new = b - alpha * dj_db
    return w_new, b_new, dj_dw, dj_db


def gradient_descent(x, y, w_in, b_in, alpha, num_iters, verbose=True):
    """
    Run Batch Gradient Descent to optimize w and b.

    Returns:
        tuple: (w_final, b_final, J_history, p_history)
            - J_history includes initial cost at step 0 through step num_iters.
            - p_history includes initial [w_in, b_in] through final [w, b].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = float(w_in)
    b = float(b_in)

    init_cost = compute_cost(x, y, w, b)
    J_history = [init_cost]
    p_history = [(w, b)]

    log_step = max(1, math.ceil(num_iters / 10))
    if verbose:
        print(f"{'Iter':>6} | {'Cost J(w,b)':>12} | {'dj_dw':>11} | {'dj_db':>11} | {'w':>9} | {'b':>9}")
        print("-" * 72)

    for i in range(1, num_iters + 1):
        w, b, dj_dw, dj_db = update_parameters(x, y, w, b, alpha)
        cost = compute_cost(x, y, w, b)
        J_history.append(cost)
        p_history.append((w, b))

        if verbose and (i == 1 or i % log_step == 0 or i == num_iters):
            print(
                f"{i:6d} | {cost:12.4e} | {dj_dw:11.3e} | {dj_db:11.3e} | {w:9.4f} | {b:9.4f}"
            )

    return w, b, np.array(J_history), np.array(p_history)


def verify_vectorized_functions(x, y):
    """Verify vectorized cost and gradient against known analytical values."""
    assert np.isclose(compute_cost(x, y, 200.0, 100.0), 0.0), "Cost at optimum should be 0"
    assert np.isclose(compute_cost(x, y, 100.0, 100.0), 12500.0), "Cost at (100, 100) mismatch"
    dw, db = compute_gradient(x, y, 100.0, 100.0)
    assert np.isclose(dw, -250.0) and np.isclose(db, -150.0), "Gradient at (100, 100) mismatch"


def plot_dashboard(x_train, y_train, alpha, num_iters, init_w, init_b, init_J, init_p):
    """
    Display a modern 3-panel interactive dashboard:
      - Top-Left : Housing Prices Fit + Evolution of lines + Prediction point
      - Top-Right: Cost vs. Iteration with shaded area
      - Bottom   : Contour Plot of J(w, b) with clickable start point (w, b)
    """
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.alpha": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10.5,
    })

    fig = plt.figure(figsize=(12.2, 8.6))
    if getattr(fig.canvas, "manager", None) is not None:
        fig.canvas.manager.set_window_title("Homework 1 — Vectorized Cost Function & Gradient Descent")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.34, wspace=0.22)

    ax_fit = fig.add_subplot(gs[0, 0])
    ax_cost = fig.add_subplot(gs[0, 1])
    ax_contour = fig.add_subplot(gs[1, :])

    # Precompute contour grid (vectorized)
    w_grid = np.linspace(-80, 320, 110)
    b_grid = np.linspace(-50, 260, 110)
    W, B = np.meshgrid(w_grid, b_grid)
    J_grid = np.sum(((W[..., None] * x_train + B[..., None]) - y_train) ** 2, axis=-1) / (2 * x_train.shape[0])

    levels = [1, 5, 20, 80, 300, 1200, 5000, 20000, 70000]
    ax_contour.contour(W, B, J_grid, levels=levels, cmap="Spectral_r", norm=LogNorm(vmin=1, vmax=100000), linewidths=1.6, alpha=0.85)
    ax_contour.scatter([200], [100], marker="X", s=110, color="#0F172A", zorder=7, label="Global Minimum (200, 100)")

    # Dynamic artists for smooth updates on click
    x_line = np.linspace(0.5, 2.5, 50)
    ax_fit.scatter(x_train, y_train, marker="X", s=95, color="#DC2626", zorder=6, label="Actual Data")
    ghost_lines = [
        ax_fit.plot(x_line, np.zeros_like(x_line), color="#94A3B8", linestyle="--", linewidth=1.2, alpha=0.55)[0]
        for _ in range(3)
    ]
    fit_line, = ax_fit.plot(x_line, np.zeros_like(x_line), color="#0284C7", linewidth=2.8, zorder=5, label="Final Model Fit")
    pred_pt = ax_fit.scatter([1.2], [0.0], color="#16A34A", s=85, edgecolor="white", linewidth=1.5, zorder=7, label="Predict (1200 sqft)")
    pred_annot = ax_fit.annotate(
        "", xy=(1.2, 340), xytext=(1.32, 235),
        fontsize=9.5, fontweight="bold", color="#15803D",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0FDF4", edgecolor="#86EFAC"),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.4)
    )
    ax_fit.set_title("Linear Regression Fit (with Training Evolution)", fontweight="bold", pad=8)
    ax_fit.set_xlabel("Size (1000 sqft)")
    ax_fit.set_ylabel("Price ($1000s)")
    ax_fit.set_xlim(0.5, 2.5)
    ax_fit.set_ylim(0, 650)
    ax_fit.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    cost_line, = ax_cost.plot([], [], color="#0284C7", linewidth=2.5, label="Cost J(w, b)")
    cost_fill = [None]
    cost_badge = ax_cost.text(
        0.96, 0.92, "", transform=ax_cost.transAxes, ha="right", va="top",
        fontsize=9.5, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )
    ax_cost.set_title("Cost Convergence (First 200 Iterations)", fontweight="bold", pad=8)
    ax_cost.set_xlabel("Iteration")
    ax_cost.set_ylabel("Cost J(w, b)")

    path_line, = ax_contour.plot([], [], color="#DC2626", linewidth=2.3, zorder=5, label="GD Trajectory")
    path_dots = ax_contour.scatter([], [], color="#DC2626", s=26, zorder=6)
    start_dot = ax_contour.scatter([init_w], [init_b], color="#0284C7", s=105, edgecolor="white", linewidth=1.6, zorder=8, label="Start (Click anywhere)")
    ax_contour.set_title("Contour Plot of J(w, b) — Click Anywhere to Test a New Start (w, b)", fontweight="bold", pad=8)
    ax_contour.set_xlabel("w (Weight)")
    ax_contour.set_ylabel("b (Bias)")
    ax_contour.set_xlim(-80, 320)
    ax_contour.set_ylim(-50, 260)
    ax_contour.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    suptitle = fig.suptitle("", fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98)

    def render_state(w_s, b_s, J_arr, p_arr):
        w_end, b_end = p_arr[-1]
        pred_1200 = w_end * 1.2 + b_end

        suptitle.set_text(
            f"Vectorized Gradient Descent  |  Start: (w={w_s:.1f}, b={b_s:.1f})  -->  End: (w={w_end:.2f}, b={b_end:.2f}, Cost={J_arr[-1]:.2e})"
        )

        # Update Top-Left: evolution ghost lines + final fit + prediction point
        snap_iters = [0, min(10, len(p_arr) - 1), min(50, len(p_arr) - 1)]
        for g_line, idx in zip(ghost_lines, snap_iters):
            wg, bg = p_arr[idx]
            g_line.set_ydata(wg * x_line + bg)
        fit_line.set_ydata(w_end * x_line + b_end)
        pred_pt.set_offsets([[1.2, pred_1200]])
        pred_annot.xy = (1.2, pred_1200)
        pred_annot.set_text(f"1200 sqft = ${pred_1200:.1f}k")

        # Update Top-Right: Cost curve (first 200 steps)
        n_show = min(200, len(J_arr))
        iters_x = np.arange(n_show)
        j_show = J_arr[:n_show]
        cost_line.set_data(iters_x, j_show)
        if cost_fill[0] is not None:
            cost_fill[0].remove()
        cost_fill[0] = ax_cost.fill_between(iters_x, j_show, color="#0284C7", alpha=0.12)
        ax_cost.set_xlim(0, n_show - 1)
        ax_cost.set_ylim(0, max(j_show[0] * 1.08, 1.0))
        cost_badge.set_text(f"Start J: {J_arr[0]:,.1f}\nFinal J: {J_arr[-1]:.2e}")

        # Update Bottom: Contour trajectory
        sample_idx = np.unique(np.concatenate([
            np.arange(0, min(40, len(p_arr)), 4),
            np.arange(min(40, len(p_arr)), min(400, len(p_arr)), 30),
            np.arange(min(400, len(p_arr)), len(p_arr), 400),
            [len(p_arr) - 1]
        ]))
        path_line.set_data(p_arr[:, 0], p_arr[:, 1])
        path_dots.set_offsets(p_arr[sample_idx])
        start_dot.set_offsets([[w_s, b_s]])

        fig.canvas.draw_idle()

    def on_click(event):
        tb = getattr(fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", "") != "":
            return
        if event.inaxes == ax_contour and event.xdata is not None and event.ydata is not None:
            _, _, j_new, p_new = gradient_descent(
                x_train, y_train, event.xdata, event.ydata, alpha, num_iters, verbose=False
            )
            render_state(event.xdata, event.ydata, j_new, p_new)

    fig.canvas.mpl_connect("button_press_event", on_click)
    render_state(init_w, init_b, init_J, init_p)
    plt.show()


def main():
    # Training data: Housing Prices
    x_train = np.array([1.0, 2.0])      # Size in 1000 sqft
    y_train = np.array([300.0, 500.0])  # Price in $1000s

    verify_vectorized_functions(x_train, y_train)

    w_init = 0.0
    b_init = 0.0
    alpha = 1.0e-2
    iterations = 10000

    print("=== Training Linear Regression (Vectorized Cost & Gradient Descent) ===")
    w_final, b_final, J_hist, p_hist = gradient_descent(
        x_train, y_train, w_init, b_init, alpha, iterations, verbose=True
    )

    print("-" * 72)
    print(f"Final parameters : w = {w_final:.4f}, b = {b_final:.4f}")
    print(f"Final cost       : J(w, b) = {J_hist[-1]:.6e}")
    print(f"Prediction (1200 sqft, x=1.2): ${w_final * 1.2 + b_final:.1f} thousand")
    print("\nTip: Click anywhere on the bottom Contour Plot to test different starting (w, b)!")

    plot_dashboard(x_train, y_train, alpha, iterations, w_init, b_init, J_hist, p_hist)


if __name__ == "__main__":
    main()
