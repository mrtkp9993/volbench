from sklearn.linear_model import RANSACRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from estimators import garman_klass_volatility, realized_volatility
import numpy as np


def plot_volatility_with_zscore(data, symbol_name, window=30, trading_periods=252):
    gk_vol = garman_klass_volatility(
        data, window=window, trading_periods=trading_periods
    )
    realized_vol = gk_vol[symbol_name]

    mean_vol = realized_vol.mean()
    std_vol = realized_vol.std()
    z_score = (realized_vol - mean_vol) / std_vol

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 11), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )

    ax1.plot(
        realized_vol.index,
        realized_vol.values,
        "r--",
        label="Realized",
        linewidth=1.5,
        alpha=0.8,
    )
    ax1.plot(
        realized_vol.index,
        [mean_vol] * len(realized_vol),
        "b-",
        label="Mean",
        linewidth=2,
    )
    ax1.plot(
        realized_vol.index,
        [mean_vol + std_vol] * len(realized_vol),
        "g-",
        label="Std. Dev.",
        linewidth=1.5,
    )
    ax1.plot(
        realized_vol.index,
        [mean_vol - std_vol] * len(realized_vol),
        "g-",
        linewidth=1.5,
    )

    ax1.set_title(
        f"GarmanKlass ({symbol_name}, daily {realized_vol.index[0].strftime('%Y-%m-%d')} to {realized_vol.index[-1].strftime('%Y-%m-%d')})",
        fontsize=12,
    )
    ax1.set_ylabel("Volatility", fontsize=10)
    ax1.legend(loc="lower left", fontsize=9, ncol=3)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, realized_vol.max() * 1.1)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    divider = ax1.inset_axes([1.01, 0, 0.10, 1])
    bp = divider.boxplot(
        [realized_vol.values], vert=True, patch_artist=True, widths=0.6, showfliers=True
    )
    bp["boxes"][0].set_facecolor("lightblue")
    bp["boxes"][0].set_edgecolor("blue")
    divider.set_xlim(0.5, 1.5)
    divider.set_xticks([])
    divider.yaxis.tick_right()
    divider.yaxis.set_label_position("right")
    divider.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    divider.grid(True, alpha=0.3, axis="y")

    ax2.plot(z_score.index, z_score.values, "m-", linewidth=1.5)
    ax2.axhline(y=0, color="k", linestyle="-", linewidth=0.5)
    ax2.axhline(y=2, color="r", linestyle="--", linewidth=0.5, alpha=0.5)
    ax2.axhline(y=-2, color="r", linestyle="--", linewidth=0.5, alpha=0.5)
    ax2.set_ylabel("Z-Score", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.legend(["Z-Score"], loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-4, 4)

    fig.align_ylabels([ax1, ax2])
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    return fig


def plot_advanced_volatility_cone(
    data, symbol_name, windows=[30, 60, 90, 120], trading_periods=252
):
    all_vols = {}
    stats = {
        "windows": windows,
        "max": [],
        "min": [],
        "median": [],
        "q25": [],
        "q75": [],
        "current": [],
    }

    for window in windows:
        gk_vol = garman_klass_volatility(
            data, window=window, trading_periods=trading_periods
        )
        vol = gk_vol[symbol_name]
        all_vols[window] = vol

        stats["max"].append(vol.max())
        stats["min"].append(vol.min())
        stats["median"].append(vol.quantile(0.5))
        stats["q25"].append(vol.quantile(0.25))
        stats["q75"].append(vol.quantile(0.75))
        stats["current"].append(vol.iloc[-1])

    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    ax.plot(windows, stats["max"], "b-", label="Max", linewidth=2)
    ax.plot(windows, stats["median"], "r-", label="Median", linewidth=2)
    ax.plot(windows, stats["min"], "m-", label="Min", linewidth=2)
    ax.plot(windows, stats["q75"], "g-", label="75 Prctl", linewidth=1.5)
    ax.plot(windows, stats["q25"], "c-", label="25 Prctl", linewidth=1.5)
    ax.plot(
        windows,
        stats["current"],
        "r--",
        label="Realized",
        linewidth=1.5,
        marker="*",
        markersize=10,
    )

    ax.set_title(
        f"GarmanKlass ({symbol_name}, daily {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')})",
        fontsize=12,
    )
    ax.set_xlabel("Window Size (days)", fontsize=10)
    ax.set_ylabel("Annualized Volatility", fontsize=10)
    ax.legend(loc="lower left", fontsize=9, ncol=6)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, max(stats["max"]) * 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    box_ax = ax.inset_axes([1.02, 0, 0.2, 1])
    box_data = [all_vols[w].values for w in windows]
    positions = list(range(1, len(windows) + 1))

    bp = box_ax.boxplot(
        box_data,
        positions=positions,
        vert=True,
        patch_artist=True,
        widths=0.6,
        showfliers=True,
    )

    for patch in bp["boxes"]:
        patch.set_facecolor("lightblue")
        patch.set_edgecolor("blue")

    for i, window in enumerate(windows):
        box_ax.plot(i + 1, stats["current"][i], "r*", markersize=10)

    box_ax.set_xlim(0.5, len(windows) + 0.5)
    box_ax.set_xticks(positions)
    box_ax.set_xticklabels([str(w) for w in windows], fontsize=8)
    box_ax.yaxis.tick_right()
    box_ax.yaxis.set_label_position("right")
    box_ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    box_ax.grid(True, alpha=0.3, axis="y")
    box_ax.set_ylim(ax.get_ylim())

    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
    return fig


def plot_returns_regression(data, symbol_name, benchmark_name, figsize=(12, 8)):
    symbol_returns = np.log(
        data["Close"][symbol_name] / data["Close"][symbol_name].shift(1)
    )
    benchmark_returns = np.log(
        data["Close"][benchmark_name] / data["Close"][benchmark_name].shift(1)
    )

    valid_idx = ~(symbol_returns.isna() | benchmark_returns.isna())
    symbol_returns = symbol_returns[valid_idx]
    benchmark_returns = benchmark_returns[valid_idx]

    X = benchmark_returns.values.reshape(-1, 1)
    y = symbol_returns.values

    ransac = RANSACRegressor(random_state=42)
    ransac.fit(X, y)

    y_pred_ransac = ransac.predict(X)

    beta_ransac = ransac.estimator_.coef_[0]
    alpha_ransac = ransac.estimator_.intercept_
    r2_ransac = r2_score(y, y_pred_ransac)

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(
        X,
        y,
        color="blue",
        marker="o",
        s=20,
        alpha=0.3,
        label="Data Points",
    )

    X_sorted = np.sort(X, axis=0)
    ax.plot(
        X_sorted,
        ransac.predict(X_sorted),
        color="red",
        linewidth=2.5,
        label=f"RANSAC (β={beta_ransac:.3f})",
    )

    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)

    ax.set_xlabel(f"{benchmark_name} Returns", fontsize=12)
    ax.set_ylabel(f"{symbol_name} Returns", fontsize=12)
    ax.set_title(
        f"{symbol_name} vs {benchmark_name}",
        fontsize=14,
        fontweight="bold",
    )

    textstr = "\n".join(
        [
            f"  β: {beta_ransac:.4f}",
            f"  α: {alpha_ransac:.6f}",
            f"  R²: {r2_ransac:.4f}",
        ]
    )

    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    ax.text(
        0.05,
        0.95,
        textstr,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=props,
        family="monospace",
    )

    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])

    return fig
