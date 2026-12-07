import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


SPECIES = ("setosa", "versicolor", "virginica")
SPECIES_COLORS = ("#187965", "#a34e11", "#6746a3")
REGION_COLORS = ListedColormap(["#d8f0e8", "#fae4cc", "#e9e0f6"])
CLASS_LEVELS = [-0.5, 0.5, 1.5, 2.5]
CLASS_NORM = BoundaryNorm(CLASS_LEVELS, REGION_COLORS.N)
PROBABILITY_LEVELS = np.linspace(0, 1, 21)


def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(
        xx, yy, region, levels=CLASS_LEVELS,
        cmap=REGION_COLORS, norm=CLASS_NORM,
    )

    for class_id, name in enumerate(SPECIES):
        samples = X[y == class_id]
        ax.scatter(
            samples[:, 0], samples[:, 1],
            color=SPECIES_COLORS[class_id],
            edgecolors="white", linewidths=0.6, s=24, label=name,
        )

    ax.set(
        xlabel="Petal length (cm)",
        ylabel="Petal width (cm)",
        xlim=(xx.min(), xx.max()),
        ylim=(yy.min(), yy.max()),
    )
    ax.legend()


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    for class_id, (ax, name) in enumerate(zip(axes, class_names)):
        filled = ax.contourf(
            xx, yy, probabilities[..., class_id],
            levels=PROBABILITY_LEVELS, cmap="viridis",
        )
        ax.set(
            title=name,
            xlabel="Petal length (cm)",
            ylabel="Petal width (cm)",
        )
        ax.figure.colorbar(
            filled, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1],
            label="Probability",
        )


def _label_3d_axes(ax):
    ax.set(
        xlabel="Sepal width (cm)",
        ylabel="Petal length (cm)",
        zlabel="Petal width (cm)",
    )


def _draw_flowers(ax, X, y):
    for class_id in (1, 2):
        samples = X[y == class_id]
        ax.scatter(
            *samples.T, facecolors="none",
            edgecolors=SPECIES_COLORS[class_id],
            s=32, linewidths=1, depthshade=False,
            label=SPECIES[class_id],
        )
    ax.legend(loc="upper left")


def _draw_boundary(ax, model, X):
    w2, w3, w4 = model.coef_[0]
    bias = model.intercept_[0]

    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), 25)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), 25)
    x2_grid, x3_grid = np.meshgrid(x2, x3)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + bias) / w4

    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="gray", alpha=0.28)
    ax.set_zlim(X[:, 2].min() - 0.1, X[:, 2].max() + 0.1)


def _draw_probability_points(ax, model, X):
    coordinates = [
        np.linspace(X[:, column].min(), X[:, column].max(), count)
        for column, count in enumerate((11, 15, 11))
    ]
    grids = np.meshgrid(*coordinates, indexing="ij")
    probes = np.column_stack([grid.ravel() for grid in grids])

    virginica_column = list(model.classes_).index(2)
    probability = model.predict_proba(probes)[:, virginica_column]

    points = ax.scatter(
        *probes.T, c=probability, cmap="viridis",
        vmin=0, vmax=1, s=6, alpha=0.35, depthshade=False,
    )
    ax.figure.colorbar(
        points, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1],
        label="P(virginica)", shrink=0.7, pad=0.12,
    )


def plot_boundary_3d(ax, model, X, y):
    _draw_boundary(ax, model, X)
    _draw_flowers(ax, X, y)
    _label_3d_axes(ax)


def plot_probability_3d(ax, model, X, y):
    _draw_probability_points(ax, model, X)
    _draw_flowers(ax, X, y)
    _label_3d_axes(ax)


def plot_boundary_probability_3d(ax, model, X, y):
    _draw_boundary(ax, model, X)
    _draw_probability_points(ax, model, X)
    _draw_flowers(ax, X, y)
    _label_3d_axes(ax)