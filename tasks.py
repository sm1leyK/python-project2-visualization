"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib import pyplot as plt

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    cmap = "Set1"

    ax.contourf(xx, yy, region,
                levels=[-0.5, 0.5, 1.5, 2.5],
                cmap=cmap, alpha=0.25,
                vmin=0, vmax=4)

    sc = ax.scatter(X[:, 0], X[:, 1],
                    c=y, cmap=cmap, s=20,
                    vmin=0, vmax=4)

    ax.legend(sc.legend_elements()[0],
              ["Setosa", "Versicolor", "Virginica"],
              title="Observed species")

    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Predicted regions and observed species")
    
    
    

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    levels = np.linspace(0, 1, 11)
    cmap = "viridis"
    for i in range(3):
        
        ax = axes[i]
        
        im = ax.contourf(xx,yy,probabilities[...,i],cmap=cmap,levels=levels)
        ax.set_title(f'P({class_names[i]})')
        
        ax.figure.colorbar(im, ax=ax,label="Predicted probability",
                           ticks=np.linspace(0, 1, 3))
    
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    
    cmap = "Set1"
    sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2],
           c=y, cmap=cmap,
           vmin=0, vmax=4)

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0] 
    x2_grid, x4_grid = np.meshgrid(
    np.linspace(X[:, 0].min(), X[:, 0].max(), 50),
    np.linspace(X[:, 2].min(), X[:, 2].max(), 50)
    )

    x3_grid = -(w2 * x2_grid + w4 * x4_grid + b) / w3

    ax.plot_surface(x2_grid, x3_grid, x4_grid,
                    alpha=0.3, color="gray")
    
    ax.set_zlim(X[:, 2].min(), X[:, 2].max())
    
    ax.legend(sc.legend_elements()[0],
              ["Versicolor", "Virginica"])
    
    ax.set_xlabel("x2 · sepal width (cm)")
    ax.set_ylabel("x3 · petal length (cm)")
    ax.set_zlabel("x4 · petal width (cm)")
    
    ax.view_init(elev=15, azim=-10)
    
    
    
# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    
    x2_grid, x3_grid, x4_grid = np.meshgrid(
        np.linspace(X[...,0].min(),X[...,0].max(),11),
        np.linspace(X[...,1].min(),X[...,1].max(),15),
        np.linspace(X[...,2].min(),X[...,2].max(),11)
    )
    
    probes = np.c_[x2_grid.ravel(),x3_grid.ravel(),x4_grid.ravel()]
    
    p = model.predict_proba(probes)
    
    ax.view_init(elev=25, azim=227)
    
    p_virginica = p[:, 1]
    
    im = ax.scatter(probes[:,0],probes[:,1],probes[:,2],
                c=p_virginica, cmap="viridis",
                edgecolors="none",
                vmin=0, vmax=1,
                alpha=0.6)
    
    sc = ax.scatter(X[:,0],X[:,1],X[:,2],
                   cmap="Set1",edgecolors="black",
                   s=30,c=y,
                   vmin=0, vmax=4)
    
    ax.figure.colorbar(im, ax=ax,
                       label="P(virginica) at probe",
                       ticks=np.linspace(0, 1, 3))
    
    ax.set_xlabel("x2 · sepal width (cm)")
    ax.set_ylabel("x3 · petal length (cm)")
    ax.set_zlabel("x4 · petal width (cm)")
    
    ax.legend(sc.legend_elements()[0],
                  ["versicolor(observed)", "virginica(observed)"],
                  loc="upper left")
    
    ax.set_title("P(virginica) on a 3D probe grid")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y, scaler):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    
    W, b = state

    region = (scaler.transform(grid) @ W + b)
    region = region.argmax(axis=1).reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.clear()
    plot_regions(ax, xx, yy, region, X, y)
    
def plot_learning_regions(X, y, scaler, out):
    states = np.load("data/learning_states.npz")
    weights = states["weights"]
    biases = states["biases"]

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160),
        np.linspace(-0.1, 2.8, 120)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    epochs = [0, 15, 300]

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5),
        layout="constrained"
    )

    for i, e in enumerate(epochs):
        state = (weights[e], biases[e])

        draw_frame(
            axes[i], state, grid,
            xx.shape, X, y, scaler
        )

        axes[i].set_title(f"Epoch {e}")

    fig.suptitle("Decision regions across training states")

    fig.savefig(out / "learning_regions.png", dpi=160)
    plt.close(fig)
    
def plot_learning_accuracy(out):
    history = np.loadtxt(
        "data/learning_history.csv",
        delimiter=",",
        skiprows=1
    )

    epoch = history[:, 0]
    train_accuracy = history[:, 1]
    val_accuracy = history[:, 2]

    fig, ax = plt.subplots(
        figsize=(8, 5),
        layout="constrained"
    )

    ax.plot(epoch, train_accuracy, label="Training")
    ax.plot(epoch, val_accuracy, label="Validation")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy across saved training states")

    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.savefig(out / "learning_accuracy.png", dpi=160)
    plt.close(fig)