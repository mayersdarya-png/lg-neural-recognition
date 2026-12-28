import matplotlib.pyplot as plt


def plot_profile(X, Y, I, detectors=None, R_det=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    pcm = ax.pcolormesh(X, Y, I, shading='auto', cmap='inferno')
    fig.colorbar(pcm, ax=ax, label='Интенсивность')

    if detectors is not None and R_det is not None:
        for i, row in enumerate(detectors, start=1):
            x_c, y_c, r_ap = row
            xc, yc = x_c * R_det, y_c * R_det
            circle = plt.Circle((xc, yc), r_ap,
                                fill=False, edgecolor='white',
                                linewidth=2.5, linestyle='--')
            ax.add_patch(circle)
            ax.text(xc, yc, str(i), color='white', fontsize=10,
                    ha='center', va='center')
        ax.set_xlim(-R_det, R_det)
        ax.set_ylim(-R_det, R_det)

    ax.set_xlabel('x, м')
    ax.set_ylabel('y, м')
    ax.set_aspect('equal')
    ax.set_title('Профиль интенсивности')
    plt.show()