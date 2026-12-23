import matplotlib.pyplot as plt
import numpy as np
import math

def plot_3d_sigmas(sigmas, 
                   tomo_name, 
                   outdir      #str : path to outdir
                   ):
        """Older version of [`plot_sigmas`][cryosnaail.plot_sigmas]. Not public."""
        sig_title = ['x','y','z']
        fig, axs = plt.subplots(1,3, sharex=True, sharey=True) 
        sigmas = np.array(sigmas)
        axs.ravel()
        for i in range(sigmas.shape[1]):
            axs[i].set_title(sig_title[i])
            axs[i].violinplot(sigmas[:,i])
        fig.suptitle(f"{tomo_name}\nGaussian Sigma Distribution (n={len(sigmas)})")
        plt.savefig(f"{outdir}/selected_aunp_sigma_distribution.png", dpi = 300)

def plot_xcorrs(saved_cropped_phase, shift, search_radius, tomogram_name, save_dir):
    """Plot the cross-correlation window of every tilt in a grid and save it.

    Parameters
    ----------
    saved_cropped_phase : numpy.ndarray
        Correlation windows, shape (N, 2 * search_radius, 2 * search_radius), from [`xcorr_gpu`][cryosnaail.xcorr_gpu] or [`xcorr_cpu`][cryosnaail.xcorr_cpu].
    shift : numpy.ndarray
        Peak offsets, shape (N, 2), from the same function.
    search_radius : int
        The search radius used to compute the windows.
    tomogram_name : str
        Figure title.
    save_dir : str
        Path of the image file to write (not a directory).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    fig, axs = plt.subplots(math.ceil(np.sqrt(saved_cropped_phase.shape[0])), math.ceil(np.sqrt(saved_cropped_phase.shape[0])), figsize=(10, 10))
    axs = axs.ravel()
    for i, cross in enumerate(saved_cropped_phase):
        axs[i].imshow(saved_cropped_phase[i])
        axs[i].plot(shift[i][0]+search_radius, shift[i][1]+search_radius, 'rx', markersize=1)
        axs[i].vlines(search_radius,0,(search_radius*2-1), color = 'white', linestyles='dashed', linewidth=0.25)
        axs[i].hlines(search_radius,0,(search_radius*2-1), color = 'white', linestyles='dashed', linewidth=0.25)
        axs[i].set_xticks([search_radius])
        axs[i].set_xticklabels([search_radius])
        axs[i].set_yticks([search_radius])
        axs[i].set_yticklabels([search_radius])
    
    fig.suptitle(tomogram_name)
    for i in range(len(saved_cropped_phase), len(axs)):
        axs[i].set_visible(False)
    plt.savefig(save_dir, dpi=300)
    plt.close()
    return fig



def plot_sigmas(
    sigmas,
    tomo_name,
    outdir,
    discarded_sigmas=None
):
    """Plot the fitted sigmas as violin plots, with discarded picks overlaid.

    Saves ``selected_aunp_sigma_distribution.png`` in ``outdir``.

    Parameters
    ----------
    sigmas : array_like
        Sigmas of the kept picks, shape (N, 3), as (x, y, z).
    tomo_name : str
        Tomogram name, shown in the title.
    outdir : str
        Existing output directory.
    discarded_sigmas : array_like, optional
        Sigmas of the discarded picks, shape (K, 3).
    """
    sig_title = ['x', 'y', 'z']

    fig, axs = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(9, 4))

    sigmas = np.asarray(sigmas)

    if discarded_sigmas is not None:
        discarded_sigmas = np.asarray(discarded_sigmas)

    for i in range(sigmas.shape[1]):
        axs[i].set_title(sig_title[i])

        # Violin plot of retained points
        axs[i].violinplot(sigmas[:, i])

        # Overlay discarded points
        if discarded_sigmas is not None and len(discarded_sigmas) > 0:
            y = discarded_sigmas[:, i]

            # Small horizontal jitter around violin center (x=1)
            x = 1 + np.random.uniform(-0.05, 0.05, size=len(y))

            axs[i].scatter(
                x,
                y,
                color='red',
                alpha=0.7,
                s=20,
                label='Discarded' if i == 0 else None,
                zorder=3
            )

    if discarded_sigmas is not None and len(discarded_sigmas) > 0:
        axs[0].legend()

    fig.suptitle(
        f"{tomo_name}\nGaussian Sigma Distribution "
        f"(selected={len(sigmas)}, discarded={0 if discarded_sigmas is None else len(discarded_sigmas)})"
    )

    plt.tight_layout()
    plt.savefig(
        f"{outdir}/selected_aunp_sigma_distribution.png",
        dpi=300,
        bbox_inches='tight'
    )
    plt.close('all')