"""Shared steps of the plot functions of ``brainscore.visualization``."""


def _save_figure(fig, out_png):
    """``out_png`` after ``fig`` is written there (150 dpi, tight bounds) and closed; ``fig`` when no path is given."""
    if not out_png:
        return fig
    import matplotlib.pyplot as plt
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out_png
