"""
rivertemp.core.figure_manager

Author: Tej Sai Kakumanu
Affiliation: University of Massachusetts Dartmouth
Date: 2026-06-02

Description: 
This script defines the Plotter class, a utility for generating standardized, 
publication-quality figures using matplotlib. It is designed to streamline the 
creation of common plots used in model evaluation, such as RMSE scatter plots 
and multi-line training loss graphs.
"""

import os
import matplotlib.pyplot as plt
import numpy as np


class Plotter:
    """A helper class to create standardized plots for model evaluation."""

    def __init__(self, point_threshold=2000):
        """
        Initializes the Plotter.

        Args:
            point_threshold (int): The number of data points above which
                scatter plots will use smaller, more transparent points to
                avoid overplotting.
        """
        self.point_threshold = point_threshold

    def set_square_grids(self, ax, base_height=6):
        """
        Adjusts the figure size to make the plot's grid cells approximately square.

        Args:
            ax (matplotlib.axes.Axes): The axes object to modify.
            base_height (int): The base height of the figure in inches.
        """
        fig = ax.get_figure()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xrange = abs(x1 - x0)
        yrange = abs(y1 - y0)

        aspect_ratio = xrange / yrange
        fig.set_size_inches(base_height * aspect_ratio, base_height)

        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)

    def RMSEPlot(self,
                 pred_vals,
                 true_vals,
                 title="RMSE Plot",
                 save_path="rmse_plot.png",
                 enhance_points=False,
                 x_label="Predicted Values",
                 y_label="True Values",
                 match_line_label="Match Line",
                 scatter_label="Predicted vs True",
                 corner_annotation=None,
                 xlim=(0, 25),
                 ylim=(0, 25),
                 xticks_step=5,
                 yticks_step=5,
                 grid=True,
                 show=True,
                 square_grid=True):
        """
        Creates and saves a scatter plot for evaluating model predictions against true values.
        Includes a 1:1 match line for easy visual comparison.
        """
        pred_vals = list(pred_vals)
        true_vals = list(true_vals)

        if enhance_points or len(pred_vals) < self.point_threshold:
            scatter_kwargs = dict(color='darkred', s=6, alpha=0.8)
        else:
            scatter_kwargs = dict(color='r', s=1, alpha=0.3)

        fig, ax = plt.subplots(dpi=100)

        ax.plot(true_vals, true_vals, label=match_line_label, color='b')
        ax.scatter(pred_vals, true_vals, label=scatter_label, **scatter_kwargs)

        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(title, fontsize=12)
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper left")

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xticks(np.arange(xlim[0], xlim[1] + 1e-6, xticks_step))
        ax.set_yticks(np.arange(ylim[0], ylim[1] + 1e-6, yticks_step))

        if grid:
            ax.grid(True)

        if corner_annotation:
            ax.annotate(corner_annotation,
                        xy=(0.95, 0.05), xycoords='axes fraction',
                        ha='right', va='bottom', fontsize=9, color='dimgray')

        if square_grid:
            self.set_square_grids(ax)

        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Saved] Plot saved to: {os.path.abspath(save_path)}")
        if show:
            plt.show()
        else:
            plt.close()

    def line_plot(self,
                  y_data_dict,
                  x_data=None,
                  title="Line Plot",
                  x_label="X",
                  y_label="Y",
                  save_path="line_plot.png",
                  log_y=False,
                  markers=True,
                  legend=True,
                  grid=True,
                  xlim=None,
                  ylim=None,
                  xticks=None,
                  yticks=None,
                  show=True,
                  square_grid=False):
        """
        Creates and saves a line plot, with support for multiple lines on the same axes.

        Args:
            y_data_dict (dict): A dictionary where keys are line labels (str)
                                and values are lists or arrays of y-values.
        """
        fig, ax = plt.subplots(dpi=100)

        for label, y_vals in y_data_dict.items():
            x_vals = x_data if x_data is not None else list(range(len(y_vals)))
            ax.plot(x_vals, y_vals, label=label, marker="o" if markers is True else None)

        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(title, fontsize=12)

        if log_y:
            ax.set_yscale('log')
        if ylim:
            ax.set_ylim(ylim)
        if xlim:
            ax.set_xlim(xlim)

        if xticks is not None:
            ax.set_xticks(xticks)
        if yticks is not None:
            ax.set_yticks(yticks)

        if grid:
            ax.grid(True)
        if legend:
            ax.legend()

        if square_grid:
            self.set_square_grids(ax)

        ax.tick_params(labelsize=8)

        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Saved] Plot saved to: {os.path.abspath(save_path)}")
        if show:
            plt.show()
        else:
            plt.close()
