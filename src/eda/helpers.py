import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# =========================================================
# Global EDA Plot Style
# =========================================================

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except (OSError, ValueError):
    plt.style.use("ggplot")

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 300
})

# =========================================================
# Generic Cleaning
# =========================================================

def clean_category(series, case="title"):
    """
    Standardize text values in a categorical Series.
    """

    result = series.astype("string").str.strip()

    if case == "title":
        return result.str.title()

    if case == "upper":
        return result.str.upper()

    if case == "lower":
        return result.str.lower()

    raise ValueError(
        "case must be 'title', 'upper', or 'lower'"
    )


# =========================================================
# Filtering
# =========================================================

def filter_years(
    df,
    start_year=2011,
    end_year=2025,
    year_col="year"
):
    """
    Return records within an inclusive year range.
    """

    return df.loc[
        df[year_col].between(start_year, end_year)
    ].copy()


def exclude_categories(
    df,
    column,
    categories
):
    """
    Remove records belonging to specified categories.
    """

    return df.loc[
        ~df[column].isin(categories)
    ].copy()


# =========================================================
# Frequency Analysis
# =========================================================

def frequency_table(
    df,
    column,
    count_name="count",
    dropna=True
):
    """
    Create a frequency table for a categorical column.
    """

    return (
        df[column]
        .value_counts(dropna=dropna)
        .rename_axis(column)
        .reset_index(name=count_name)
    )


def top_categories(
    df,
    column,
    n=10,
    count_name="count"
):
    """
    Return the top N categories by frequency.
    """

    return (
        frequency_table(
            df,
            column,
            count_name=count_name
        )
        .head(n)
    )


# =========================================================
# Time-based Analysis
# =========================================================

def yearly_count(
    df,
    year_col="year",
    group_col=None,
    count_name="accident_count"
):
    """
    Count records by year.

    If group_col is provided, counts are calculated
    separately for each group.
    """

    if group_col is None:

        result = (
            df.groupby(year_col)
            .size()
            .reset_index(name=count_name)
        )

    else:

        result = (
            df.groupby([year_col, group_col])
            .size()
            .reset_index(name=count_name)
        )

    return result.sort_values(year_col)


def complete_year_range(
    df,
    year_col="year",
    start_year=2011,
    end_year=2025,
    fill_value=0
):
    """
    Ensure every year in the requested range exists.
    """

    years = pd.DataFrame({
        year_col: range(
            start_year,
            end_year + 1
        )
    })

    result = years.merge(
        df,
        on=year_col,
        how="left"
    )

    value_columns = [
        column
        for column in result.columns
        if column != year_col
    ]

    result[value_columns] = (
        result[value_columns]
        .fillna(fill_value)
    )

    return result


# =========================================================
# Casualty Analysis
# =========================================================

def aggregate_casualties(
    df,
    group_cols,
    casualty_cols=("k", "g", "s")
):
    """
    Aggregate fatalities and injuries.
    """

    if isinstance(group_cols, str):
        group_cols = [group_cols]

    return (
        df.groupby(group_cols)[list(casualty_cols)]
        .sum()
        .reset_index()
    )


# =========================================================
# Category Grouping
# =========================================================

def group_categories(
    df,
    column,
    categories_to_group,
    new_label="Other"
):
    """
    Group selected categories under a common label.

    The original column is preserved.
    """

    result = df.copy()

    grouped_column = f"{column}_grouped"

    result[grouped_column] = (
        result[column]
        .where(
            ~result[column].isin(
                categories_to_group
            ),
            new_label
        )
    )

    return result


# =========================================================
# Percentage and Rate Calculations
# =========================================================

def calculate_percentage(
    series,
    decimals=2
):
    """
    Calculate percentage contribution of each value
    to the total.
    """

    total = series.sum()

    if total == 0:
        return pd.Series(
            0.0,
            index=series.index
        )

    return (
        series / total * 100
    ).round(decimals)


def calculate_rate(
    df,
    numerator,
    denominator,
    output_column,
    multiplier=1
):
    """
    Calculate a rate using two dataframe columns.
    """

    result = df.copy()

    denominator_values = result[denominator]

    result[output_column] = np.where(
        denominator_values != 0,
        (
            result[numerator]
            / denominator_values
        ) * multiplier,
        np.nan
    )

    return result


# =========================================================
# Accident Type Preparation
# =========================================================


def prepare_accident_types(df, invalid_values):
    result = df.copy()

    result["type_of_accident"] = clean_category(
        result["type_of_accident"],
        case="upper"
    )

    return result.loc[
        ~result["type_of_accident"].isin(invalid_values)
    ].copy()


# =========================================================
# Accident Location Preparation
# =========================================================

LOCATION_NORMALIZATION = {
    "Pvt Siding": "Private Siding",
    "Pvc Siding": "Private Siding",

    "At Gnc Yard": "Yard",
    "Yard ": "Yard",

    "At Station": "Station",
    "At station": "Station",

    "Mid Section ": "Mid Section",
    "Mid section": "Mid Section",

    "Null": "Unknown",
    "Nan": "Unknown",
}


LOCATION_TYPE_MAPPING = {
    "Station": "Station",
    "At Station": "Station",
    "Mid Station": "Station",

    "Mid Section": "Mid Section",
    "At Section": "Mid Section",

    "Yard": "Yard",
    "At Yard": "Yard",
    "At Gnc Yard": "Yard",

    "Siding": "Siding",
    "Private Siding": "Siding",
    "Pvt Siding": "Siding",
    "Pvc Siding": "Siding",
}


def prepare_accident_locations(df, location_mapping):
    result = df.copy()

    result["accident_location"] = (
        clean_category(
            result["accident_location"],
            case="upper"
        )
        .replace(location_mapping)
    )

    return result


def add_location_type(df, location_mapping):
    result = df.copy()

    result["location_type"] = (
        result["accident_location"]
        .map(location_mapping)
    )

    return result


# =========================================================
# Responsibility Preparation
# =========================================================


def add_responsibility_category(df, mapping):
    result = df.copy()

    result["responsibility"] = (
        result["resp_deptt"]
        .map(mapping)
    )

    return result

def add_bar_labels(
    ax,
    bars,
    fmt="{:.0f}",
    horizontal=False,
    fontsize=7,
    padding=0.02
):
    """Add value labels to bars in a bar/barh chart."""

    max_value = max(
        (bar.get_width() if horizontal else bar.get_height())
        for bar in bars
    )

    offset = max_value * padding

    for bar in bars:

        if horizontal:
            value = bar.get_width()

            ax.text(
                value + offset,
                bar.get_y() + bar.get_height() / 2,
                fmt.format(value),
                va="center",
                ha="left",
                fontsize=fontsize
            )

        else:
            value = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=fontsize
            )

def finalize_axis(
    ax,
    title=None,
    xlabel=None,
    ylabel=None,
    xmin=None,
    xmax=None,
    ymin=None,
    ymax=None,
    xticks=None,
    yticks=None,
    grid=True,
    xrotation=None,
    x_padding=0,
    y_zero=False,
    y_padding=0,
    y_nbins=6
):
    """
    Apply consistent publication-style formatting to an EDA plot.
    """

    # =====================================================
    # Titles
    # =====================================================

    if title:
        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=8
        )

    if xlabel:
        ax.set_xlabel(
            xlabel,
            fontsize=11,
            fontweight="bold"
        )

    if ylabel:
        ax.set_ylabel(
            ylabel,
            fontsize=11,
            fontweight="bold"
        )
    # =====================================================
    # X-axis
    # =====================================================

    if xmin is not None or xmax is not None:

        if x_padding:
            if xmin is not None:
                xmin -= x_padding

            if xmax is not None:
                xmax += x_padding

        ax.set_xlim(
            left=xmin,
            right=xmax
        )

    if xticks is not None:
        ax.set_xticks(xticks)

    if xrotation is not None:
        ax.tick_params(
            axis="x",
            labelrotation=xrotation
        )

    # =====================================================
    # Y-axis
    # =====================================================

    if ymin is not None or ymax is not None:

        if y_zero:
            ymin = 0

        if ymax is not None and y_padding:
            ymax = ymax * (1 + y_padding)

        ax.set_ylim(
            bottom=ymin,
            top=ymax
        )

    if yticks is not None:
        ax.set_yticks(yticks)

    if y_nbins is not None:
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=y_nbins)
        )

    # =====================================================
    # Grid
    # =====================================================

    if grid:
        ax.grid(
            axis="both",
            linestyle="--",
            alpha=0.35,
            linewidth=0.8,
            zorder=0
        )

    else:
        ax.grid(False)

    # =====================================================
    # Spines
    # =====================================================

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Keep left/bottom axes clean
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # =====================================================
    # Tick appearance
    # =====================================================

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=9,
        length=3,
        width=0.7
    )

    return ax