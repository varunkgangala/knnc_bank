import matplotlib.pyplot as plt
import pandas as pd


def target_distribution(df):

    fig, ax = plt.subplots()

    df["deposit"].value_counts().plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Deposit Subscription Distribution"
    )

    return fig


def age_distribution(df):

    fig, ax = plt.subplots()

    ax.hist(
        df["age"],
        bins=30
    )

    ax.set_title(
        "Age Distribution"
    )

    return fig


def balance_distribution(df):

    fig, ax = plt.subplots()

    ax.boxplot(
        df["balance"]
    )

    ax.set_title(
        "Balance Distribution"
    )

    return fig


def job_analysis(df):

    job = pd.crosstab(
        df["job"],
        df["deposit"]
    )

    fig, ax = plt.subplots(
        figsize=(10,5)
    )

    job.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Job vs Deposit"
    )

    return fig


def correlation_heatmap(df):

    corr = df.select_dtypes(
        include="number"
    ).corr()

    fig, ax = plt.subplots(
        figsize=(8,6)
    )

    cax = ax.imshow(corr)

    fig.colorbar(cax)

    ax.set_xticks(
        range(len(corr.columns))
    )

    ax.set_xticklabels(
        corr.columns,
        rotation=90
    )

    ax.set_yticks(
        range(len(corr.columns))
    )

    ax.set_yticklabels(
        corr.columns
    )

    return fig