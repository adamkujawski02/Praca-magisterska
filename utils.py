import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def univariate_analysis(df, col):
    if pd.api.types.is_numeric_dtype(df[col]):
        # kolumny, które chcę widzieć przy najmniejszych/największych wierszach
        columns = ["city", "price", "squareMeters", "latitude", "longitude", "buildYear"]
        if col not in columns:
            columns.append(col)
        # --- statystyki ---
        print("Statystyki opisowe:")
        print(df[col].describe(), "\n")

        print("Braki:", df[col].isna().sum(), "\n")

        print("Kwantyle:")
        print(df[col].quantile([0.001, 0.01, 0.5, 0.99, 0.999]), "\n")

        print("Skośność:", round(df[col].skew(), 3), "\n")

        # --- skrajne wiersze ---
        print("5 najmniejszych:")
        display(df.nsmallest(5, col)[columns])

        print("5 największych:")
        display(df.nlargest(5, col)[columns])

        # --- próg outlierów (IQR) ---
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        threshold = q3 + 1.5 * (q3 - q1)

        # --- wykres ---
        sns.boxplot(x=df[col])
        plt.axvline(threshold, color="red", linestyle="--")
        plt.title(col)
        plt.show()

        # --- podsumowanie ---
        print("Próg:", round(threshold, 2))
        print("Powyżej progu:", round((df[col] > threshold).mean() * 100, 2), "%")
        print("Skośność po log:", round(np.log(df[col]).skew(), 3))
        print("Kurtoza po log:", round(np.log(df[col]).kurtosis(), 3))
    else:
        print("Liczba unikalnych wartości:", df[col].nunique())
        print("Braki:", df[col].isna().sum(), "\n")
        print(df[col].value_counts(dropna=False))
        print(df[col].value_counts(dropna=False, normalize=True).round(3))
        ax = sns.countplot(y=df[col].fillna("unknown"), order=df[col].value_counts().index)
        ax.set_title(col)
        plt.show()  