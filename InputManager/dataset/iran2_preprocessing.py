import pandas as pd

from .information_operation_preprocessing import InformationOperationPreprocessing


class Iran2Preprocessing(InformationOperationPreprocessing):
    """Preprocess the Iran2 Information Operations dataset into the framework schema."""

    def normalize_data(self, df: pd.DataFrame, filename: str) -> pd.DataFrame:
        """
        Normalize Iran2 post data and save it under temp_data.

        Iran2 ships in the shared Information Operations schema already used by Venezuela1
        and Ecuador: post/account ids, reply and repost account ids, URL/hashtag/mention
        list columns, and the is_control label. No dataset-specific remapping is needed.

        Note on this dataset's shape: restricted to the languages with a validated tool
        (en, es, ar) it keeps 306 of 389 coordinated accounts but only 38.3% of their posts,
        and 92.5% of what remains is Arabic. The rest is mostly Russian, Farsi, Turkish and
        Indonesian, so communities writing mainly in those languages drop out entirely.

        :param df: Raw Iran2 post dataframe.
        :param filename: Name of the normalized CSV file to save under temp_data.
        :return: Normalized Iran2 dataframe.
        """
        return super().normalize_data(df, filename)
