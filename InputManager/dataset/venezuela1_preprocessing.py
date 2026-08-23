import pandas as pd

from .information_operation_preprocessing import InformationOperationPreprocessing


class Venezuela1Preprocessing(InformationOperationPreprocessing):
    """Preprocess the Venezuela1 Information Operations dataset into the framework schema."""

    def normalize_data(self, df: pd.DataFrame, filename: str) -> pd.DataFrame:
        """
        Normalize Venezuela1 post data and save it under temp_data.

        Venezuela1 ships in the shared Information Operations schema already used by
        Venezuela2: post/account ids, reply and repost account ids, URL/hashtag/mention
        list columns, and the is_control label. No dataset-specific remapping is needed.

        :param df: Raw Venezuela1 post dataframe.
        :param filename: Name of the normalized CSV file to save under temp_data.
        :return: Normalized Venezuela1 dataframe.
        """
        return super().normalize_data(df, filename)
