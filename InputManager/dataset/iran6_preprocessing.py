import pandas as pd

from .information_operation_preprocessing import InformationOperationPreprocessing


class Iran6Preprocessing(InformationOperationPreprocessing):
    """Preprocess the Iran6 Information Operations dataset into the framework schema."""

    def normalize_data(self, df: pd.DataFrame, filename: str) -> pd.DataFrame:
        """
        Normalize Iran6 post data and save it under temp_data.

        Iran6 ships in the shared Information Operations schema already used by Venezuela1
        and Ecuador: post/account ids, reply and repost account ids, URL/hashtag/mention
        list columns, and the is_control label. No dataset-specific remapping is needed.

        Note on this dataset's shape, which matters when reading its communities: 209
        accounts carry the Information Operations label against 16,885 control accounts,
        and the corpus is genuinely bilingual -- 41.7% Spanish and 35.9% English. The same
        accounts therefore appear in both languages, which is unusual here and useful, but
        it also means community structure has to be checked against language before any
        between-community comparison is read as a difference in behaviour.

        :param df: Raw Iran6 post dataframe.
        :param filename: Name of the normalized CSV file to save under temp_data.
        :return: Normalized Iran6 dataframe.
        """
        return super().normalize_data(df, filename)
